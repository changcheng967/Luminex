#include "luminex.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace luminex {

// The search thread's start and join (luminex.h has the class).
void SearchThread::join() {
    if (fallback_.joinable()) fallback_.join();
    if (!running_) return;
#ifdef _WIN32
    WaitForSingleObject(handle_, INFINITE);
    CloseHandle(handle_);
    handle_ = nullptr;
#else
    pthread_join(thread_, nullptr);
#endif
    running_ = false;
}

void SearchThread::start(Job job) {
    Job* owned = new Job(std::move(job));
#ifdef _WIN32
    handle_ = reinterpret_cast<HANDLE>(_beginthreadex(
        nullptr, unsigned(SEARCH_THREAD_STACK),
        [](void* p) -> unsigned { run(p); return 0; },
        owned, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr));
    running_ = handle_ != nullptr;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, SEARCH_THREAD_STACK);
    running_ = pthread_create(&thread_, &attr, [](void* p) -> void* { run(p); return nullptr; }, owned) == 0;
    pthread_attr_destroy(&attr);
#endif
    if (!running_) fallback_ = std::thread([owned] { run(owned); });
}

// Forward declaration - defined in uci.cpp
extern bool check_for_stop_command();

// Global volatile stop flag for immediate response
// This is set by the main thread when "stop" is received
volatile bool g_stop_requested = false;

// Search statistics — THREAD_LOCAL: shared, these counters bounce one cache line
// across all cores (every node touches several of them) and threads serialize on it
// (measured: 4 threads produced FEWER nodes/sec than 1). Per-thread accumulation
// removes the contention. Node COUNTING is unaffected (uses the `nodes` atomic);
// only the end-of-search stats dump becomes main-thread-local (informational).
thread_local SearchStats g_stats;

// Search globals
static SearchBudget budget;   // this search's "go" (search() takes a copy)
SearchParams params;
std::atomic<uint64_t> nodes;
std::atomic<bool> stop;
int root_depth;
// The depth of the root iteration this thread is searching (root_iteration sets it)
static thread_local int iter_depth = 1;
Value root_score;

// Lazy SMP thread management
int num_threads = 1;

// Pondering support
std::atomic<bool> ponder_mode{false};
std::atomic<bool> ponderhit_received{false};

namespace {

// An endgame-table win found at ply p scores VALUE_TB - p: above every
// evaluation, below every mate
constexpr Value VALUE_TB = VALUE_MATE_IN_MAX_PLY - 1;
constexpr Value VALUE_TB_WIN_IN_MAX_PLY = VALUE_TB - MAX_PLY;

// Mate and table-win scores are relative to the root, not the current ply.
// When storing to TT, adjust so retrieval at different ply gives correct distance.
inline Value value_to_tt(Value v, int ply) {
    if (v >= VALUE_TB_WIN_IN_MAX_PLY) return Value(v + ply);
    if (v <= -VALUE_TB_WIN_IN_MAX_PLY) return Value(v - ply);
    return v;
}

inline Value value_from_tt(Value v, int ply) {
    if (v >= VALUE_TB_WIN_IN_MAX_PLY) return Value(v - ply);
    if (v <= -VALUE_TB_WIN_IN_MAX_PLY) return Value(v + ply);
    return v;
}

// The search's endgame tables: nodes with up to tb_cardinality men probe the
// WDL tables (0: none), and a root in the tables keeps only the moves that keep
// its best outcome (tb_root_count of them in tb_root_moves; -1: every move)
int tb_cardinality = 0;
Move tb_root_moves[MAX_MOVES];
int tb_root_count = -1;
std::atomic<uint64_t> tb_hits{0};   // the probes that found their position, every thread's (UCI "tbhits")
// A root the DTZ tables ranked has its value from them: the info line shows it
// in place of any score but a mate (the search inside probes nothing)
bool tb_root_shown = false;
Value tb_root_value = VALUE_DRAW;

// The root moves the tables keep, moved to the front; returns the new end
ScoredMove* tb_filter(ScoredMove* moves, ScoredMove* end) {
    if (tb_root_count < 0) return end;
    return std::stable_partition(moves, end, [](const ScoredMove& sm) {
        return std::find(tb_root_moves, tb_root_moves + tb_root_count, sm.move) != tb_root_moves + tb_root_count;
    });
}

constexpr int TB_SURE = 1 << 18;   // the rank of a sure win

// Ranks the root moves with the endgame tables and keeps the best in
// tb_root_moves. With the DTZ tables a move ranks by what it keeps within the
// 50-move counter left: every win that zeroes in time ranks alike (the search
// picks among them), a win that may not, or after a repetition since the last
// zeroing move, by its distance; losses alike unless the counter may save
// them. Without a DTZ table the WDL values rank. The ranking is Stockfish's
// root probe. Returns 2 if the DTZ tables ranked, 1 if the WDL tables did, 0
// if neither could; best: the best rank.
int tb_rank_root(Position& pos, int& best) {
    ScoredMove list[MAX_MOVES];
    const int n = int(generate<MOVES_LEGAL>(pos, list) - list);
    const int clock = pos.halfmove_clock();
    const bool repeated = pos.repeated_since_zeroing();
    constexpr int SURE = TB_SURE;
    int rank[MAX_MOVES];
    int how = 2;
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        rank[i] = -2 * SURE;
        if (!pos.do_move(list[i].move)) continue;
        int dtz;   // the plies from the root to the next zeroing move of the line that keeps the value
        if (pos.halfmove_clock() == 0) {
            const int wdl = -tb::probe_wdl(pos, ok);
            dtz = wdl == 2 ? 1 : wdl == 1 ? 101 : wdl == -1 ? -101 : wdl == -2 ? -1 : 0;
        } else if (pos.is_draw())
            dtz = 0;
        else {
            dtz = -tb::probe_dtz(pos, ok);
            dtz = dtz > 0 ? dtz + 1 : dtz < 0 ? dtz - 1 : 0;
        }
        if (dtz == 2 && pos.is_check()) {   // a mate
            ScoredMove replies[MAX_MOVES];
            if (generate<MOVES_LEGAL>(pos, replies) == replies) dtz = 1;
        }
        pos.undo_move(list[i].move);
        rank[i] = dtz > 0 ? (dtz + clock <= 99 && !repeated ? SURE : SURE / 2 - (dtz + clock))
                : dtz < 0 ? (-dtz * 2 + clock < 100 ? -SURE : -SURE / 2 + (-dtz + clock))
                          : 0;
    }
    if (!ok) {
        how = 1;
        ok = true;
        for (int i = 0; i < n && ok; ++i) {
            rank[i] = -2 * SURE;
            if (!pos.do_move(list[i].move)) continue;
            rank[i] = pos.is_draw() ? 0 : -tb::probe_wdl(pos, ok);
            pos.undo_move(list[i].move);
        }
        if (!ok) return 0;
    }
    best = *std::max_element(rank, rank + n);
    tb_root_count = 0;
    for (int i = 0; i < n; ++i)
        if (rank[i] == best) tb_root_moves[tb_root_count++] = list[i].move;
    return how;
}

// Cutoff bonus / non-cutoff malus grow with depth and saturate: the quadratic
// is capped past its depth-17 value instead of sign-flipping, so deep cutoffs
// always reward and deep fails always punish. A move that was searched and
// failed loses exactly what a cutoff earns, so a score tracks how often a move
// works rather than how often it was tried.
inline int hist_bonus(Depth d) {
    const SPSAParams& sp = SPSAParams::get();
    return std::min(sp.hist_bonus_quad * d * d + sp.hist_bonus_lin * d - sp.hist_bonus_offset, 8192);
}
inline int hist_malus(Depth d) {
    return -hist_bonus(d);
}

// Per-thread search state for lazy SMP
constexpr int MAX_PLY_PLUS_6 = MAX_PLY + 6;

// Correction history: multiple tables for more precise eval correction (from Stash).
// Each table captures eval errors correlated with a different aspect of the position.
// The errors are side-to-move relative, like the eval they correct, so every table
// keeps one half per side to move: White to move and Black to move in the same
// structure have opposite-signed errors and would cancel in a shared entry.
constexpr int CORRHIST_SIZE = 16384;
constexpr int CORRHIST_GRAIN = 256;       // Internal scaling: stored = actual * GRAIN
constexpr int CORRHIST_MAX = 256 * 32;    // ±32 cp per table after dividing by GRAIN
constexpr int CORRHIST_WEIGHT_SCALE = 256;

struct CorrHistTable {
    int16_t data[2][CORRHIST_SIZE];  // [side to move][key]
};

struct SearchWorker {
    Stack stack[MAX_PLY_PLUS_6];
    Move killers[MAX_PLY][2] = {};
    int history[12][64] = {};
    int capture_history[12][64][7] = {};
    Move counter_move_table[12][64] = {};
    // Counter-move and continuation histories lived as 2.36 MB-per-table
    // globals until Oct 2026 — same shared-writable-state family as g_stats,
    // eval_cache and the corrhist 8T wall, but 12x the table size and written
    // on every beta cutoff. Fourth instance of the pattern; per-worker is also
    // the correct lazy-SMP semantics (main worker keeps them across searches).
    int counter_moves[12][64][12][64] = {};
    int continuation_history[12][64][12][64] = {};
    int low_ply_history[4][12][64] = {};  // Plies 1-3 history (index 0 unused)
    // Correction history lives per-worker: as shared globals these 192 KiB were
    // written six times per node from every thread — the third instance of the
    // shared-writable-state scaling bug (see g_stats and eval_cache). Per-worker
    // stats are also the correct lazy-SMP semantics: the main worker keeps its
    // corrections across searches within a game, helper threads start fresh.
    CorrHistTable corrhist_pawn = {};
    CorrHistTable corrhist_nonpawn[2] = {};  // Per color
    CorrHistTable corrhist_minor = {};
    CorrHistTable corrhist_major = {};
    CorrHistTable corrhist_kingpawns = {};   // King safety: pawn structure + king squares
    // Ply below which null moves are banned while a null-move verification
    // search is running (0 = no ban)
    int nmp_disabled_ply = 0;
};

// Thread-local pointer to current thread's search state
static thread_local SearchWorker* worker = nullptr;

// Persistent main worker — keeps history alive across searches within a game
static SearchWorker* main_search_worker = nullptr;

// (counter_moves / continuation_history moved into SearchWorker — see struct)

// Lazy SMP helper thread management (inside anonymous namespace for internal linkage)
static std::vector<SearchThread> helper_threads;   // large stacks: SearchThread (luminex.h)
static std::atomic<bool> helpers_running{false};
// Helper workers persist across searches like the main worker, indexed by
// thread id (0 unused): a helper keeps its histories and corrections from one
// move to the next instead of starting every search with empty tables.
static std::vector<SearchWorker*> helper_workers;
// The depth the main thread's iteration is searching. A helper never starts an
// iteration below it: that work is in the hash table already.
static std::atomic<int> main_depth{0};



struct EvalCacheEntry {
    uint64_t key;
    int32_t value;  // Changed from int16_t to match Value type
    uint8_t tactical;  // 1 = HCE tactical_only eval (qsearch), 0 = full eval
};
constexpr int EVAL_CACHE_SIZE = 65536;  // 64K entries — measured best (32K too small, 512K too much)
// THREAD_LOCAL + heap-allocated (vector): shared, every eval-miss write bounces this
// cache line across threads — the same contention failure as g_stats above. A per-thread
// cache removes it (evals are deterministic per position, so no cross-thread sharing
// is lost that the TT doesn't already provide).
static thread_local std::vector<EvalCacheEntry> eval_cache(EVAL_CACHE_SIZE);

// The child's eval-cache entry, loaded early: the search calls this right
// after do_move, which has already started loading the child's hash entry.
// A node whose hash entry holds no eval probes this cache next, and the 1 MB
// cache does not stay in L2. (do_move cannot call it: the tools link the
// position without the search.)
inline void prefetch_eval_cache(uint64_t key) {
    __builtin_prefetch(&eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)], 0, 3);
}

inline int16_t corrhist_score(const CorrHistTable& table, Color stm, uint64_t key) {
    return table.data[stm][uint32_t(key) & (CORRHIST_SIZE - 1)] / CORRHIST_GRAIN;
}

inline uint64_t kingpawns_key(const Position& pos) {
    return pos.pawn_key()
         ^ (uint64_t(pos.king_sq(WHITE)) * 0x9E3779B97F4A7C15ULL)
         ^ (uint64_t(pos.king_sq(BLACK)) * 0x58DEDDC021B79D2AULL);
}

inline int get_total_correction(const Position& pos) {
    const SearchWorker* w = worker;
    const Color stm = pos.side_to_move();
    return corrhist_score(w->corrhist_pawn, stm, pos.pawn_key())
         + corrhist_score(w->corrhist_nonpawn[0], stm, pos.nonpawn_key(WHITE))
         + corrhist_score(w->corrhist_nonpawn[1], stm, pos.nonpawn_key(BLACK))
         + corrhist_score(w->corrhist_minor, stm, pos.minor_key())
         + corrhist_score(w->corrhist_major, stm, pos.major_key())
         + corrhist_score(w->corrhist_kingpawns, stm, kingpawns_key(pos));
}

inline void corrhist_update(CorrHistTable& table, Color stm, uint64_t key, int16_t weight, int32_t error) {
    int16_t& entry = table.data[stm][uint32_t(key) & (CORRHIST_SIZE - 1)];
    int32_t scaled_diff = error * CORRHIST_GRAIN;
    int32_t update = (int32_t)entry * (CORRHIST_WEIGHT_SCALE - weight)
                   + scaled_diff * (int32_t)weight;
    int32_t new_val = update / CORRHIST_WEIGHT_SCALE;
    new_val = std::max(-CORRHIST_MAX, std::min(CORRHIST_MAX, new_val));
    entry = (int16_t)new_val;
}

inline void update_all_corrections(const Position& pos, int depth, int error) {
    SearchWorker* w = worker;
    const Color stm = pos.side_to_move();
    int16_t weight = (int16_t)std::min(SPSAParams::get().corr_weight_max, depth + 1);
    corrhist_update(w->corrhist_pawn, stm, pos.pawn_key(), weight, error);
    corrhist_update(w->corrhist_nonpawn[0], stm, pos.nonpawn_key(WHITE), weight, error);
    corrhist_update(w->corrhist_nonpawn[1], stm, pos.nonpawn_key(BLACK), weight, error);
    corrhist_update(w->corrhist_minor, stm, pos.minor_key(), weight, error);
    corrhist_update(w->corrhist_major, stm, pos.major_key(), weight, error);
    corrhist_update(w->corrhist_kingpawns, stm, kingpawns_key(pos), weight, error);
}

// |correction| distribution probe (NNUE_CORR_STATS=1): samples the correction
// applied at qsearch stand-pat — the engine's most eval-trusting cutoff. A
// healthy bias estimator keeps p90 under ~30cp; p90 beyond ~80cp means the
// correction is a second, unvalidated evaluator and should be re-derived, not
// re-tuned. Main-thread samples only (thread_local, printed by the main worker).
static thread_local long long corr_samples = 0;
static thread_local long long corr_buckets[6] = {};
static inline void corr_sample(int c) {
    static const bool on = (std::getenv("NNUE_CORR_STATS") != nullptr);
    ++corr_samples;
    if (!on || (corr_samples & 63) != 0) return;
    int a = c < 0 ? -c : c;
    corr_buckets[a < 16 ? 0 : a < 32 ? 1 : a < 64 ? 2 : a < 128 ? 3 : a < 200 ? 4 : 5]++;
}

// Thread-local node counter to avoid atomic overhead on every node
static thread_local uint64_t local_nodes = 0;
static thread_local uint64_t last_reported_nodes = 0;

// Precomputed LMR reduction table. Only quiet moves take the formula
// reduction; losing captures use a fixed one (see search_move).
static int reductions_quiet[64];
static constexpr int LMR_DENOM = 1024;
static bool reductions_initialized = false;

static void init_reductions() {
    auto& sp = SPSAParams::get();
    for (int i = 1; i < 64; ++i)
        reductions_quiet[i] = int(sp.lmr_scale_quiet * std::log(double(i)));
    reductions_quiet[0] = 0;
    reductions_initialized = true;
}

// Combined history: main + counter-move (1-ply) + continuation (2-ply, 4-ply)
inline int combined_history(const SearchWorker* w, const Stack* ss, Piece pc, Square to) {
    int score = w->history[int(pc)][int(to)];

    if (ss->ply >= 1 && (ss - 1)->current_move != MOVE_NONE && (ss - 1)->moved_piece != NO_PIECE) {
        score += w->counter_moves[int((ss - 1)->moved_piece)][int((ss - 1)->current_move.to())][int(pc)][int(to)];
    }

    if (ss->ply >= 2 && (ss - 2)->current_move != MOVE_NONE && (ss - 2)->moved_piece != NO_PIECE) {
        score += w->continuation_history[int((ss - 2)->moved_piece)][int((ss - 2)->current_move.to())][int(pc)][int(to)];
    }

    return score;
}

inline Value eval_cached(const Position& pos) {
    // Known endgames are taken as they are: no cache, and no correction, whose
    // hashed keys would add position-dependent noise to the mating gradient
    Value known;
    if (known_endgame(pos, known)) return known;

    uint64_t key = pos.key();
    uint32_t idx = uint32_t(key) & (EVAL_CACHE_SIZE - 1);

    // The tactical bit only gates under HCE, where the two eval modes differ;
    // a loaded net makes both writers store the same value, so any entry hits.
    if (eval_cache[idx].key == key && (nnue::loaded() || eval_cache[idx].tactical == 0)) {
        g_stats.eval_cache_hits_main++;
        int correction = get_total_correction(pos);
        correction = std::max(-200, std::min(200, correction));
        return Value(eval_cache[idx].value + correction);
    }

    g_stats.eval_cache_misses_main++;
    Value eval = evaluate(pos);
    eval_cache[idx].key = key;
    eval_cache[idx].value = int32_t(eval);
    eval_cache[idx].tactical = 0;
    int correction = get_total_correction(pos);
    correction = std::max(-200, std::min(200, correction));
    return Value(eval + correction);
}

// The eval cache's value without the correction: the TT keeps the
// uncorrected eval, and every read adds the current correction
inline Value eval_cached_raw(const Position& pos) {
    uint64_t key = pos.key();
    uint32_t idx = uint32_t(key) & (EVAL_CACHE_SIZE - 1);
    if (eval_cache[idx].key == key && (nnue::loaded() || eval_cache[idx].tactical == 0)) {
        g_stats.eval_cache_hits_main++;
        return Value(eval_cache[idx].value);
    }
    g_stats.eval_cache_misses_main++;
    Value eval = evaluate(pos);
    eval_cache[idx].key = key;
    eval_cache[idx].value = int32_t(eval);
    eval_cache[idx].tactical = 0;
    return eval;
}

[[maybe_unused]] inline void clear_eval_cache() {
    std::memset(eval_cache.data(), 0, EVAL_CACHE_SIZE * sizeof(EvalCacheEntry));
}


// When the search began (go, or go ponder): thinking time on the move counts
// from here, pondering included.
static std::chrono::steady_clock::time_point search_start;
// When the own clock began: the search's start, or the ponderhit. The hard
// limit and movetime count from here.
static std::chrono::steady_clock::time_point clock_start;
// The iteration in progress started past the stop rule's limit on thinking
// time, or the reply is forced: a search without pondering would not have
// started it. Set at every iteration start, pondering or not, so that a
// ponderhit can apply the rule. Main search thread only.
static bool past_soft_limit = false;
// A ponderhit was taken in this search: its move is the one played.
static bool hit_taken = false;
// The line the last finished iteration printed (its move is the one played),
// and whether any line was printed since the ponderhit: report_after_hit
static struct { int depth = 0; Value value = VALUE_ZERO; Move move = MOVE_NONE; bool lower = false; } last_line;
static bool line_since_hit = false;

static int ms_between(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
    return int(std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count());
}
static int ms_since(std::chrono::steady_clock::time_point t) {
    return ms_between(t, std::chrono::steady_clock::now());
}

// The side to move at the root: the side the engine plays. Contempt scores a
// draw at -contempt/2 for it, wherever the draw is found; set by search()
// before any helper thread starts.
static std::atomic<int> root_side{WHITE};

// Set when the first iteration has finished: until then a clock limit does not
// stop the search, so the move played is always one the search has scored. Depth
// one costs a few milliseconds, inside any move overhead; without it a 1 ms budget
// played the first legal move in generation order.
static std::atomic<bool> depth1_done{false};
// INVARIANT: both are written exactly once per search, before the helper
// threads are created, and never modified afterwards. That ordering is what
// makes them safe to read from every worker without atomics — do not move the
// assignment below the thread spawn again (see search(): "Time management").
static int ideal_time = 0;  // Ideal time to use for this search
static int max_time = 0;    // Maximum time to use

// Value-weighted horizon for the controls without a per-move increment to
// pace the late game (TimeZeroInc, TimeMovesToGo): the expected number of own
// moves still to be played from own move m through own move last (0 = to the
// end of the game), each weighted by what thinking time is worth there
// relative to move m. Spending the clock above a reserve over this horizon
// matched the dynamic-programming optimum on the SPRT game lengths (10+0:
// 474.4 against 474.6 for the optimum and 467.0 for the old formula; 40 moves
// in 10 s: 573.2 against 573.0 and 562.4, in units of 1/1000 expected score x
// doublings per game). Value of time: schedule 2's tempered phase values,
// linear between the phase midpoints. Survival: the game ends after own move k
// with probability 3.2% x clamp((k - 20) / 50, 0, 1), fitted to 16,732 SPRT
// game lengths (reaches move 60 / 100 / 150: 0.60 / 0.17 / 0.03, measured
// 0.62 / 0.17 / 0.03).
static double value_horizon(int m, int last) {
    static constexpr double AT[] = {8, 23, 40, 65, 100};
    static constexpr double BV[] = {1.25, 1.55, 0.80, 0.60, 0.60};
    auto value = [](int k) {
        if (k <= AT[0]) return BV[0];
        for (int i = 1; i < 5; ++i)
            if (k <= AT[i])
                return BV[i - 1] + (BV[i] - BV[i - 1]) * (k - AT[i - 1]) / (AT[i] - AT[i - 1]);
        return BV[4];
    };
    m = std::max(1, m);
    int end = last > 0 ? last : m + 400;
    double h = 0.0, survive = 1.0, vm = value(m);
    for (int j = m; j <= end && survive > 1e-4; ++j) {
        h += survive * value(j) / vm;
        survive *= 1.0 - 0.032 * std::clamp((j - 20) / 50.0, 0.0, 1.0);
    }
    return std::max(1.0, h);
}

// The same survival model without the value weights: the expected number of own
// moves still to be played from own move m, this one included (72.6 at move 1,
// 31.25 from move 70 on).
static double moves_horizon(int m) {
    m = std::max(1, m);
    double h = 0.0, survive = 1.0;
    for (int j = m; j <= m + 400 && survive > 1e-4; ++j) {
        h += survive;
        survive *= 1.0 - 0.032 * std::clamp((j - 20) / 50.0, 0.0, 1.0);
    }
    return h;
}

// The clock's lag: what the clock loses on an own move beyond the engine's own
// thinking, the round trip of the GUI or the server (on lichess 120-240 ms a
// move in game szAF8TCT, which luminexbot lost on time at move 185 of a 3+0
// game while thinking 5-12 ms a move). One sample per own move, from the clocks
// the engine is given: the clock at the previous own move plus its increment,
// less this move's clock, less the previous search's own time. A sample needs
// two consecutive own moves of one game, both searched on the clock (book
// moves and fixed-time searches give none). The own time of a ponder search is
// what it thought after the ponderhit, and only a played move counts: a ponder
// search whose prediction missed (stopped before any ponderhit) records
// nothing, and the search that follows on the same ply samples the own move
// before it. Each sample is held to [0, LAG_SAMPLE_CAP_MS] and the estimate
// averages them with weight 1/8 on the newest, so a single bad sample moves it
// by 50 ms at most.
static constexpr int LAG_SAMPLE_CAP_MS = 400;
static struct {
    int time_left = 0, inc = 0, ply = -1, think_ms = 0;
    bool timed = false;
} prev_clock;
// This search's clock, committed to prev_clock by finish_clock() if its move is
// played; a ponder search keeps its sample here until the ponderhit
static struct {
    int time_left = 0, inc = 0, ply = -1, sample = 0;
    bool timed = false, valid = false, has_sample = false;
} pending_clock;
static double lag_ms = 0.0;
static int lag_samples = 0;

static int lag_estimate() { return lag_samples > 0 ? int(lag_ms + 0.5) : 0; }

static void reset_clock_lag() {
    prev_clock = {};
    pending_clock = {};
    lag_ms = 0.0;
    lag_samples = 0;
}

static void add_lag_sample(int sample) {
    lag_ms += (std::clamp(sample, 0, LAG_SAMPLE_CAP_MS) - lag_ms) / 8.0;
    ++lag_samples;
}

// At the start of a search: the previous own move's sample when there is one
// (a ponder search takes it at the ponderhit), and this search's clock.
static void note_clock(const Position& pos, const SearchBudget& request) {
    const bool timed = request.on_clock();
    const int time_left = std::max(0, request.clock_ms);
    const int inc = std::max(0, request.increment_ms);
    const bool has_sample = timed && prev_clock.timed && pos.game_ply() == prev_clock.ply + 2;
    const int sample = has_sample ? prev_clock.time_left + prev_clock.inc - time_left - prev_clock.think_ms : 0;
    pending_clock = {time_left, inc, pos.game_ply(), sample, timed, true, has_sample && request.ponder};
    if (has_sample && !request.ponder)
        add_lag_sample(sample);
}

// The ponderhit: the opponent played the predicted move. The own clock starts
// now, and the thinking done while pondering counts toward this move. Taken
// once, on the search thread: by the main worker's check_time(), or by
// hold_reply() when the search had already ended.
static bool take_ponderhit() {
    if (!ponderhit_received.exchange(false))
        return false;
    clock_start = std::chrono::steady_clock::now();
    hit_taken = true;
    line_since_hit = false;
    if (pending_clock.has_sample) {
        add_lag_sample(pending_clock.sample);
        pending_clock.has_sample = false;
    }
    // Release: a helper that reads ponder_mode false also reads clock_start
    ponder_mode.store(false, std::memory_order_release);
    return true;
}


// Check time - returns true if time limit exceeded
bool check_time() {
    // Check volatile stop flag first for fastest response
    if (g_stop_requested) {
        return true;
    }

    // Check for stop command from GUI (stdin polling)
    if (check_for_stop_command()) {
        return true;
    }

    if (stop.load(std::memory_order_relaxed)) {
        return true;
    }

    if (budget.max_nodes && nodes >= budget.max_nodes) {
        stop = true;
        return true;
    }

    // No clock runs and no limit stops the search while pondering. The
    // ponderhit is taken by the main thread (helpers stay in ponder mode until
    // its release store) and starts the own clock. From then on the search
    // follows the stop rule as if it had thought on the clock from the start:
    // its limit is on thinking time, pondering included. So an iteration the
    // rule would not have started (it began past the limit, or the reply is
    // forced) is dropped at the hit and the last finished iteration's move is
    // played at once; an iteration it would have started is finished.
    if (ponder_mode.load(std::memory_order_acquire)) {
        if (worker != main_search_worker || !take_ponderhit())
            return false;
        if (budget.on_clock() && depth1_done.load(std::memory_order_relaxed) && past_soft_limit) {
            stop = true;
            return true;
        }
    }

    if (budget.move_time_ms) {
        int elapsed = ms_since(clock_start);
        if (elapsed >= budget.move_time_ms && depth1_done.load(std::memory_order_relaxed)) {
            stop = true;
            return true;
        }
    }

    if (budget.on_clock()) {
        int elapsed = ms_since(clock_start);
        // Hard limit on the own clock: stop immediately when max_time is exceeded
        if (elapsed >= max_time && depth1_done.load(std::memory_order_relaxed)) {
            stop = true;
            return true;
        }
    }

    // SAFETY: For depth-only searches (not infinite), add a 30-minute maximum
    if (!budget.infinite && !budget.move_time_ms && !budget.on_clock() && budget.max_nodes == 0) {
        auto now = std::chrono::steady_clock::now();
        int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
            now - search_start).count());
        if (elapsed >= 1800000) {  // 30 minutes
            stop = true;
            return true;
        }
    }

    return false;
}

// Quiescence search
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth) {
    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return evaluate(pos, true);
    }

    // Search captures to depth -4 to avoid horizon effect. A side still in
    // check must not stand pat: forcing lines search evasions until the
    // hard cap at -12 stops the recursion. At the cap, verify there are
    // legal evasions before returning eval — returning static eval from
    // a position with no legal responses would score checkmate as a
    // normal position.
    if (depth < -12) {
        if (pos.is_check()) {
            ScoredMove cap_moves[MAX_MOVES];
            ScoredMove* cap_end = generate<MOVES_LEGAL>(pos, cap_moves);
            if (cap_moves == cap_end) {
                return -VALUE_MATE + ss->ply;
            }
        }
        return evaluate(pos, true);
    }
    if (depth < -4 && !pos.is_check()) {
        return evaluate(pos, true);
    }

    // Memory barrier for ensure we see the latest stop flag
    if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    ++local_nodes;
    g_stats.qs_nodes++;

    // Check for draw
    if (pos.is_draw()) {
        Value draw_noise = (local_nodes & 2) - 1;
        const Value draw_value = VALUE_DRAW + draw_noise - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
        // The shortcut compares alpha with the draw's real value (contempt and
        // noise), not with 0
        if (alpha >= draw_value) return alpha;
        return draw_value;
    }

    // TT probe: memoizes qsearch nodes (the bulk of the tree). Bound-consistent
    // cutoffs, a reusable static eval, and the TT move for capture ordering.
    // Entries stored by the main search (depth > 0) are strictly more
    // authoritative than what qsearch would produce here, so depth >= 0 accepts.
    bool tt_found = false;
    TTEntry* tte = TT.probe(pos.key(), tt_found);
    Value tt_value = tt_found ? value_from_tt(tte->value(), ss->ply) : VALUE_ZERO;
    Move tt_move = MOVE_NONE;
    bool in_check = pos.is_check();

    if (tt_found) {
        Move m = tte->move();
        // Only a capture is playable in non-check qsearch; any legal move works
        // as an evasion
        // Full pseudo-legality check: a colliding entry's move may not fit here
        if (m && pos.legal(m)
            && (in_check || m.is_capture() || m.is_promotion())) {
            tt_move = m;
        }
        // Mate-range values need repetition context qsearch cannot verify;
        // cutoffs are restricted to bounded non-mate scores
        if (tte->depth() >= 0 && std::abs(tt_value) < VALUE_KNOWN_WIN) {
            if (tt_value >= beta && (tte->bound() & BOUND_LOWER)) return tt_value;
            if (tt_value <= alpha && (tte->bound() & BOUND_UPPER)) return tt_value;
        }
    }

    // Evaluate position. raw_eval is what caches/TT hold; the damped eval is
    // what stand-pat decisions see.
    Value eval = VALUE_ZERO;
    Value raw_eval = VALUE_ZERO;
    Value tt_eval_store = VALUE_ZERO;   // what the TT keeps: the uncorrected eval
    Value known_value = VALUE_ZERO;
    const bool known_eg = !in_check && known_endgame(pos, known_value);

    if (!in_check) {
        if (known_eg) {
            // A known endgame's score, without correction (see eval_cached)
            raw_eval = known_value;
            tt_eval_store = raw_eval;
        } else if (tt_found && tte->eval() != VALUE_INFINITE) {
            // Stored static eval, uncorrected: the current correction is
            // added on every read (a stored corrected eval kept its first
            // visit's correction for the entry's life)
            raw_eval = tte->eval();
            tt_eval_store = raw_eval;
            raw_eval = Value(raw_eval + std::max(-200, std::min(200, get_total_correction(pos))));
        } else {
            // Qsearch fills the cache itself; the tactical bit gates only under
            // HCE, preserving full sharing under NNUE. The cache holds the
            // uncorrected value; correction is applied per read.
            uint64_t key = pos.key();
            uint32_t idx = uint32_t(key) & (EVAL_CACHE_SIZE - 1);
            if (eval_cache[idx].key == key && (nnue::loaded() || eval_cache[idx].tactical != 0)) {
                raw_eval = Value(eval_cache[idx].value);
                g_stats.eval_cache_hits_qs++;
            } else {
                raw_eval = evaluate(pos, true);
                eval_cache[idx].key = key;
                eval_cache[idx].value = int32_t(raw_eval);
                eval_cache[idx].tactical = 1;
                g_stats.eval_cache_misses_qs++;
            }
            tt_eval_store = raw_eval;   // uncorrected
            int correction = get_total_correction(pos);
            correction = std::max(-200, std::min(200, correction));
            raw_eval = Value(raw_eval + correction);
            corr_sample(correction);
        }

        // Draw-clock damping: a decisive eval counts for less as the
        // 50-move draw approaches. Not in a known endgame: there it scales the
        // whole known-win score, so one ply of leaf depth moves it by more than
        // the mating gradient does, and the search follows leaf depth instead.
        eval = pos.halfmove_clock() > 0 && !known_eg
             ? Value(raw_eval * (200 - pos.halfmove_clock()) / 200) : raw_eval;

        if (eval >= beta) {
            g_stats.qs_stand_pat_cutoffs++;
            return beta;
        }
        if (eval > alpha) {
            alpha = eval;
        }
    }

    // Delta pruning: if best possible capture can't raise alpha, skip captures
    if (!in_check) {
        Value delta = 200 + QUEEN_VALUE;  // Assume best case: can capture a queen
        if (eval + delta < alpha) {
            g_stats.delta_prunes_qs++;
            g_stats.qs_delta_prunes++;
            return alpha;
        }
    }

    // Generate moves: captures normally, but ALL evasions when in check
    // CRITICAL: When in check, we must consider king moves and blocking moves, not just captures
    MoveStorage<MAX_MOVES> move_storage;
    ScoredMove* const moves = move_storage.data();
    ScoredMove* end;
    if (in_check) {
        end = generate<MOVES_LEGAL>(pos, moves);  // All legal moves when in check
    } else {
        end = generate<MOVES_CAPTURES>(pos, moves);  // Only captures when not in check
    }

    int moves_searched = 0;

    // Score captures in qsearch by MVV-LVA for better ordering; the TT move
    // (when a capture/evasion) is searched first
    if (!in_check) {
        for (ScoredMove* it = moves; it != end; ++it) {
            static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
            if (it->move.is_capture()) {
                PieceType captured = it->move.is_en_passant() ? PAWN : pos.piece_type_on(it->move.to());
                PieceType attacker = pos.piece_type_on(it->move.from());
                it->value = pv[captured] * 10 - pv[attacker];
                if (it->move.is_promotion()) it->value += pv[it->move.promotion_type()];
            } else {
                // Quiet queen promotion: ordered by its material gain (Q - P),
                // between a pawn capturing a queen and one capturing a rook
                it->value = (pv[QUEEN] - pv[PAWN]) * 10 - pv[PAWN];
            }
            if (it->move == tt_move) it->value += 1000000;
        }
    } else {
        // Evasions: the TT move, then captures by MVV-LVA, then the rest by
        // history (they were searched in generation order, the TT move too)
        static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
        for (ScoredMove* it = moves; it != end; ++it) {
            const Move m = it->move;
            if (m == tt_move)
                it->value = 4000000;
            else if (m.is_capture()) {
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                it->value = 2000000 + pv[captured] * 10 - pv[pos.piece_type_on(m.from())];
            } else if (m.is_promotion())
                it->value = 1900000;
            else
                it->value = combined_history(worker, ss, pos.piece_on(m.from()), m.to());
        }
    }

    for (ScoredMove* it = moves; it != end; ++it) {
        // FIX: Check for stop at top of move loop for faster response
        if (stop.load(std::memory_order_relaxed)) break;

        // Pick-best: swap the highest-scored remaining move to the front
        ScoredMove* best = it;
        for (ScoredMove* jt = it + 1; jt != end; ++jt) {
            if (jt->value > best->value) best = jt;
        }
        if (best != it) {
            ScoredMove tmp = *it;
            *it = *best;
            *best = tmp;
        }

        if (in_check) {
            // For evasions, legal() check already done by MOVES_LEGAL
        } else if (!pos.legal(it->move, true)) {
            continue;
        }

        // Skip losing captures with negative SEE (but keep queen promotions).
        // Threshold goes negative as depth drops: deeper in qsearch tolerates
        // increasingly losing captures. Exception: in check, try all evasions.
        if (!in_check && !it->move.is_promotion()
            && !pos.see_ge(it->move, Value(SPSAParams::get().qs_see_coeff * depth))) {
            continue;
        }

        ss->current_move = it->move;
        ss->moved_piece = pos.piece_on(it->move.from());

        if (!pos.do_move(it->move)) {
            // CRITICAL: do_move failed - atomic failure, no state change
            // Do NOT call undo_move - do_move already guarantees state is unchanged
            continue;
        }
        prefetch_eval_cache(pos.key());

        // This move passed do_move - count it as searched
        moves_searched++;

        Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);

        // CRITICAL: Check stop immediately after recursive call
        if (stop.load(std::memory_order_relaxed)) {
            pos.undo_move(it->move);
            return VALUE_ZERO;
        }

        pos.undo_move(it->move);

        if (value >= beta) {
            g_stats.qs_cap_cutoffs++;
            // A cutoff proves a lower bound and names the move that proved
            // it: keep both, so the next visit cuts on the bound or tries that
            // move first. Until now qsearch stored only its fail-lows, with no
            // move, and every repeated cutoff searched its captures again.
            if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
                tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0,
                          it->move, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
            }
            return value;  // fail-soft
        }
        if (value > alpha) {
            alpha = value;
        }
    }

    // Quiet checks removed: generating all quiet moves to find ~2-3 checks
    // is expensive. The speed gain from removal outweighs tactical accuracy
    // at bullet time controls.

    if (moves_searched > 0) g_stats.qs_cap_searched++;
    else if (!in_check) g_stats.qs_no_moves++;

    // Checkmate detection - if in check and no legal evasions
    if (in_check && moves_searched == 0) {
        return -VALUE_MATE + ss->ply;
    }

    // Store the qsearch result at depth 0. should_store keeps deeper main-
    // search entries from being clobbered by quiescence results. The beta
    // cutoffs above store their own lower bounds, so the value here is always
    // below beta: an upper bound. Mate returns skip the store entirely.
    if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
        tte->save(pos.key(), value_to_tt(alpha, ss->ply), false, BOUND_UPPER, 0,
                  MOVE_NONE, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
    }

    return alpha;
}

// Main search function (internal worker)
[[maybe_unused]] static Value search_worker(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cut_node) {
    // Save original alpha for proper bound determination
    Value original_alpha = alpha;
    Move best_move_found = MOVE_NONE;

    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return eval_cached(pos);
    }

    // Memory barrier to ensure we see the latest stop flag
    if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    // Check for draw
    if (pos.is_draw()) {
        Value draw_noise = (local_nodes & 2) - 1;
        const Value draw_value = VALUE_DRAW + draw_noise - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
        // The shortcut compares alpha with the draw's real value (contempt and
        // noise), not with 0
        if (alpha >= draw_value) return alpha;
        return draw_value;
    }

    // A horizon node (depth <= 0) is counted by qsearch, which it calls below: count it once
    if (depth > 0) {
        ++local_nodes;
        g_stats.main_nodes++;
    }

    // Check time every 1024 nodes for better time control
    // Use local_nodes for cheap counting, flush to atomic periodically
    if ((local_nodes - last_reported_nodes) >= 1024) {
        nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
        last_reported_nodes = local_nodes;
        if (check_time()) {
            return VALUE_ZERO;
        }
    }

    const bool pv_node = (beta - alpha > 1);

    // Mate distance pruning: if we already found a forced mate,
    // we can prune positions that can't produce a shorter mate
    alpha = std::max(Value(-VALUE_MATE + ss->ply), alpha);
    beta = std::min(Value(VALUE_MATE - ss->ply - 1), beta);
    if (alpha >= beta) {
        return alpha;
    }

    // Prevent stale PV data from being saved to TT on fail-low nodes
    if (ss->ply < 64) ss->pv[ss->ply] = MOVE_NONE;

    // Check stop every node for instant response
    if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    // Quiescence search at depth 0
    if (depth <= 0) {
        return qsearch(pos, ss, alpha, beta, 0);
    }

    // Transposition table lookup. do_move and do_null_move already prefetched
    // this entry when they finished the key.
    bool found;
    g_stats.tt_probes++;
    TTEntry* tte = TT.probe(pos.key(), found);
    if (found) g_stats.tt_hits++;

    // Validate TT move with FULL legal check before using it
    Move tt_move = MOVE_NONE;
    if (found) {
        Move m = tte->move();
        // Full validation: bounds check + legal
        if (m && m.from() < SQUARE_NONE && m.to() < SQUARE_NONE && pos.legal(m)) {
            tt_move = m;
        }
    }
    Value tt_value = found ? value_from_tt(tte->value(), ss->ply) : VALUE_ZERO;
    // depth() is already cross-search aged: probe() decrements the stored byte
    // (2 plies per intervening search, clamped) so stale entries lose BOTH their
    // cutoff authority and their replacement-priority simultaneously.
    Depth tt_depth = found ? tte->depth() : DEPTH_ZERO;
    // The bound as probed: the singular test reads this, not the slot, which
    // the null move or ProbCut may have overwritten since
    const int tt_bound_probed = found ? int(tte->bound()) : 0;

    // ttPv: this position was a PV node when stored in TT
    bool ttPv = found && tte->is_pv();

    // TT cutoff: require exact or greater depth for safety. Never cut in an
    // excluded node: the singular-verification search probes the same key as
    // the entry under test and would prove the bound with itself. Positions
    // close to the irreversible 50-move draw are excluded too: a bound proven
    // with more clock left does not transfer.
    if (!pv_node && !ss->excluded_move && found && tt_depth >= depth &&
        pos.halfmove_clock() < 88 &&
        (tt_value >= beta ? (tte->bound() & BOUND_LOWER) : (tte->bound() & BOUND_UPPER))) {
        g_stats.tt_cutoffs++;
        // TT cutoff stat updates: reinforce heuristics even on TT hits
        if (tt_value >= beta && tt_move) {
            Piece moved = pos.piece_on(tt_move.from());
            // As the move loop's cutoff updates: a quiet move is neither a capture nor a promotion, and its cutoff
            // also makes it a killer and adds low-ply history
            if (moved != NO_PIECE && !tt_move.is_capture() && !tt_move.is_promotion()) {
                int bonus = hist_bonus(depth);
                int& h = worker->history[int(moved)][int(tt_move.to())];
                h += bonus - h * std::abs(bonus) / 16368;
                if (ss->ply < MAX_PLY) {
                    if (tt_move != worker->killers[ss->ply][0]) {
                        worker->killers[ss->ply][1] = worker->killers[ss->ply][0];
                        worker->killers[ss->ply][0] = tt_move;
                    }
                    if (ss->ply >= 1 && ss->ply <= 3) {
                        int& lh = worker->low_ply_history[ss->ply][int(moved)][int(tt_move.to())];
                        lh += bonus - lh * std::abs(bonus) / 16368;
                    }
                }

                // Counter-move history (1-ply)
                if (ss->ply >= 1 && (ss - 1)->current_move != MOVE_NONE && (ss - 1)->moved_piece != NO_PIECE) {
                    Move prev_move = (ss - 1)->current_move;
                    Piece prev_pc = (ss - 1)->moved_piece;
                    int& cm = worker->counter_moves[int(prev_pc)][int(prev_move.to())][int(moved)][int(tt_move.to())];
                    cm += bonus - cm * std::abs(bonus) / 16368;
                    worker->counter_move_table[int(prev_pc)][int(prev_move.to())] = tt_move;
                }

                // Continuation history (2-ply)
                if (ss->ply >= 2 && (ss - 2)->current_move != MOVE_NONE && (ss - 2)->moved_piece != NO_PIECE) {
                    Move prev2_move = (ss - 2)->current_move;
                    Piece prev2_pc = (ss - 2)->moved_piece;
                    int& ch = worker->continuation_history[int(prev2_pc)][int(prev2_move.to())][int(moved)][int(tt_move.to())];
                    ch += bonus - ch * std::abs(bonus) / 16368;
                }
            } else if (moved != NO_PIECE && tt_move.is_capture()) {
                // Capture history bonus for TT cutoff captures (en passant's victim is a pawn, as in the move
                // loop; its target square is empty)
                int bonus = hist_bonus(depth);
                PieceType captured = tt_move.is_en_passant() ? PAWN : pos.piece_type_on(tt_move.to());
                if (captured != PT_NONE) {
                    int& ch = worker->capture_history[int(moved)][int(tt_move.to())][int(captured)];
                    ch += bonus - ch * std::abs(bonus) / 16368;
                }
            }
        }
        return tt_value;
    }

    // TT hit but not deep enough for cutoff
    if (found && tt_depth < depth) {
        g_stats.tt_hit_but_shallow++;
    }

    // Endgame tables, right after a capture or a pawn move: their WDL values
    // take the 50-move counter as zero. A win the rule draws scores a draw
    // plus one (the opponent may still go wrong). A bound the window lets cut
    // is stored for good and returned; any other goes on to the search.
    if (tb_cardinality && !ss->excluded_move && pos.halfmove_clock() == 0 && !pos.castling_rights()) {
        const int men = popcount(pos.pieces());
        if (men <= tb_cardinality && (men < tb_cardinality || depth >= params.tb_probe_depth)) {
            bool ok = false;
            const int wdl = tb::probe_wdl(pos, ok);
            if (ok) {
                tb_hits.fetch_add(1, std::memory_order_relaxed);
                const Value value = wdl > 1 ? Value(VALUE_TB - ss->ply) : wdl < -1 ? Value(-VALUE_TB + ss->ply)
                                                                                  : Value(VALUE_DRAW + wdl);
                const Bound bound = wdl > 1 ? BOUND_LOWER : wdl < -1 ? BOUND_UPPER : BOUND_EXACT;
                if (bound == BOUND_EXACT || (bound == BOUND_LOWER ? value >= beta : value <= alpha)) {
                    tte->save(pos.key(), value_to_tt(value, ss->ply), ttPv, bound,
                              std::min(MAX_PLY - 1, depth + 6), MOVE_NONE, VALUE_INFINITE, TT.generation());
                    return value;
                }
            }
        }
    }

    // Static evaluation. tt_store_eval is the undamped value saved to the TT;
    // eval is draw-clock damped and drives pruning decisions.
    Value eval = VALUE_ZERO;
    Value tt_store_eval = VALUE_INFINITE;
    int eval_uncertainty = 0;  // Magnitude of correction history (measures eval unreliability)
    // A known endgame (a bare king on one side) is scored as it is: no damping,
    // no correction, and it teaches the correction history nothing
    bool known_eg = false;
    if (!pos.is_check()) {
        Value known_value;
        known_eg = known_endgame(pos, known_value);
        // The stored TT eval skips the eval-cache probe and the NNUE call;
        // VALUE_INFINITE marks entries saved without one (root stores,
        // in-check nodes). The TT keeps the uncorrected eval and every read
        // adds the current correction: a stored corrected eval kept its first
        // visit's correction for the entry's life, and the correction history
        // learned its residuals against that stale value.
        Value base_eval;   // the static eval before damping
        int total_correction = 0;   // the correction history's sum, read once a node (0 in a known endgame)
        if (known_eg) {
            tt_store_eval = known_value;
            base_eval = known_value;
        } else {
            tt_store_eval = (found && tte->eval() != VALUE_INFINITE) ? tte->eval() : eval_cached_raw(pos);
            total_correction = get_total_correction(pos);
            base_eval = Value(tt_store_eval + std::max(-200, std::min(200, total_correction)));
        }
        // Draw-clock damping: decisive evals count for less as the 50-move
        // draw nears. Caches and the TT keep the undamped value.
        eval = pos.halfmove_clock() > 0 && !known_eg
             ? Value(base_eval * (200 - pos.halfmove_clock()) / 200) : base_eval;
        // Correction history magnitude = how wrong the eval has been in similar positions.
        // High uncertainty → eval is unreliable → search should be less aggressive.
        // Low uncertainty → eval is reliable → search can be more aggressive.
        eval_uncertainty = std::abs(total_correction);
    }
    // A node in check has no static eval of its own: eval stays 0 here, and no
    // rule of this node prunes on it. It passes on the one from two plies back,
    // the last of the same side to move, so the improving and worsening tests
    // of the nodes after it, and the reduction rule's sum, compare against an
    // evaluation and not a 0. Stockfish carries the eval through a check the
    // same way.
    ss->static_eval = pos.is_check() && ss->ply >= 2 ? (ss - 2)->static_eval : eval;

    // Compute improving flag: position is improving if eval is better than 2 plies ago
    // In-check positions are never considered improving (no reliable eval)
    ss->improving = (ss->ply >= 2 && !pos.is_check() && eval > (ss - 2)->static_eval);
    ss->improving_deep = (ss->ply >= 4 && !pos.is_check() && eval > (ss - 4)->static_eval);

    // Opponent worsening: our eval is better than opponent's eval from 1 ply ago
    // This means the opponent's last move didn't help them. A parent in check
    // holds the eval it carried; an eval of exactly 0 counts like any other.
    bool opponent_worsening = (ss->ply >= 1 && eval > -(ss - 1)->static_eval);

    // Forcing line tracking. Count consecutive plies that are "forced"
    // (in-check positions have 0 or 1 legal responses). When the forcing count
    // reaches 3+, we're in a tactical sequence and should extend depth to avoid
    // missing the conclusion. Individual check extensions don't catch this because
    // they treat each ply independently — the forcing LINE as a whole is what matters.
    ss->forced_ply_count = 0;

    if (pos.is_check()) {
        // Counted over the checked side's nodes: (ss - 1) is the checking side's, rarely in check in a run of
        // checks by one side, so through it the count never passed 1 and the extension below never fired
        ss->forced_ply_count = ss->ply >= 2 ? (ss - 2)->forced_ply_count + 1 : 1;
    }

    // Hindsight depth adjustment: if the previous ply was heavily reduced by LMR,
    // compensate by adjusting current depth based on eval feedback.
    // If parent was reduced >= 3 and position isn't worsening for us,
    // the reduction was likely too aggressive — increase depth to compensate.
    // If both plies have very positive eval sum, position is winning — save time.
    // From ply 1: the rule reads only the parent's entry, a searched node there
    if (!pv_node && ss->ply >= 1 && !pos.is_check()) {
        int prior_reduction = (ss - 1)->reduction;
        // Read once: the null-move and singular verification searches run at
        // this same stack entry and would apply the parent's reduction again
        (ss - 1)->reduction = 0;
        if (prior_reduction >= 3 && !opponent_worsening) {
            depth++;
        } else if (prior_reduction >= 2 && depth >= 2 && eval + (ss - 1)->static_eval > 195) {
            depth--;
        }
    }

    // Internal Iterative Reduction (IIR): reduce depth by 1 when no TT move available
    // Broader threshold from Stash (depth >= 3 instead of 4)
    if (!pv_node && tt_move == MOVE_NONE && depth >= 3) {
        depth--;
        // A ply more at an expected CUT node, deep enough to afford it: its
        // first move should refute, and without a hash move it is a guess
        if (cut_node && depth >= 5)
            depth--;
        g_stats.iir_reductions++;
    }

    // Tunable search constants (SPSAParams, luminex.h); the move lambdas below use them too
    const SPSAParams& sp = SPSAParams::get();

    // Reverse futility pruning (static null move): if eval is far above beta, prune immediately
    // Also less aggressive when eval is uncertain
    {
        int rev_margin = sp.rev_fut_coeff * depth + ((ss->improving || opponent_worsening) ? 0 : sp.rfp_not_improving);
        rev_margin += std::min(eval_uncertainty / 2, 80);  // Up to 80cp extra margin when uncertain
        // Not in a singular verification: ProbCut and the null move skip it too,
        // since pruning there shortcuts the measurement it exists to make
        if (!pv_node && !pos.is_check() && depth <= 8 && eval - rev_margin >= beta && !ss->excluded_move) {
            g_stats.rev_futility_prunes++;
            return eval;
        }
    }

    // Razoring: at low depths, if eval is far below alpha, try qsearch to confirm
    if (!pv_node && !pos.is_check() && depth <= 4) {
        Value razor_margin = sp.razor_base + depth * depth * sp.razor_coeff;
        if (eval + razor_margin < alpha) {
            // qsearch fail-high against the (alpha-1, alpha) window returns
            // exactly alpha, which is an upper bound, not a confirmed fail-low
            Value qsearch_value = qsearch(pos, ss, alpha - 1, alpha, 0);
            if (qsearch_value < alpha) {
                g_stats.razoring_prunes++;
                return qsearch_value;  // Confirmed losing, prune
            }
        }
    }

    // Null move pruning. R grows continuously with depth and with how far
    // eval sits above beta. Consecutive nulls are banned (a second null
    // proves nothing the first didn't) and nulls are banned inside a
    // verification search's ply window. The side to move needs a piece of
    // its own: with only king and pawns, passing is the move zugzwang
    // forbids, whatever the opponent holds. piece_count (both sides'
    // pieces) still sizes R and the verification.
    int piece_count = popcount(pos.pieces()) - popcount(pos.pieces(PAWN)) - 2;
    const Color stm = pos.side_to_move();
    int own_pieces = popcount(pos.pieces(stm)) - popcount(pos.pieces(stm, PAWN)) - 1;
    bool null_move_ok = !pv_node && !pos.is_check() && depth >= 2 && own_pieces >= 1 &&
                          eval >= beta + (depth <= sp.nmp_shallow_depth ? sp.nmp_shallow_margin : 0) &&
                          !ss->excluded_move &&
                          (ss - 1)->current_move != MOVE_NULL &&
                          ss->ply >= worker->nmp_disabled_ply;

    if (null_move_ok) {
        // The child reads this ply as its (ss-1): MOVE_NULL bans a second null,
        // NO_PIECE keeps it out of the continuation histories, and no LMR
        // reduction was applied to reach it.
        ss->current_move = MOVE_NULL;
        ss->moved_piece = NO_PIECE;
        ss->reduction = 0;
        pos.do_null_move();

        int margin = std::max(int(eval) - int(beta), 0);
        int R = sp.nmp_base + depth * 100 / sp.nmp_depth_div + std::min(margin / sp.nmp_eval_div, 3);

        if (piece_count < 4) R -= 1;

        R = std::max(2, std::min(R, depth - 1));
        Value null_value = -search_worker(pos, ss + 1, -beta, -beta + 1, depth - R, !cut_node);
        pos.undo_null_move();

        if (null_value >= beta) {
            // Distrust mate and table-win scores from null move
            if (null_value >= VALUE_TB_WIN_IN_MAX_PLY) null_value = beta;

            // Verification: same position, nulls banned for the first
            // 3/4 of the remaining depth. High depth always verifies; low
            // piece counts verify early (zugzwang-prone endgames).
            if (depth >= 14 || (piece_count < 4 && depth >= 6)) {
                int saved_disable_ply = worker->nmp_disabled_ply;
                worker->nmp_disabled_ply = ss->ply + 3 * (depth - R) / 4;
                Value verify = search_worker(pos, ss, beta - 1, beta, depth - R, !cut_node);
                worker->nmp_disabled_ply = saved_disable_ply;
                if (verify >= beta) {
                    g_stats.null_move_prunes++;
                    return null_value;
                }
            } else {
                g_stats.null_move_prunes++;
                return null_value;
            }
        }
    }

    // ProbCut - if a capture is obviously good enough, verify with shallow search
    // Skipped in excluded nodes: pruning the singular verification would
    // shortcut the very measurement the verification exists to make.
    if (!pv_node && depth >= 5 && !pos.is_check() && ss->ply >= 1 && !ss->excluded_move) {
        Value rbeta = std::min(beta + sp.probcut_margin, VALUE_INFINITE - 200);
        int rdepth = depth - 3;

        // Dynamic SEE threshold: capture must gain enough to reach rbeta from eval
        Value see_threshold = Value(std::max(int(rbeta - eval), 0));

        MoveStorage<MAX_MOVES> probcut_storage;
        ScoredMove* const probcut_moves = probcut_storage.data();
        ScoredMove* probcut_end = generate<MOVES_CAPTURES>(pos, probcut_moves);

        for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            Move m = it->move;

            // Skip captures that can't reach rbeta
            if (!pos.see_ge(m, see_threshold)) continue;

            // CRITICAL FIX: Check move is legal before do_move
            // This prevents analyzing positions where our king is in check
            if (!pos.legal(m)) continue;

            // The child's (ss-1) must describe this capture, not a stale move
            ss->current_move = m;
            ss->moved_piece = pos.piece_on(m.from());
            ss->reduction = 0;
            if (!pos.do_move(m)) continue;

            // The capture must hold in qsearch first: one whose exchange does not
            // reach ProbCut's beta there is not worth the reduced search
            Value value = -qsearch(pos, ss + 1, -rbeta, -rbeta + 1, 0);
            // Shallow search with reduced beta
            if (value >= rbeta)
                value = -search_worker(pos, ss + 1, -rbeta, -rbeta + 1, rdepth, !cut_node);

            pos.undo_move(m);

            if (value >= rbeta) {
                // Shallow search confirms this move is very good - prune
                g_stats.probcut_prunes++;
                return value;
            }
        }
    }

    // ================================================================
    // Staged move generation: moves are searched in strict priority
    // phases and each phase is generated only if no cutoff occurred —
    //   Phase 1: TT move (free - already known)
    //   Phase 2: Captures + promotions (MOVES_CAPTURES)
    //   Phase 3: Quiet moves (MOVES_QUIETS) - only if needed
    // Most positions cut off on the TT move or a capture, so quiet
    // generation is skipped entirely.
    // ================================================================

    Value best_value = -VALUE_INFINITE;
    int moves_played = 0;
    bool any_legal_move = false;  // Track if any legal move exists (vs all pruned)

    // Track quiet moves for history gravity (penalizing non-cutoff moves)
    Move quiets_searched[64];
    int quiet_count = 0;

    // Track captures for capture history malus (penalizing fail-low captures)
    Move capturesSearched[64];
    Piece capturesSearched_piece[64];
    PieceType capturesSearched_cap[64];
    int capturesSearched_count = 0;

    // Internal Iterative Deepening: if no TT move at PV nodes, search at reduced depth
    // to populate TT with a good move for ordering
    if (pv_node && tt_move == MOVE_NONE && depth >= 4) {
        search_worker(pos, ss, alpha, beta, depth - 2, false);
        TTEntry* iid_tte = TT.probe(pos.key(), found);
        if (found) {
            Move iid_move = iid_tte->move();
            if (iid_move && iid_move.from() < SQUARE_NONE && iid_move.to() < SQUARE_NONE && pos.legal(iid_move)) {
                tt_move = iid_move;
            }
        }
    }

    // Singular extension: check if TT move is significantly better than alternatives
    int singular_extension = 0;
    // Don't extend shuffling moves
    bool is_shuffling = false;
    if (ss->ply >= 4 && !tt_move.is_capture() &&
        (ss - 2)->moved_piece != NO_PIECE && (ss - 4)->moved_piece != NO_PIECE) {
        is_shuffling = tt_move.from() == (ss - 2)->current_move.to() &&
                       (ss - 2)->current_move.from() == (ss - 4)->current_move.to();
    }
    if (tt_move != MOVE_NONE && !pv_node && found && tt_depth >= depth - 3 && depth >= 6 &&
        (tt_bound_probed & BOUND_LOWER) && abs(tt_value) < VALUE_KNOWN_WIN && !is_shuffling
        // A verification search runs no singular test of its own: the inner
        // test's reset of excluded_move wiped the outer exclusion, and the
        // outer verification then searched the move it excluded
        && !ss->excluded_move) {
        // Singular margin scales with depth; _singular_margin default 200
        // reproduces the prior depth*10/16 (= depth*200/320) exactly.
        Value sBeta = Value(tt_value - depth * sp._singular_margin / 320);
        ss->excluded_move = tt_move;
        Value singular_value = search_worker(pos, ss, sBeta - 1, sBeta, (depth - 1) / 2, !cut_node);
        ss->excluded_move = MOVE_NONE;
        if (singular_value < sBeta) {
            singular_extension = 1;
            // Double extension: if move is EXTREMELY singular (fails by a lot),
            // double extension for strongly singular moves
            if (singular_value < sBeta - depth * sp.dext_margin / 16) {
                singular_extension = 2;
                // Triple extension: a move whose rivals fail low by more than
                // three plies' worth (depth * 48 / 16) is extended once more
                // (SPRT 309: +3.30 +- 2.56 over the double extension alone)
                if (singular_value < sBeta - depth * 48 / 16)
                    singular_extension = 3;
            }
        } else if (singular_value >= beta) {
            // Multi-cut: other moves are also good enough to beat beta
            // Return immediately without searching further
            return singular_value;
        } else if (tt_value >= beta) {
            // TT move is NOT singular but expected to beat beta
            // Negative extension: reduce depth for non-singular expected cutoff
            singular_extension = -2;
        } else if (cut_node) {
            singular_extension = -1;
        }
    }

    // Precompute enemy king zone for LMR (nearly free: one king lookup per node)
    Square enemy_ksq = pos.king_sq(Color(pos.side_to_move() ^ 1));

    // Helper lambda: compute LMR reduction for a move (takes gives_chk to avoid recomputation)
    auto compute_reduction = [&](Move m, int mp, bool gives_chk) -> int {
        // Called for quiet moves only; losing captures take a fixed reduction
        const int* red_table = reductions_quiet;
        int d_idx = std::max(depth - 1, 1);
        int m_idx = std::max(mp, 1);
        if (d_idx >= 64) d_idx = 63;
        if (m_idx >= 64) m_idx = 63;
        // The cut-node and ttPv (PV positions from TT get less reduction)
        // adjustments are tunable in 1024ths of a ply, so they join the table
        // product before the rounding division. The sum can go negative, so
        // the division floors.
        int reduction_1024 = red_table[d_idx] * red_table[m_idx] + LMR_DENOM / 2;
        if (cut_node) reduction_1024 += sp.lmr_cut_node;
        if (ttPv) reduction_1024 -= sp.lmr_ttpv;
        int reduction = reduction_1024 >= 0 ? reduction_1024 / LMR_DENOM
                                            : -((-reduction_1024 + LMR_DENOM - 1) / LMR_DENOM);
        if (!ss->improving && !opponent_worsening) reduction += 1;
        // Deep worsening: position declining over 4 plies, search less aggressively
        if (!ss->improving && !ss->improving_deep && !opponent_worsening) reduction += 1;

        // TT move gets less reduction
        if (m == tt_move) reduction -= 1;

        // History-based adjustment: combine plain + counter + continuation
        Piece pc = pos.piece_on(m.from());
        if (pc != NO_PIECE) {
            int history_score = combined_history(worker, ss, pc, m.to());

            // History influence on reduction, clamped to prevent extreme adjustments
            reduction -= std::max(-3, std::min(3, history_score / sp.lmr_hist_div));
        }

        // Reduce less for killer moves
        if (m == worker->killers[ss->ply][0]) reduction -= 1;

        // Counter-move LMR bonus removed: counter-moves already get +40000
        // in move ordering, ensuring they're searched early. The LMR -1
        // was making pruning less aggressive for counter-moves.

        // Check-giving moves: reduce less (use pre-computed value)
        if (gives_chk) reduction -= 1;

        // Promotion moves: reduce less
        if (m.is_promotion()) reduction -= 1;

        // Pawn advancing to 7th rank: about to promote, extremely forcing
        // The opponent MUST respond to this (Capablanca)
        {
            PieceType pt = piece_type_of(pos.piece_on(m.from()));
            if (pt == PAWN) {
                Color us = pos.side_to_move();
                Rank to_rank = rank_of(m.to());
                if (relative_rank(us, to_rank) >= RANK_7) {
                    reduction -= 1;
                }
            }
        }

        // Castling: king safety is paramount, never reduce aggressively
        if (m.is_castling()) reduction -= 1;

        // TT-move-noisy LMR: if TT found a tactical (capture) solution,
        // quiet moves are less likely to beat it — reduce more
        if (!m.is_capture() && !m.is_promotion() && tt_move.is_capture()) reduction += 1;

        // Capture-response LMR: after opponent's capture, quiets are less
        // likely to be best — recapture is usually the critical response.
        if (!m.is_capture() && !m.is_promotion() && depth >= 4 && ss->ply >= 1
            && (ss - 1)->current_move.is_capture()) {
            reduction += 1;
        }

        // Centralization removed from LMR: the move ordering centralization
        // bonus already handles prioritization. Reducing less for central
        // squares in LMR was saving ~0 computation but making LMR less
        // aggressive for common knight/bishop center moves.

        // King-zone LMR bonus removed: move ordering already prioritizes
        // king-zone moves via the 3000 bonus. The LMR reduction was
        // making LMR less aggressive for king-adjacent moves.

        // Eval-adaptive: use eval-to-beta distance to adjust reductions
        // Far above beta = position is clearly winning, reduce more
        // Near alpha = critical position, reduce less
        if (!pos.is_check()) {
            int eval_margin = int(eval) - int(alpha);
            if (eval_margin > 250) reduction += 1;
            else if (eval_margin > -50 && eval_margin < 100) reduction -= 1;
        }

        return std::max(1, std::min(reduction, depth - 2));
    };

    // Helper lambda: compute check extension for a move. Handles direct
    // checks by the moved piece, discovered checks (the moved piece vacates
    // a line to the enemy king), castling rook checks, promotion checks
    // (checks as the promoted piece type), and en passant discovered checks.
    auto gives_check = [&](Move m) -> bool {
        Color us = pos.side_to_move();
        Color them = Color(us ^ 1);
        Square opp_ksq = pos.king_sq(them);
        Bitboard occ = pos.pieces();
        Square from = m.from();
        Square to = m.to();

        // Occupancy after the move: remove from-square, add to-square,
        // remove EP-captured pawn if applicable
        Bitboard occ_after = (occ ^ square_bb(from)) | square_bb(to);
        if (m.is_en_passant()) {
            occ_after ^= square_bb(Square(to - (us == WHITE ? 8 : -8)));
        }
        if (m.is_castling()) {
            // The rook moves too; approximate by removing both and adding
            // the king and rook destinations
            Square rfrom, rto;
            if (to > from) { rfrom = Square(from + 3); rto = Square(from + 1); }
            else            { rfrom = Square(from - 4); rto = Square(from - 1); }
            occ_after ^= square_bb(rfrom) | square_bb(rto);
        }

        Bitboard our_bishops = pos.pieces(us, BISHOP, QUEEN) & ~square_bb(from);
        Bitboard our_rooks   = pos.pieces(us, ROOK, QUEEN) & ~square_bb(from);
        // The castling rook has left its start square, so it gives no
        // discovered check from there
        if (m.is_castling())
            our_rooks &= ~square_bb(to > from ? Square(from + 3) : Square(from - 4));

        // Direct check by the moved piece (promotions check as the new
        // type; castling is handled separately below via the rook square)
        PieceType pt = m.is_promotion() ? m.promotion_type()
                      : piece_type_of(pos.piece_on(from));

        bool direct = false;
        if (pt == PAWN) {
            direct = (pawn_attacks_bb(us, to) & square_bb(opp_ksq)) != 0;
        } else if (pt == KNIGHT) {
            direct = (knight_attacks_bb(to) & square_bb(opp_ksq)) != 0;
        } else if (pt == BISHOP) {
            direct = (bishop_attacks_bb(to, occ_after) & square_bb(opp_ksq)) != 0;
        } else if (pt == ROOK) {
            direct = (rook_attacks_bb(to, occ_after) & square_bb(opp_ksq)) != 0;
        } else if (pt == QUEEN) {
            direct = (bishop_attacks_bb(to, occ_after) & square_bb(opp_ksq)) != 0
                   || (rook_attacks_bb(to, occ_after) & square_bb(opp_ksq)) != 0;
        }
        // Castling: the rook (not the king) may give check from its
        // destination square
        if (m.is_castling() && !direct) {
            Square rto = Square(to + (to > from ? -1 : 1));
            direct = (rook_attacks_bb(rto, occ_after) & square_bb(opp_ksq)) != 0;
        }
        if (direct) return true;

        // Discovered check: another slider now attacks the king through
        // the vacated from-square (or the EP-captured pawn's square)
        Bitboard bishop_snipers = bishop_attacks_bb(opp_ksq, occ_after) & our_bishops;
        Bitboard rook_snipers   = rook_attacks_bb(opp_ksq, occ_after) & our_rooks;

        return bishop_snipers != 0 || rook_snipers != 0;
    };

    // Late move pruning: past a depth-dependent move count, quiet moves
    // other than the killers are not searched. Positions that are
    // improving, or whose opponent is worsening, keep one more move.
    // Quiets arrive ordered by history, so the skipped moves are the
    // ones it rates lowest. The count is tunable in hundredths of a move.
    // Of what the rule reads, only moves_played and best_value change in
    // the move loop, and both only grow: once it applies to one quiet move,
    // it applies to every quiet move after it.
    const int lmp_threshold = (sp.lmp_base + ((ss->improving || opponent_worsening) ? 100 : 0)
                               + depth * depth * sp.lmp_coeff) / 100;
    auto lmp_applies = [&]() {
        return !pv_node && depth <= 8 && moves_played >= lmp_threshold
            && best_value > -VALUE_TB_WIN_IN_MAX_PLY;   // not while every searched move is mated or lost
    };

    // Helper lambda: search a single move, return true if beta cutoff
    auto search_move = [&](Move m, bool is_quiet) -> bool {
        if (stop.load(std::memory_order_relaxed)) return false;

        // Skip excluded move (used by singular extension)
        if (m == ss->excluded_move) return false;

        // Save captured piece type before do_move (for capture history update)
        // EP captures have the captured pawn on a different square than m.to()
        PieceType captured_pt = PT_NONE;
        if (m.is_en_passant()) {
            captured_pt = PAWN;
        } else if (m.is_capture()) {
            captured_pt = pos.piece_type_on(m.to());
        }

        // Skip pseudo_legal check: moves from generator are already pseudo-legal
        if (!pos.legal(m, true)) return false;  // Skip pseudo_legal check for generated moves
        any_legal_move = true;  // Legal move exists (even if later pruned)

        // Continuation pruning: skip quiet moves with very poor history at low depth
        // Combined counter+continuation history
        // Not while every searched move is mated: the node's bound would not
        // cover the moves this skips, and it would claim a mate it has not proven
        if (is_quiet && !pv_node && depth <= 4 && moves_played > 0
            && best_value > -VALUE_TB_WIN_IN_MAX_PLY) {
            Piece pc = pos.piece_on(m.from());
            if (pc != NO_PIECE) {
                int hist_score = combined_history(worker, ss, pc, m.to());
                // Prune if history is very negative (move has historically been bad)
                if (hist_score < sp.hist_prune_base - sp.hist_prune_coeff * (depth - 1)) {
                    g_stats.history_prunes++;
                    return false;
                }
            }
        }

        // Late move pruning (lmp_applies above)
        if (is_quiet && lmp_applies()
            && m != worker->killers[ss->ply][0] && m != worker->killers[ss->ply][1]) {
            g_stats.lmp_prunes++;
            return false;
        }

        // Futility pruning: skip quiet moves that can't improve alpha
        if (is_quiet && !pv_node && !pos.is_check() && depth <= 5) {
            int margin = depth * sp.fut_coeff + (ss->improving ? sp.fut_improving : sp.fut_base);
            margin += std::min(eval_uncertainty / 3, 50);  // Less pruning when eval uncertain
            if (eval + margin < alpha) {
                g_stats.futility_prunes++;
                // Fail-soft: the pruned move is worth at most eval + margin, so
                // the node's upper bound must cover it, not the searched moves
                // alone
                if (eval + margin > best_value && std::abs(eval) < VALUE_KNOWN_WIN)
                    best_value = Value(eval + margin);
                return false;
            }
        }

        // Late Move Reduction: reduce moves that are unlikely to be best
        // Apply LMR to quiet moves and losing captures (SEE < 0), from the
        // second move at non-PV nodes and the fourth at PV nodes
        // But NEVER reduce moves that give check — they are forcing
        Depth new_depth = depth - 1;
        int lmr_reduction = 0;  // actual reduction, before extensions
        bool gives_chk = gives_check(m);
        bool is_losing_capture = m.is_capture() && !m.is_promotion() && depth >= 1 &&
                                  !pos.see_ge(m, VALUE_ZERO);
        // A good capture after the first move is reduced too, at a node that is
        // not PV: searched in full it cost most of an expected CUT node's work
        // on moves that rarely cut
        const bool cap_lmr = !pv_node && m.is_capture() && !m.is_promotion() && !is_losing_capture;
        bool do_lmr = depth >= 3 && moves_played >= (pv_node ? 3 : 1) &&
                      (is_quiet || is_losing_capture || cap_lmr)
                      // a quiet check is reduced too at a node that is not PV
                      // (compute_reduction takes a ply less for a check)
                      && (!gives_chk || (!pv_node && is_quiet));

        if (do_lmr) g_stats.lmr_total++;

        if (do_lmr) {
            int reduction;
            // Losing captures get aggressive fixed reduction (they're almost never best)
            if (is_losing_capture) {
                reduction = gives_chk ? 2 : 3;
            } else if (cap_lmr) {
                // the table's reduction, the cut-node and ttPv terms, a ply less
                // than a quiet move: a capture is more forcing (the ttPv term and
                // the floor division are the quiet formula's, which this copy lacked)
                const int r1024 = reductions_quiet[std::min(std::max(depth - 1, 1), 63)]
                                * reductions_quiet[std::min(std::max(moves_played, 1), 63)]
                                + LMR_DENOM / 2 + (cut_node ? sp.lmr_cut_node : 0)
                                - (ttPv ? sp.lmr_ttpv : 0);
                const int r_plies = r1024 >= 0 ? r1024 / LMR_DENOM : -((-r1024 + LMR_DENOM - 1) / LMR_DENOM);
                reduction = std::max(0, r_plies - 1);
            } else {
                reduction = compute_reduction(m, moves_played, gives_chk);
            }
            // Reduce less in PV nodes
            if (pv_node) reduction = std::max(1, reduction - 1);
            new_depth = depth - 1 - reduction;
            if (new_depth < 1) new_depth = 1;
            lmr_reduction = depth - 1 - new_depth;
        }

        // Extensions
        int ext_count = 0;
        if (m == tt_move) {
            ext_count += singular_extension;
            if (singular_extension > 0) g_stats.singular_extensions++;
        }
        // Only a check that does not lose material is extended: a check whose
        // piece is simply taken leaves nothing forcing to look deeper into.
        // Recaptures get no extension; they are captures the search already
        // orders first and qsearch resolves.
        if (gives_chk && pos.see_ge(m, VALUE_ZERO)) {
            ext_count++;
            g_stats.check_extensions++;
        }
        // Forcing line extension. If we're 3+ plies deep in a sequence
        // of checks, this is a forcing tactical line — extend to see the conclusion.
        // Individual check extensions handle single checks, but long forcing sequences
        // need extra depth because LMR aggressively reduces them as "late moves".
        // Only apply when no other extension is active to avoid compounding.
        if (ss->forced_ply_count >= 3 && ext_count == 0 && depth >= 4) {
            ext_count++;
        }
        // Depth-explosion guard: a line of checks + singular doubles could
        // otherwise extend faster than depth shrinks
        // At most three plies a node, so the triple extension reaches the tree
        if (ext_count > 3) ext_count = 3;
        // No extension once the path is ext_path_cap/4 of the iteration's depth
        if (sp.ext_path_cap && ext_count > 0 && 4 * ss->ply >= sp.ext_path_cap * iter_depth) ext_count = 0;
        new_depth += ext_count;
        // Every full-window search must keep the extension. The pre-fix code
        // passed literal depth - 1 at all full-depth call sites, so extensions
        // only ever reached the reduced LMR search — check, singular, recapture
        //
        const int full_depth = depth - 1 + ext_count;

        // Futility at the child's depth. A late quiet move whose child would leave on entry by reverse futility,
        // judged with this node's eval at the child's reduced depth, is not made: the child's own test applied
        // here. The shape is Stockfish's futility on the LMR depth; the margin is our reverse-futility margin.
        // g = alpha - (eval + the child's margin when not improving) must reach child_fut_margin. Fail-soft like
        // the futility rule above: the skipped move is worth at most eval plus the child's margin.
        if (is_quiet && !pv_node && !pos.is_check() && !gives_chk && m != tt_move
            && ext_count == 0 && moves_played > 0 && ss->ply < MAX_PLY && m != worker->killers[ss->ply][0]
            && m != worker->killers[ss->ply][1] && new_depth >= 1 && new_depth <= 8
            && std::abs(int(eval)) < VALUE_KNOWN_WIN && best_value > -VALUE_TB_WIN_IN_MAX_PLY) {
            const int child_margin = sp.rev_fut_coeff * new_depth + sp.rfp_not_improving;
            if (int(alpha) - (int(eval) + child_margin) >= sp.child_fut_margin) {
                g_stats.futility_prunes++;
                if (eval + child_margin > best_value) best_value = Value(eval + child_margin);
                return false;
            }
        }

        // Quiet SEE pruning at the child's depth. Of the same late quiet moves as the rule above, one whose static
        // exchange is below its child depth band's threshold is not made; a child deeper than 8 plies is not pruned
        // this way. The shape is Stockfish's SEE pruning on the LMR depth; the bands and thresholds are ours, from
        // the quiet SEE probe (per band, the share of the tree a threshold saves against the cuts it misses).
        if (is_quiet && !pv_node && !pos.is_check() && !gives_chk && m != tt_move
            && ext_count == 0 && moves_played > 0 && ss->ply < MAX_PLY && m != worker->killers[ss->ply][0]
            && m != worker->killers[ss->ply][1] && new_depth <= 8
            && std::abs(int(eval)) < VALUE_KNOWN_WIN && best_value > -VALUE_TB_WIN_IN_MAX_PLY) {
            const int thr = new_depth <= 1 ? sp.quiet_see1 : new_depth == 2 ? sp.quiet_see2
                          : new_depth == 3 ? sp.quiet_see3 : new_depth <= 5 ? sp.quiet_see4 : sp.quiet_see5;
            if (!pos.see_ge(m, Value(thr))) {
                g_stats.futility_prunes++;
                return false;
            }
        }

        // Capture SEE pruning at shallow depth. After the node's first move, at a non-PV node not in check, a losing
        // capture that gives no check and is not the TT move is not made when its static exchange is below the
        // depth's threshold; at depth 3 and deeper every capture is searched. Stockfish prunes captures by SEE with
        // a threshold that grows with depth; the depths and thresholds are ours, from the capture probe.
        if (depth <= 2 && is_losing_capture && !gives_chk && !pv_node && !pos.is_check() && m != tt_move
            && moves_played > 0 && std::abs(int(eval)) < VALUE_KNOWN_WIN && best_value > -VALUE_TB_WIN_IN_MAX_PLY
            && !pos.see_ge(m, Value(depth <= 1 ? sp.capture_see1 : sp.capture_see2))) {
            g_stats.futility_prunes++;
            return false;
        }

        // Store current move and moved piece for counter-move history
        ss->current_move = m;
        ss->moved_piece = pos.piece_on(m.from());
        // Store the actual LMR reduction, not LMR-minus-extensions: the
        // hindsight depth adjustment reads (ss-1)->reduction and extension
        // credits were cancelling real reductions out of that signal.
        ss->reduction = lmr_reduction;

        if (!pos.do_move(m)) {
            return false;
        }
        prefetch_eval_cache(pos.key());

        Value value;
        if (do_lmr && new_depth > 0) {
            // LMR: reduced zero-window search
            value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, new_depth, !cut_node);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return false;
            }
            // A reduced move that beats alpha is searched again unreduced
            // with a zero window. Its depth follows the reduced score: far
            // above the current best earns a ply more, barely above alpha a
            // ply less. Only a PV node whose score lands inside (alpha, beta)
            // then pays for the full window, as a PV child.
            ss->reduction = 0;   // the re-search is not a reduced child: the child's hindsight rule reads this
            if (value > alpha) {
                g_stats.lmr_researches++;
                int r_depth = full_depth;
                if (best_value > -VALUE_INFINITE && value > best_value + 64 + 8 * full_depth)
                    r_depth++;
                else if (value < alpha + 8 && r_depth > 1)
                    r_depth--;
                // Not at a depth the reduced search already ran: it would repeat it.
                // A capture whose reduction came out 0 (the second move always:
                // reductions_quiet[1] = 0) already searched at full depth: no
                // deeper re-search either
                if (r_depth > new_depth && new_depth < full_depth)
                    value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, r_depth, !cut_node);
                if (stop.load(std::memory_order_relaxed)) {
                    pos.undo_move(m);
                    return false;
                }
                if (pv_node && value > alpha && value < beta) {
                    value = -search_worker(pos, ss + 1, -beta, -alpha, r_depth, false);
                    if (stop.load(std::memory_order_relaxed)) {
                        pos.undo_move(m);
                        return false;
                    }
                }
            }
        } else if (moves_played > 0) {
            // PVS: zero-window scout search for non-first moves
            value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, full_depth, !cut_node);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return false;
            }
            // Re-search with full window if scout found improvement
            if (value > alpha && value < beta) {
                value = -search_worker(pos, ss + 1, -beta, -alpha, full_depth, false);
                if (stop.load(std::memory_order_relaxed)) {
                    pos.undo_move(m);
                    return false;
                }
            }
        } else {
            // First move: full window search; at a non-PV node the child is
            // the opposite node type, like every later move's
            value = -search_worker(pos, ss + 1, -beta, -alpha, full_depth, !pv_node && !cut_node);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return false;
            }
        }

        pos.undo_move(m);

        int moves_played_before = moves_played;
        moves_played++;
        if (is_quiet) g_stats.quiets_searched++;
        else g_stats.captures_searched++;

        // Track quiet moves for history gravity
        if (is_quiet && quiet_count < 64) {
            quiets_searched[quiet_count++] = m;
        }

        // Track captures for capture history malus
        if (!is_quiet && captured_pt != PT_NONE && capturesSearched_count < 64) {
            capturesSearched[capturesSearched_count] = m;
            capturesSearched_piece[capturesSearched_count] = pos.piece_on(m.from());
            capturesSearched_cap[capturesSearched_count] = captured_pt;
            capturesSearched_count++;
        }

        if (value > best_value) {
            best_value = value;
            best_move_found = m;

            if (value > alpha) {
                alpha = value;

                // Update PV (guard against array overflow)
                if (ss->ply < 63) {
                    ss->pv[ss->ply] = m;
                    int i = 0;
                    for (; (ss + 1)->pv[(ss + 1)->ply + i] != MOVE_NONE && ss->ply + 1 + i < 63; ++i) {
                        ss->pv[ss->ply + 1 + i] = (ss + 1)->pv[(ss + 1)->ply + i];
                    }
                    ss->pv[ss->ply + 1 + i] = MOVE_NONE;
                }

                if (value >= beta) {
                // Beta cutoff - update killers, history and counter-move history
                if (is_quiet && ss->ply < MAX_PLY) {
                    if (m != worker->killers[ss->ply][0]) {
                        worker->killers[ss->ply][1] = worker->killers[ss->ply][0];
                        worker->killers[ss->ply][0] = m;
                    }
                    Piece pc = ss->moved_piece;
                    if (pc != NO_PIECE) {
                        // Quadratic stat bonus
                        int bonus = hist_bonus(depth);
                        // Gravity formula for plain history
                        int& h = worker->history[int(pc)][int(m.to())];
                        h += bonus - h * abs(bonus) / 16368;

                        // Counter-move history (1-ply: opponent's last move)
                        if (ss->ply >= 1 && (ss - 1)->current_move != MOVE_NONE && (ss - 1)->moved_piece != NO_PIECE) {
                            Move prev_move = (ss - 1)->current_move;
                            Piece prev_pc = (ss - 1)->moved_piece;
                            int& cm = worker->counter_moves[int(prev_pc)][int(prev_move.to())][int(pc)][int(m.to())];
                            cm += bonus - cm * abs(bonus) / 16368;
                            worker->counter_move_table[int(prev_pc)][int(prev_move.to())] = m;
                        }

                        // Continuation history (2-ply: our own previous move)
                        if (ss->ply >= 2 && (ss - 2)->current_move != MOVE_NONE && (ss - 2)->moved_piece != NO_PIECE) {
                            Move prev2_move = (ss - 2)->current_move;
                            Piece prev2_pc = (ss - 2)->moved_piece;
                            int& ch = worker->continuation_history[int(prev2_pc)][int(prev2_move.to())][int(pc)][int(m.to())];
                            ch += bonus - ch * abs(bonus) / 16368;
                        }

                        // Low-ply history bonus (plies 1-3)
                        if (ss->ply >= 1 && ss->ply <= 3) {
                            int& lh = worker->low_ply_history[ss->ply][int(pc)][int(m.to())];
                            lh += bonus - lh * abs(bonus) / 16368;
                        }
                    }
                } // end quiet-cutoff updates

                // Capture history bonus for capture moves that caused cutoff
                if (!is_quiet && ss->ply < MAX_PLY && captured_pt != PT_NONE) {
                    int cap_bonus = hist_bonus(depth);
                    int& ch = worker->capture_history[int(ss->moved_piece)][int(m.to())][int(captured_pt)];
                    ch += cap_bonus - ch * std::abs(cap_bonus) / 16368;
                }
                // Capture history malus for fail-low captures
                if (ss->ply < MAX_PLY) {
                int cap_malus = hist_malus(depth);
                // Every capture searched is penalized except the cutoff move, when
                // it is the last capture searched (a non-capture promotion is not
                // in the list)
                int cap_malus_end = (!is_quiet && capturesSearched_count > 0 && capturesSearched[capturesSearched_count - 1] == m)
                                  ? capturesSearched_count - 1 : capturesSearched_count;
                for (int i = 0; i < cap_malus_end; ++i) {
                    int& ch = worker->capture_history[int(capturesSearched_piece[i])][int(capturesSearched[i].to())][int(capturesSearched_cap[i])];
                    ch += cap_malus - ch * abs(cap_malus) / 16368;
                }
                // History gravity malus for non-cutoff quiet moves (use stat_bonus formula)
                int malus = hist_malus(depth);
                // If capture caused cutoff: penalize ALL quiets. If quiet caused cutoff: skip the best quiet.
                int quiet_malus_end = !is_quiet ? quiet_count : (quiet_count > 0 ? quiet_count - 1 : 0);
                for (int i = 0; i < quiet_malus_end; ++i) {
                    Move qm = quiets_searched[i];
                    Piece qpc = pos.piece_on(qm.from());
                    if (qpc != NO_PIECE) {
                        int& h = worker->history[int(qpc)][int(qm.to())];
                        h += malus - h * abs(malus) / 16368;
                        if (ss->ply >= 1 && (ss - 1)->current_move != MOVE_NONE && (ss - 1)->moved_piece != NO_PIECE) {
                            Move prev_move = (ss - 1)->current_move;
                            Piece prev_pc = (ss - 1)->moved_piece;
                            int& cm = worker->counter_moves[int(prev_pc)][int(prev_move.to())][int(qpc)][int(qm.to())];
                            cm += malus - cm * abs(malus) / 16368;
                        }
                        if (ss->ply >= 2 && (ss - 2)->current_move != MOVE_NONE && (ss - 2)->moved_piece != NO_PIECE) {
                            Move prev2_move = (ss - 2)->current_move;
                            Piece prev2_pc = (ss - 2)->moved_piece;
                            int& ch = worker->continuation_history[int(prev2_pc)][int(prev2_move.to())][int(qpc)][int(qm.to())];
                            ch += malus - ch * abs(malus) / 16368;
                        }
                        // Low-ply history malus (plies 1-3)
                        if (ss->ply >= 1 && ss->ply <= 3) {
                            int& lh = worker->low_ply_history[ss->ply][int(qpc)][int(qm.to())];
                            lh += malus - lh * abs(malus) / 16368;
                        }
                    }
                }
                } // end common malus updates
                // An excluded (singular verification) node searched a different
                // move set than its key describes: it must not write the entry.
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move
                    && TT.should_store(tte, found, depth + sp.tt_store_slack)) {
                    tte->save(pos.key(), value_to_tt(value, ss->ply), pv_node, BOUND_LOWER, depth, m, tt_store_eval, TT.generation());
                }
                // A cutoff proves the node is worth at least `value`. Above the
                // static eval, that says the eval was too low here, so cut nodes
                // teach the correction history too, not only fail-low ends.
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move && !pv_node
                    && !pos.is_check() && !m.is_capture() && value > eval && !known_eg
                    && std::abs(value) < VALUE_KNOWN_WIN && std::abs(eval) < VALUE_KNOWN_WIN
                    && depth >= 2) {
                    update_all_corrections(pos, depth, value - eval);
                }
                if (moves_played_before == 0) g_stats.first_move_cutoffs++;
                return true;  // beta cutoff
                }
            }
        }
        return false;  // no cutoff
    };

    // ========================================
    // PHASE 1: TT move (already known, free)
    // ========================================
    if (tt_move != MOVE_NONE) {
        bool tt_is_quiet = !tt_move.is_capture() && !tt_move.is_promotion();
        if (search_move(tt_move, tt_is_quiet)) {
            // TT move caused cutoff - early return
            if (!stop.load(std::memory_order_relaxed)) {
                g_stats.pmg_tt_cutoffs++;
                return best_value;
            }
        }
    }

    // ========================================
    // PHASE 2: Good captures + promotions (SEE >= 0)
    // Bad captures (SEE < 0) deferred to Phase 4 (after quiets)
    // ========================================
    MoveStorage<64> bad_storage;
    ScoredMove* const bad_captures = bad_storage.data();
    int bad_cap_count = 0;
    {
        MoveStorage<MAX_MOVES> capture_storage;
        ScoredMove* const captures = capture_storage.data();
        ScoredMove* cap_end = generate<MOVES_CAPTURES>(pos, captures);
        g_stats.captures_generated += (cap_end - captures);

        // Precompute enemy king check rays for capture check bonus
        Square cap_opp_ksq = pos.king_sq(Color(pos.side_to_move() ^ 1));

        // Score captures: MVV-LVA + SEE classification + check bonus
        // Separate good (SEE >= 0) from bad (SEE < 0)
        static constexpr int piece_value[] = {100, 320, 330, 500, 900, 20000, 0};
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched in Phase 1, skip
            } else if (m.is_promotion()) {
                score = 1800000 + m.promotion_type() * 10000;
            } else {
                // EP target square is empty; treat the victim as a pawn so
                // the 7-entry value/history tables stay in bounds.
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                PieceType attacker = pos.piece_type_on(m.from());
                int mvv_lva = piece_value[captured] * 10 - piece_value[attacker];
                int cap_hist = worker->capture_history[int(pos.piece_on(m.from()))][int(m.to())][int(captured)];
                if (pos.see_ge(m, VALUE_ZERO)) {
                    score = 1500000 + mvv_lva + cap_hist;
                } else {
                    // Bad capture: defer to Phase 4 (after quiets)
                    if (bad_cap_count < 64) {
                        bad_captures[bad_cap_count].move = m;
                        bad_captures[bad_cap_count].value = mvv_lva + cap_hist / 2;
                        bad_cap_count++;
                    }
                    score = -2;  // Skip in this phase
                }
                // Check bonus: captures that give check are forcing, prioritize them
                if (score != -2) {
                    bool gives_chk = false;
                    if (attacker == PAWN) {
                        gives_chk = (pawn_attacks_bb(pos.side_to_move(), m.to()) & square_bb(cap_opp_ksq)) != 0;
                    } else if (attacker == KNIGHT) {
                        gives_chk = (knight_attacks_bb(m.to()) & square_bb(cap_opp_ksq)) != 0;
                    }
                    if (gives_chk) score += 200000;
                }
            }
            it->value = score;
        }

        // Pick-best through good captures only
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            // Pick best remaining
            {
                ScoredMove* best = it;
                for (ScoredMove* jt = it + 1; jt != cap_end; ++jt) {
                    if (jt->value > best->value) best = jt;
                }
                if (best != it) {
                    ScoredMove tmp = *it;
                    *it = *best;
                    *best = tmp;
                }
            }

            // Skip TT move and deferred bad captures
            if (it->value == -1 || it->value == -2) continue;

            if (search_move(it->move, false)) {
                if (!stop.load(std::memory_order_relaxed)) {
                    g_stats.pmg_capture_cutoffs++;
                    return best_value;
                }
            }
        }
    }

    // PHASE 3: Quiet moves (only if no cutoff from good captures)
    // Key savings: we never generate quiet moves when a good capture
    // already caused beta cutoff.
    // ========================================
    {
        g_stats.pmg_quiet_generated++;
        MoveStorage<MAX_MOVES> quiet_storage;
        ScoredMove* const quiets = quiet_storage.data();
        ScoredMove* quiet_end = generate<MOVES_QUIETS>(pos, quiets);
        g_stats.quiets_generated += (quiet_end - quiets);

        // Score quiets: killers + counter-moves + history + escape-aware + danger-aware
        Bitboard enemy_pawn_attacks = pawn_attacks_bb(Color(pos.side_to_move() ^ 1), pos.pieces(Color(pos.side_to_move() ^ 1), PAWN));
        Square opp_ksq = pos.king_sq(Color(pos.side_to_move() ^ 1));
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched
            } else {
                Piece pc = pos.piece_on(m.from());
                if (pc != NO_PIECE) {
                    score = combined_history(worker, ss, pc, m.to());
                    // Low-ply history: extra history for plies 1-3 (better opening ordering)
                    if (ss->ply >= 1 && ss->ply <= 3) {
                        score += worker->low_ply_history[ss->ply][int(pc)][int(m.to())];
                    }
                }

                // Killer moves bonus ON TOP of history
                if (m == worker->killers[ss->ply][0]) score += 60000;
                else if (m == worker->killers[ss->ply][1]) score += 50000;
                else if (ss->ply >= 1 && (ss - 1)->current_move != MOVE_NONE && (ss - 1)->moved_piece != NO_PIECE) {
                    Move prev_move = (ss - 1)->current_move;
                    Piece prev_pc = (ss - 1)->moved_piece;
                    if (m == worker->counter_move_table[int(prev_pc)][int(prev_move.to())]) {
                        score += 40000;
                    }
                }

                // Escape-Aware + Centralization + Pawn Threat ordering
                Piece moved_piece = pos.piece_on(m.from());
                if (moved_piece != NO_PIECE) {
                    PieceType pt = piece_type_of(moved_piece);

                    if (pt != PAWN) {
                        // Escape-aware: pieces under pawn attack should move first
                        if (enemy_pawn_attacks & square_bb(m.from())) {
                            score += 15000;
                        }

                        // King-zone pressure ordering: pieces moving adjacent to
                        // the enemy king create threats (Lasker) — same principle
                        // as king-zone LMR, applied to move ordering
                        int kdist = std::max(abs(int(m.to() % 8) - int(enemy_ksq % 8)),
                                             abs(int(m.to() / 8) - int(enemy_ksq / 8)));
                        if (kdist <= 1) score += 3000;

                        // Centralization bonus: pieces moving to central squares searched earlier
                        // Principle: centralized pieces are disproportionately strong (Nimzowitsch)
                        // Piece-type dependent: knights benefit most, queens least
                        static constexpr int center_order[64] = {
                            0, 0, 0, 0, 0, 0, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0,
                            0, 0,200,300,300,200, 0, 0,
                            0,200,400,500,500,400,200, 0,
                            0,200,400,500,500,400,200, 0,
                            0, 0,200,300,300,200, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0
                        };
                        int cbo = center_order[m.to()];
                        // Knights: 2x bonus (most dependent on centralization)
                        // Bishops: 1.5x (benefit from central diagonals)
                        // Rooks: 1x (already strong on files)
                        // Queen: 0.5x (strong everywhere)
                        if (pt == KNIGHT) cbo = cbo * 2;
                        else if (pt == BISHOP) cbo = cbo * 3 / 2;
                        else if (pt == QUEEN) cbo = cbo / 2;
                        score += cbo;
                    } else {
                        // Pawn threat ordering: pawn advances that threaten enemy pieces
                        // are forcing and should be searched earlier (Philidor)
                        Bitboard enemy_pieces = pos.pieces(Color(pos.side_to_move() ^ 1));
                        Bitboard pawn_att = pawn_attacks_bb(pos.side_to_move(), square_bb(m.to()));
                        if (pawn_att & enemy_pieces) score += 8000;
                        // Check-giving pawn: reuse pawn_att, nearly free
                        if (pawn_att & square_bb(opp_ksq)) score += 5000;
                    }

                    // Check-giving knight: cheap lookup, forcing move
                    if (pt == KNIGHT && (knight_attacks_bb(m.to()) & square_bb(opp_ksq)))
                        score += 5000;
                }
            }
            it->value = score;
        }

        // Pick-best through quiets
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            // Once late move pruning applies, each quiet move left but the
            // killers would be picked, tested for legality and skipped, and
            // none of that changes the search. Only the killers left are
            // searched then, in the order the pick gives them: by score,
            // unless the two tie, when the order depends on the swaps before
            // and the pick runs on as it did.
            if (any_legal_move && lmp_applies()) {
                const Move k0 = worker->killers[ss->ply][0], k1 = worker->killers[ss->ply][1];
                ScoredMove* k[2] = {nullptr, nullptr};
                int nk = 0, skipped = 0;
                for (ScoredMove* jt = it; jt != quiet_end; ++jt) {
                    if (jt->move == tt_move) continue;
                    if ((jt->move == k0 || jt->move == k1) && nk < 2) k[nk++] = jt;
                    else ++skipped;
                }
                if (nk < 2 || k[0]->value != k[1]->value) {
                    g_stats.lmp_prunes += skipped;   // counted as late move pruning skips
                    if (nk == 2 && k[1]->value > k[0]->value) std::swap(k[0], k[1]);
                    for (int i = 0; i < nk; ++i) {
                        if (stop.load(std::memory_order_relaxed)) break;
                        if (search_move(k[i]->move, true) && !stop.load(std::memory_order_relaxed)) {
                            g_stats.pmg_quiet_cutoffs++;
                            return best_value;
                        }
                    }
                    break;
                }
            }

            // Pick best remaining
            {
                ScoredMove* best = it;
                for (ScoredMove* jt = it + 1; jt != quiet_end; ++jt) {
                    if (jt->value > best->value) best = jt;
                }
                if (best != it) {
                    ScoredMove tmp = *it;
                    *it = *best;
                    *best = tmp;
                }
            }

            // Skip TT move (already searched in Phase 1)
            if (it->move == tt_move) continue;   // not by its -1 mark: a quiet's history can be -1 too

            if (search_move(it->move, true)) {
                if (!stop.load(std::memory_order_relaxed)) {
                    g_stats.pmg_quiet_cutoffs++;
                    return best_value;
                }
            }
        }
    }

    // ========================================
    // PHASE 4: Bad captures (SEE < 0), deferred from Phase 2
    // Search after quiets: many will be pruned by cutoffs from earlier phases
    // ========================================
    for (int i = 0; i < bad_cap_count; ++i) {
        if (stop.load(std::memory_order_relaxed)) break;

        // Pick best remaining bad capture
        {
            int best_idx = i;
            for (int j = i + 1; j < bad_cap_count; ++j) {
                if (bad_captures[j].value > bad_captures[best_idx].value) best_idx = j;
            }
            if (best_idx != i) {
                ScoredMove tmp = bad_captures[i];
                bad_captures[i] = bad_captures[best_idx];
                bad_captures[best_idx] = tmp;
            }
        }

        if (search_move(bad_captures[i].move, false)) {
            if (!stop.load(std::memory_order_relaxed)) {
                return best_value;
            }
        }
    }

    // Checkmate/stalemate detection: only when NO legal moves exist
    // (not when all legal moves were pruned by SEE/futility/LMP)
    if (moves_played == 0 && !any_legal_move && !stop.load(std::memory_order_relaxed)) {
        // In a singular verification search the excluded TT move was the only
        // legal move: that move is singular, the position is no mate or stalemate.
        if (ss->excluded_move) return alpha;
        if (pos.is_check()) {
            return -VALUE_MATE + ss->ply;
        }
        return VALUE_DRAW - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
    }

    // All legal moves were pruned: return eval as best estimate
    // This prevents -INFINITE garbage from polluting TT
    if (moves_played == 0 && !stop.load(std::memory_order_relaxed)) {
        if (best_value > -VALUE_INFINITE) return best_value;   // a futility-pruned move's bound
        return eval;
    }

    // CRITICAL FIX: Only save to TT if search completed fully
    // If search was aborted (stop=true), don't save garbage/incomplete scores.
    // An excluded (singular verification) node's result omits the TT move, so
    // it neither writes the entry nor teaches the correction history.
    if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move) {
        Bound bound;
        if (best_value >= beta) bound = BOUND_LOWER;
        else if (best_value > original_alpha) bound = BOUND_EXACT;  // PV node improved alpha
        else bound = BOUND_UPPER;
        // A fail-low node has no best move: every move failed, and the one that
        // failed least is noise. It stores none, so the entry keeps the move an
        // earlier search found (TTEntry::save preserves it).
        if (TT.should_store(tte, found, depth + sp.tt_store_slack))
            tte->save(pos.key(), value_to_tt(best_value, ss->ply), pv_node, bound, depth,
                      bound == BOUND_UPPER ? MOVE_NONE : best_move_found, tt_store_eval, TT.generation());

        // Update multi-table correction history: learn from the difference between
        // search result and static eval, indexed by multiple position aspects.
        // Skip when in check. Every move failed low here, so best_value is only
        // an upper bound: it proves the eval too high when it lies below it, and
        // proves nothing when it lies above (the true score may be anywhere
        // beneath it). The "best" move is only the least-bad failing one, so
        // whether it is a capture says nothing about the node.
        if (!pv_node && !pos.is_check() && best_value < eval && !known_eg
            && abs(best_value) < VALUE_KNOWN_WIN && abs(eval) < VALUE_KNOWN_WIN
            && moves_played > 0 && depth >= 2) {
            update_all_corrections(pos, depth, best_value - eval);
        }
    }

    return best_value;
}

} // namespace

// A ponder or infinite search ends on the GUI's word only (UCI: "do not exit
// the search in ponder mode, even if it's mate"). A reply ready early (the
// depth limit, a forced mate, a book move) waits here for ponderhit or stop;
// after a ponderhit an infinite search still waits for stop.
void hold_reply(const SearchBudget& request) {
    for (;;) {
        if (g_stop_requested)
            return;
        if (ponder_mode.load(std::memory_order_acquire)) {
            if (take_ponderhit() && !request.infinite)
                return;
        } else if (!request.infinite) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// The reply after a ponderhit. A GUI files the lines printed while pondering
// under the ponder search (python-chess, and so lichess-bot, drops them), so a
// reply with no line since the hit (the search stopped at the hit, or had
// ended and waited for it) would show none: it repeats the line of the last
// finished iteration, whose move it plays, with the nodes and time of now.
// Without a ponderhit nothing is printed.
void report_after_hit(const Position& root) {
    if (!hit_taken || line_since_hit || last_line.move == MOVE_NONE)
        return;
    uci_info(root, last_line.depth, last_line.value, nodes.load(std::memory_order_relaxed),
             ms_since(search_start), 1, last_line.move, last_line.lower);
}

// After the reply is released: a played move's clock becomes the record the
// next own move samples its lag from. A search not on the clock records
// untimed, so the next one takes no sample.
void finish_clock(const SearchBudget& request) {
    if (!pending_clock.valid)
        return;
    if (!request.ponder || hit_taken) {
        const int own = ms_since(clock_start);
        prev_clock = {pending_clock.time_left, pending_clock.inc, pending_clock.ply, own, pending_clock.timed};
    }
    pending_clock.valid = false;
    pending_clock.has_sample = false;
}

// Root move order for one iteration: the previous iteration's best move first,
// then captures by MVV-LVA, promotions, and quiet moves by history with the
// root killers on top. The main thread and every helper order their roots this
// way.
static void order_root_moves(const Position& pos, ScoredMove* moves, ScoredMove* end, int depth,
                             Move pv_move, const SearchWorker* w) {
    for (ScoredMove* it = moves; it != end; ++it) {
        Move m = it->move;
        int score = 0;

        // CRITICAL: Prioritize previous iteration's best move (PV move)
        if (depth > 1 && m == pv_move) {
            score = 2000000;  // Highest priority - previous PV move
        }
        // Prioritize winning captures (MVV-LVA)
        else if (m.is_capture()) {
            PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
            PieceType attacker = pos.piece_type_on(m.from());
            static constexpr int piece_value[] = {100, 320, 330, 500, 900, 20000, 0};
            score = 1000000 + piece_value[captured] * 10 - piece_value[attacker];
        }
        // Promotions
        else if (m.is_promotion()) {
            score = 900000 + m.promotion_type() * 10000;
        }
        // Quiet moves: use history + killer ordering
        else {
            Piece pc = pos.piece_on(m.from());
            if (pc != NO_PIECE) {
                score = w->history[int(pc)][int(m.to())];
                if (m == w->killers[0][0]) score += 500000;
                else if (m == w->killers[0][1]) score += 400000;
            }
        }

        it->value = score;
    }

    // Sort moves by score (only need to sort once per depth). Stable: equal
    // scores (most quiet moves at a fresh history) keep the generation order,
    // where std::sort left their order to the standard library, so libc++ and
    // libstdc++ builds searched different trees from the same position
    std::stable_sort(moves, end, [](const ScoredMove& a, const ScoredMove& b) {
        return a.value > b.value;
    });
}

// The result of one root iteration (root_iteration below).
struct RootIteration {
    Value best_value = -VALUE_INFINITE;   // the last aspiration attempt's best
    Move best_move = MOVE_NONE;
    // A move this iteration has proven better than what it replaces: one that
    // failed high in an earlier aspiration attempt, or one that beat the current
    // attempt's alpha. A stop mid-iteration plays it rather than the previous
    // iteration's move.
    Move proven_move = MOVE_NONE;
    Value proven_value = -VALUE_INFINITE;
    int aspiration_attempts = 0;
    uint64_t nodes_on_best = 0;           // node effort of the best move's subtree
};

// One root iteration at `depth` over the ordered moves: the aspiration loop
// around a root PVS (the first move with the window, the rest with a null-window
// scout and a re-search when the scout beats alpha), widening the window after a
// fail low or high. The main thread and every helper run it, so a helper builds
// the same tree the main thread builds and its hash entries are the ones the
// main thread probes for.
static RootIteration root_iteration(Position& pos, ScoredMove* moves, ScoredMove* end, int depth,
                                    Value alpha, Value beta, int aspiration_delta) {
    RootIteration r;
    int fail_high_streak = 0;
    iter_depth = depth;
    while (true) {
        r.aspiration_attempts++;
        // Reset on each aspiration iteration to avoid stale values
        r.best_value = -VALUE_INFINITE;
        r.best_move = MOVE_NONE;
        if (r.aspiration_attempts > 5) {
            alpha = -VALUE_INFINITE;
            beta = VALUE_INFINITE;
        }
        // Repeated fail-highs re-search one ply shallower per streak:
        // the position is clearly winning, only the exact height of the
        // bound is in question, and proving it at full depth is waste.
        int asp_depth = depth - 1
                      - (fail_high_streak >= 2 ? std::min(fail_high_streak - 1, 3) : 0);
        // A run of fail highs never takes the re-search below depth 1 (at a
        // shallow iteration it sent the root's children to qsearch); the
        // depth-1 iteration itself searches them at depth 0
        asp_depth = std::max(asp_depth, std::min(depth - 1, 1));

        // Search all root moves with current bounds
        int root_moves_searched = 0;
        Value running_alpha = alpha;  // PVS window only, NOT the aspiration bound

        for (ScoredMove* it = moves; it != end; ++it) {
            if (g_stop_requested || stop.load(std::memory_order_relaxed)) break;
            if (check_time()) break;

            if (!pos.do_move(it->move)) continue;
            uint64_t nodes_before_move = nodes.load(std::memory_order_relaxed);

            // Check stop immediately after do_move
            if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
                pos.undo_move(it->move);
                break;
            }

            Value value;
            // PVS: first move gets full window, rest get zero-window scout
            if (root_moves_searched == 0) {
                value = -search_worker(pos, worker->stack + 1, -beta, -running_alpha,
                                       asp_depth, false);
            } else {
                // Zero-window scout search
                value = -search_worker(pos, worker->stack + 1, -running_alpha - 1, -running_alpha,
                                       asp_depth, true);
                // CRITICAL: Check stop immediately after recursive call
                if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
                    pos.undo_move(it->move);
                    break;
                }
                // Re-search with full window only if scout found something better
                if (value > running_alpha && value < beta) {
                    value = -search_worker(pos, worker->stack + 1, -beta, -running_alpha,
                                           asp_depth, false);
                }
            }

            // CRITICAL: Check stop after recursive search
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(it->move);
                break;
            }

            pos.undo_move(it->move);
            root_moves_searched++;

            // No clock check here: it threw away the move just finished. The
            // check at the top of the loop stops before the next one.

            // Track node effort per root move
            uint64_t nodes_spent_on_move = nodes.load(std::memory_order_relaxed) - nodes_before_move;

            if (value > r.best_value) {
                r.best_value = value;
                r.best_move = it->move;
                r.nodes_on_best = nodes_spent_on_move;
            }
            if (value > running_alpha) {
                running_alpha = value;
            }
            if (value >= beta) break;  // Beta cutoff
        }

        // Check if time ran out during search: a move that beat this attempt's
        // alpha in a finished search is proven better than the previous best
        if (stop.load(std::memory_order_relaxed)) {
            if (r.best_move != MOVE_NONE && r.best_value > alpha) {
                r.proven_move = r.best_move;
                r.proven_value = r.best_value;
            }
            break;
        }

        // Aspiration window check uses ORIGINAL alpha (not running_alpha).
        // A score equal to alpha is an upper bound (fail-hard returns land
        // exactly on the bound), so it fails low as well.
        if (r.best_value <= alpha && alpha > -VALUE_INFINITE) {
            // Fail low - widen downward, and halve the top of the window:
            // the old beta overshot and re-searching against it is waste
            fail_high_streak = 0;
            alpha = std::max(Value(-VALUE_INFINITE),
                             Value(r.best_value - aspiration_delta));
            beta = Value((int(alpha) + int(beta)) / 2);
            aspiration_delta += aspiration_delta / 2;
        } else if (r.best_value >= beta) {
            // Fail high - widen upward (raise beta only, keep alpha)
            r.proven_move = r.best_move;
            r.proven_value = r.best_value;
            fail_high_streak++;
            // The move that failed high leads the re-search (the old first
            // move went first again and took the full window)
            for (ScoredMove* it = moves + 1; it != end; ++it)
                if (it->move == r.best_move) { std::rotate(moves, it, it + 1); break; }
            beta = std::min(Value(VALUE_INFINITE),
                            Value(r.best_value + aspiration_delta));
            aspiration_delta += aspiration_delta / 2;
        } else {
            // Score inside window - accept result
            break;
        }

        // Safety: if delta is huge, use full window
        if (aspiration_delta > 1200) {
            alpha = -VALUE_INFINITE;
            beta = VALUE_INFINITE;
        }
    }
    return r;
}

// Clear the per-search state of a worker that persists across searches: the
// killers, and half of the history and capture history (the gravity formula
// decays them within a search; across searches they only age gently).
static void begin_worker_search(SearchWorker* w) {
    for (int i = 0; i < MAX_PLY; ++i) {
        w->killers[i][0] = MOVE_NONE;
        w->killers[i][1] = MOVE_NONE;
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 64; ++j)
            w->history[i][j] /= 2;
    for (int p = 0; p < 12; ++p)
        for (int s = 0; s < 64; ++s)
            for (int c = 0; c < 7; ++c)
                w->capture_history[p][s][c] /= 2;
}

// Helper thread for lazy SMP: the main thread's iterative deepening without its
// clock decisions or output. Each iteration is root_iteration with the main
// thread's window and move order, so the helper's hash entries are entries the
// main thread's tree probes for, at the depths it searches. A helper never
// starts an iteration below the depth the main thread is searching (that tree
// is in the hash table already); the odd-numbered helpers run one ply ahead of
// it, the even ones at its depth.
static void helper_thread_func(Position pos_copy, int thread_id) {
    // Seed this thread's NNUE accumulator (each thread has its own, empty at start).
    if (nnue::loaded()) nnue::refresh(pos_copy);
    SearchWorker* w = helper_workers[thread_id];   // persistent; search() made it
    worker = w;
    local_nodes = 0;
    last_reported_nodes = 0;
    begin_worker_search(w);

    // Initialize stack
    for (int i = 0; i < MAX_PLY_PLUS_6; ++i) {
        w->stack[i].ply = i - 1;
        w->stack[i].current_move = MOVE_NONE;
        w->stack[i].moved_piece = NO_PIECE;
        w->stack[i].previous = i > 0 ? &w->stack[i - 1] : nullptr;
        w->stack[i].pv[0] = MOVE_NONE;
    }

    Move prev_best = MOVE_NONE;
    Value prev_value = -VALUE_INFINITE;
    const int effective_depth = budget.max_depth == 0 ? MAX_PLY : budget.max_depth;

    for (int d = 1; d <= effective_depth; ) {
        if (stop.load(std::memory_order_relaxed) || g_stop_requested) break;

        // The main thread's aspiration window around this helper's last score
        Value alpha = -VALUE_INFINITE;
        Value beta = VALUE_INFINITE;
        const int aspiration_delta = SPSAParams::get().aspiration_delta;
        if (d >= 4 && prev_value > -VALUE_KNOWN_WIN && prev_value < VALUE_KNOWN_WIN) {
            alpha = std::max(Value(-VALUE_INFINITE), Value(prev_value - aspiration_delta));
            beta = std::min(Value(VALUE_INFINITE), Value(prev_value + aspiration_delta));
        }

        ScoredMove moves[MAX_MOVES];
        ScoredMove* end = tb_filter(moves, generate<MOVES_LEGAL>(pos_copy, moves));
        order_root_moves(pos_copy, moves, end, d, prev_best, w);
        const RootIteration r = root_iteration(pos_copy, moves, end, d, alpha, beta, aspiration_delta);
        if (stop.load(std::memory_order_relaxed)) break;

        // No root hash entry: the root is never searched, so only the main
        // thread's PV print reads that entry, and a helper's deeper one would
        // start the printed PV with a move the main thread does not play.
        if (r.best_move != MOVE_NONE) {
            prev_best = r.best_move;
            prev_value = r.best_value;
        }

        d = std::max(d + 1, main_depth.load(std::memory_order_relaxed) + (thread_id & 1));
    }

    // Flush final node count
    nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
    last_reported_nodes = local_nodes;
    worker = nullptr;
}

// Root search with iterative deepening
Move search(Position& pos, const SearchBudget& request) {
    budget = request;
    pos.mark_root();
    root_side.store(int(pos.side_to_move()), std::memory_order_relaxed);
    // The stop flags are the caller's to clear (handle_go, bench) before the
    // search starts: clearing them here lost a "stop" sent right after "go".
    depth1_done.store(false, std::memory_order_relaxed);
    nodes = 0;
    tb_hits = 0;
    local_nodes = 0;
    last_reported_nodes = 0;
    g_stats = SearchStats{};  // Reset stats for each search

    // Track search start time for time management. While pondering the own
    // clock has not started; take_ponderhit() starts it.
    search_start = std::chrono::steady_clock::now();
    clock_start = search_start;
    hit_taken = false;
    last_line = {};

    Move best_move = MOVE_NONE;
    Value best_value = -VALUE_INFINITE;
    root_score = best_value;
    int best_move_stability = 0;  // How many consecutive iterations best move stayed the same
    bool score_dropped_sharply = false;  // Score drop extension flag

    // Check if we have any legal moves at all
    ScoredMove initial_moves[MAX_MOVES];
    ScoredMove* initial_end = generate<MOVES_LEGAL>(pos, initial_moves);

    if (initial_moves == initial_end) {
        // No legal moves for us - we are checkmated or stalemated
        bool is_checkmate = pos.is_check();
        if (is_checkmate) {
            // We are checkmated
            uci_safe_output("info depth 1 score mate 0 nodes 0 nps 0\n");
        } else {
            // We are stalemated
            uci_safe_output("info depth 1 score cp 0 nodes 0 nps 0\n");
        }

        return MOVE_NONE;  // No move to make
    }
    // The endgame tables: nodes probe them, and a root in them ranks its moves
    // (tb_rank_root). Ranked by DTZ, the search needs no probes; ranked by WDL,
    // it probes only for a win.
    tb_root_count = -1;
    tb_root_shown = false;
    tb_cardinality = std::min(params.tb_probe_limit, tb::max_men());
    if (tb_cardinality > 0 && popcount(pos.pieces()) <= tb_cardinality && !pos.castling_rights()) {
        int best_rank = 0;
        const int how = tb_rank_root(pos, best_rank);
        if (how == 2 || (how == 1 && best_rank <= 0)) tb_cardinality = 0;
        // Shown: a sure win or loss as the tables score it, one the 50-move
        // rule may yet turn as half a pawn
        tb_root_shown = how == 2;
        tb_root_value = best_rank >= TB_SURE ? Value(VALUE_TB - 1) : best_rank > 0 ? Value(PAWN_VALUE / 2)
                      : best_rank <= -TB_SURE ? Value(-VALUE_TB + 1) : best_rank < 0 ? Value(-PAWN_VALUE / 2)
                      : VALUE_DRAW;
    }
    // A forced reply gains nothing from thought (1.3-1.4% of SPRT decisions)
    const bool single_reply = (tb_root_count >= 0 ? tb_root_count : int(initial_end - initial_moves)) == 1;
    past_soft_limit = false;

    // Initialize LMR reduction table (once)
    if (!reductions_initialized) init_reductions();
    // Age TT authority: each new "go" discounts entries from earlier searches
    TT.ensure_allocated();
    TT.begin_search();

    // Reuse or create persistent main worker (history persists across searches)
    if (!main_search_worker) {
        main_search_worker = new SearchWorker();
    }
    worker = main_search_worker;

    // Initialize search stack
    // CRITICAL: stack[0] is unused (ply -1), stack[1] is ply 0 for root search
    for (int i = 0; i < MAX_PLY_PLUS_6; ++i) {
        worker->stack[i].ply = i - 1;  // stack[0].ply = -1, stack[1].ply = 0, etc.
        worker->stack[i].current_move = MOVE_NONE;
        worker->stack[i].moved_piece = NO_PIECE;
        worker->stack[i].previous = i > 0 ? &worker->stack[i - 1] : nullptr;
        worker->stack[i].pv[0] = MOVE_NONE;
    }

    // Time management — computed BEFORE the helpers are spawned so every worker
    // reads THIS search's budget. check_time() polls max_time on every node, and
    // spawning first left the helpers reading the previous search's values for
    // the first instant of each search (same shape as the correction-history
    // bug: shared state written after the readers have already started).
    note_clock(pos, budget);
    if (budget.on_clock()) {
        int time_left = budget.clock_ms;
        int time_inc = budget.increment_ms;

        if (time_left < 0) time_left = 0;
        if (time_inc < 0) time_inc = 0;

        int overhead = std::max(0, params.move_overhead_ms);
        int move_no  = pos.game_ply() / 2 + 1;

        if (budget.moves_to_go > 0 && params.time_moves_to_go > 0) {
            // Moves to go: the clock above a small reserve (it refills after
            // this block; 0.1 s at the default overhead) spread over the
            // value-weighted horizon to the block's last move, plus 90% of
            // any increment. Before the last move of the block, one move takes
            // at most 2/3 of the excess.
            int mtg     = std::max(1, budget.moves_to_go);
            int excess  = std::max(0, time_left - overhead - std::max(100, 3 * overhead));
            int target  = int(excess / value_horizon(move_no, move_no + mtg - 1)) + time_inc * 9 / 10;
            int hard    = (mtg > 1 ? excess * 2 / 3 : excess) + time_inc * 9 / 10;
            ideal_time  = std::min(target * 116 / 100, hard);
            max_time    = std::min(hard, std::max(ideal_time * 2, time_inc + 50));
        } else if (budget.moves_to_go > 0) {
            int mtg = std::max(1, budget.moves_to_go);
            ideal_time = time_left / mtg + time_inc - overhead;
            max_time = time_left / std::max(1, mtg / 2) + time_inc - overhead;
        } else if (time_inc == 0 && params.time_zero_inc > 0) {
            // No increment: the clock above a reserve spread over the
            // value-weighted horizon to the end of the game. The reserve pays
            // for a long game's tail at minimum time (~12 ms a move): 1 s, or
            // 30 move overheads if more, kept 0.5 s at move 150 on the model
            // (a 169-move game flagged with 0.6 s).
            // With lag (lag_estimate(), TimeLag) every move costs the clock
            // its lag on top of the thinking: the moves still expected pay it
            // first (lag x moves_horizon()), and a move of the tail costs
            // 12 ms + lag, so the 1 s that kept the tail at 12 ms a move becomes
            // 1 s x (12 + lag) / 12 for the same number of moves. At no lag
            // both terms are the reserve above exactly.
            int lag     = params.time_lag > 0 ? lag_estimate() : 0;
            int tail    = std::max({1000, 30 * overhead, 1000 * (12 + lag) / 12});
            int excess  = std::max(0, time_left - overhead - tail - int(lag * moves_horizon(move_no)));
            int target  = int(excess / value_horizon(move_no, 0));
            int hard    = excess / 2;
            ideal_time  = std::min(target * 116 / 100, hard);
            max_time    = std::min(hard, std::max(ideal_time * 2, 50));
        } else if (time_inc > 0 && params.time_schedule > 0) {
            // Solved schedule: dynamic programming over own move number x
            // clock, with the lengths of 16,732 SPRT games and a safety floor
            // of ten increments, read back as a formula. The clock above the
            // floor is spread over a horizon (in moves, x100 here) that
            // shrinks with the move number, plus 90% of the increment; at the
            // floor the engine moves at the increment's pace and the clock
            // holds. The stop rule below spends about 0.86 of ideal_time on
            // average, hence ideal_time = target / 0.86.
            int excess  = std::max(0, time_left - overhead - 10 * time_inc);
            int horizon = params.time_schedule == 1 ? std::max(800, 5200 - 72 * move_no)
                                                    : std::max(1000, 4200 - 120 * move_no);
            int target  = int(int64_t(excess) * 100 / horizon) + time_inc * 9 / 10;
            int hard    = excess / 2 + time_inc * 9 / 10;
            ideal_time  = std::min(target * 116 / 100, hard);
            max_time    = std::min(hard, std::max(ideal_time * 2, time_inc + 50));
        } else {
            // Sudden death with increment-scaled reserve (the neryba flag:
            // +19.29 and mate-in-14 lost at 0:07). The reserve scales with
            // the increment, with a floor at time_left/6 so zero-increment
            // formats also hold back ~17% of the clock. max_time is
            // independently capped at usable/2.
            int mtg     = 30;
            int reserve = std::max(std::min(time_left / 3, 20 * time_inc + 300), time_left / 6);
            int usable  = std::max(1, time_left - overhead - reserve);

            int opt_time = (usable + time_inc * mtg * 3 / 4) / mtg;
            ideal_time   = std::min(opt_time, usable / 3);
            max_time     = std::min(usable / 2, std::max(ideal_time * 2, time_inc + 50));
        }

        ideal_time = std::max(10, ideal_time);
        max_time = std::max(ideal_time, max_time);
        int cap = std::max(1, time_left - overhead);
        ideal_time = std::min(ideal_time, cap);
        max_time   = std::min(max_time, cap);
    } else {
        ideal_time = 0;
        max_time = 0;
    }

    // Launch helper threads for lazy SMP (after the time budget is published).
    // Their workers persist across searches like the main worker (each helper
    // clears its own per-search state as it starts); main_depth starts at 0 so
    // no helper jumps to the previous search's depth.
    main_depth.store(0, std::memory_order_relaxed);
    if (int(helper_workers.size()) < num_threads) helper_workers.resize(num_threads, nullptr);
    for (int i = 1; i < num_threads; ++i)
        if (!helper_workers[i]) helper_workers[i] = new SearchWorker();
    helpers_running = true;
    for (int i = 1; i < num_threads; ++i) {
        helper_threads.emplace_back([pos, i] { helper_thread_func(pos, i); });
    }

    // Initialize killers (clear for new search) and age the history and
    // capture history (gravity formula handles intra-search decay, so we only
    // need gentle inter-search aging)
    begin_worker_search(worker);

    // Counter-move and continuation history: don't age at all.
    // The gravity formula (bonus - h * abs(bonus) / 16384) already handles
    // natural decay within each search. Aging 1M+ entries is too expensive
    // and provides marginal benefit over gravity-based decay.

    // Iterative deepening
    // When depth=0, search until time runs out (tournament time control)
    // When depth>0, search to that specific depth
    // Always start from depth 1 for proper iterative deepening
    int effective_depth = budget.max_depth == 0 ? MAX_PLY : budget.max_depth;
    int start_depth = 1;
    int last_aspiration_attempts = 1;  // root sharpness signal for time mgmt
    // Node-effort signals from the PREVIOUS depth iteration: the values are
    // only meaningful once that iteration completed, so they are carried
    // across the loop boundary instead of being reset and read in the same
    // iteration (which always read zero).
    uint64_t prev_depth_nodes = 0;
    uint64_t prev_best_nodes = 0;
    int last_iteration_ms = 0;  // wall time of the last completed iteration

    for (root_depth = start_depth; root_depth <= effective_depth; ++root_depth) {
        // Check stop at the very start of each depth iteration
        if (g_stop_requested || stop.load(std::memory_order_relaxed)) {
            break;
        }

        // Node-effort tracking for time management (published to the
        // prev_* pair at the end of the iteration)
        uint64_t nodes_at_depth_start = nodes.load(std::memory_order_relaxed);
        uint64_t nodes_spent_on_best = 0;

        // Time management: stop before starting a new depth if we've used too much time
        // Always complete depth 1, then be aggressive about stopping
        // Best-move stability: if best move is stable, we can stop earlier
        // While pondering the rule's limit is computed (a ponderhit applies it,
        // check_time() below) but nothing stops the search. The limit is on
        // thinking time (elapsed, pondering included); the hard limit is on the
        // own clock (own, from the ponderhit). Without pondering both are the
        // same time.
        if (budget.on_clock() && root_depth > 1) {
            const auto now = std::chrono::steady_clock::now();
            const int elapsed = ms_between(search_start, now);
            const int own = ms_between(clock_start, now);
            const bool pondering = ponder_mode.load(std::memory_order_relaxed);
            // Solved schedules: a forced reply moves at once, and an iteration
            // that would end past the hard limit even if it took no longer
            // than the last one is not started (it would be cut off there and
            // its result thrown away)
            if (!pondering && params.time_schedule > 0 && (single_reply || own + last_iteration_ms > max_time)) {
                break;
            }
            // Reduce ideal time when best move is very stable
            int stability_reduction = (best_move_stability >= 4) ? ideal_time * 3 / 5
                                    : (best_move_stability >= 3) ? ideal_time * 3 / 4
                                    : ideal_time;
            if (params.time_stability > 0) {
                // Measured stop rule: on 6,000 positions from SPRT games, each
                // searched to 2M nodes with every iteration's move scored by
                // Stockfish 19, the gain of doubling the time fell from 3.6x
                // the average right after the best move changed to 0.15x once
                // it had held for six iterations, and was exactly 0 beyond
                // +-400 cp. The soft limit follows the square root of those
                // ratios, scaled x1.25 so the average spend matches the old
                // rule on the recorded searches (200-400K-node budgets).
                static constexpr int STAB_PCT[] = {240, 170, 140, 105, 90, 90, 50};
                stability_reduction = int(int64_t(ideal_time) * STAB_PCT[std::min(best_move_stability, 6)] / 100);
                if (std::abs(int(best_value)) > 4 * PAWN_VALUE)
                    stability_reduction /= 2;   // decided: more time changes nothing
            }
            // Node-effort: if the best move dominated the PREVIOUS
            // iteration's effort (>80%), this position is easy — save time
            if (prev_depth_nodes > 0 && prev_best_nodes * 100 / prev_depth_nodes > 80) {
                stability_reduction = stability_reduction * 3 / 4;
            }
            // Score-drop extension: when eval drops sharply, spend more time investigating
            if (score_dropped_sharply) {
                stability_reduction = std::min(stability_reduction * 3 / 2, max_time);
            }
            // Sharp-root extension: repeated aspiration widening at the last depth
            // means the top moves are razor-close (the measured punch-loss regime)
            if (last_aspiration_attempts >= 3) {
                stability_reduction = std::min(stability_reduction * 3 / 2, max_time);
            }
            past_soft_limit = (params.time_schedule > 0 && single_reply) || elapsed > stability_reduction;
            if (!pondering && elapsed > stability_reduction) {
                break;
            }
        }
        if (budget.move_time_ms && !ponder_mode.load(std::memory_order_relaxed)) {
            if (ms_since(clock_start) >= (budget.move_time_ms * 7) / 10) {
                break;
            }
        }

        // Check time before starting a new depth
        check_time();
        if (stop.load(std::memory_order_relaxed)) break;
        const int iteration_start_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - search_start).count());

        // Aspiration window - use previous depth's score
        // Start with very wide window for stability
        Value alpha = -VALUE_INFINITE;
        Value beta = VALUE_INFINITE;
        int aspiration_delta = SPSAParams::get().aspiration_delta;

        if (root_depth >= 4 && best_value > -VALUE_KNOWN_WIN && best_value < VALUE_KNOWN_WIN) {
            alpha = std::max(Value(-VALUE_INFINITE), Value(best_value - aspiration_delta));
            beta = std::min(Value(VALUE_INFINITE), Value(best_value + aspiration_delta));
        }

        // The depth the helpers keep up with (helper_thread_func)
        main_depth.store(root_depth, std::memory_order_relaxed);

        // Generate moves and order them for the root
        ScoredMove moves[MAX_MOVES];
        ScoredMove* end = tb_filter(moves, generate<MOVES_LEGAL>(pos, moves));
        order_root_moves(pos, moves, end, root_depth, best_move, worker);

        // MultiPV mode: every root move gets a full-window search and the
        // top-N results are reported per iteration. This bypasses the
        // aspiration/PVS fast path entirely (analysis use — cost is fine)
        // and keeps best_move = the top line.
        if (params.multi_pv > 1) {
            int n_moves = int(end - moves);
            Value mv_scores[MAX_MOVES];
            // The extension cap's iteration depth (root_iteration sets it on
            // the other path)
            iter_depth = root_depth;

            for (ScoredMove* it = moves; it != end; ++it) {
                if (g_stop_requested || stop.load(std::memory_order_relaxed)) break;
                if (check_time()) break;
                if (!pos.do_move(it->move)) { mv_scores[it - moves] = -VALUE_INFINITE; continue; }
                Value v = -search_worker(pos, worker->stack + 1,
                                         -VALUE_INFINITE + 1, VALUE_INFINITE - 1,
                                         root_depth - 1, false);
                pos.undo_move(it->move);
                if (stop.load(std::memory_order_relaxed)) break;
                mv_scores[it - moves] = v;
            }

            if (!stop.load(std::memory_order_relaxed)) {
                // Stable rank: sort indices by score descending, keeping the
                // previous iteration's order among equals
                int idx[MAX_MOVES];
                for (int i = 0; i < n_moves; ++i) idx[i] = i;
                std::stable_sort(idx, idx + n_moves, [&](int a, int b) {
                    return mv_scores[a] > mv_scores[b];
                });

                // Rewrite the move list in ranked order so the next (and
                // final) iteration orders by strength
                ScoredMove ranked[MAX_MOVES];
                for (int i = 0; i < n_moves; ++i) {
                    ranked[i] = moves[idx[i]];
                    ranked[i].value = 2000000 - i;  // carry rank into next sort
                }
                std::copy(ranked, ranked + n_moves, moves);

                best_move = moves[0].move;
                best_value = mv_scores[idx[0]];
                root_score = best_value;
                // A finished iteration: the clock may now stop the search inside
                // the next one (check_time reads depth1_done), and the next one
                // is not started when it could not finish
                depth1_done.store(true, std::memory_order_relaxed);

                auto search_end = std::chrono::steady_clock::now();
                int t_ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(
                    search_end - search_start).count());
                last_iteration_ms = t_ms - iteration_start_ms;
                uint64_t total_nodes = nodes.load(std::memory_order_relaxed);
                int report = std::min(params.multi_pv, n_moves);
                for (int k = 0; k < report; ++k) {
                    uci_info(pos, root_depth, mv_scores[idx[k]], total_nodes, t_ms,
                             k + 1, moves[k].move);
                }
                last_line = {root_depth, mv_scores[idx[0]], moves[0].move, false};
            }
            continue;  // next depth iteration
        }

        // Clean aspiration loop with root PVS (root_iteration, which the
        // helpers run too)
        const RootIteration iter = root_iteration(pos, moves, end, root_depth, alpha, beta, aspiration_delta);
        Value depth_best_value = iter.best_value;
        Move depth_best_move = iter.best_move;
        const Move proven_move = iter.proven_move;
        const Value proven_value = iter.proven_value;
        const int aspiration_attempts = iter.aspiration_attempts;
        nodes_spent_on_best = iter.nodes_on_best;

        // Check time after all moves searched. An iteration that finished
        // before the clock tripped keeps its result: only a stop inside it
        // leaves it unfinished
        const bool stopped_inside = stop.load(std::memory_order_relaxed);
        check_time();
        if (stopped_inside) {
            if (proven_move != MOVE_NONE) {
                // This move is played. The last PV printed is the previous
                // iteration's; when it starts with another move, print the
                // move played, its score a lower bound of the unfinished
                // iteration's.
                if (proven_move != best_move) {
                    nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
                    last_reported_nodes = local_nodes;
                    const int t_ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - search_start).count());
                    uci_info(pos, root_depth, proven_value, nodes.load(std::memory_order_relaxed), t_ms,
                             1, proven_move, true);
                    last_line = {root_depth, proven_value, proven_move, true};
                }
                best_move = proven_move;
                best_value = proven_value;
            }
            break;
        }

        // Update overall best with this depth's result
        if (depth_best_move != MOVE_NONE) {
            // Track best-move stability for time management
            if (depth_best_move == best_move) {
                best_move_stability++;
            } else {
                best_move_stability = 0;
            }
            // Score-drop extension: detect sharp eval drops between iterations
            score_dropped_sharply = (root_depth > 2 && depth_best_value < best_value - 30);
            // Root sharpness: repeated aspiration widening = razor position
            last_aspiration_attempts = aspiration_attempts;
            best_value = depth_best_value;
            best_move = depth_best_move;
            depth1_done.store(true, std::memory_order_relaxed);
        }

        // Save root position to TT for PV extraction
        if (depth_best_move != MOVE_NONE && !stop.load(std::memory_order_relaxed)) {
            bool root_found;
            TTEntry* root_tte = TT.probe(pos.key(), root_found);
            if (TT.should_store(root_tte, root_found, root_depth))
                root_tte->save(pos.key(), depth_best_value, true, BOUND_EXACT,
                               root_depth, depth_best_move, VALUE_INFINITE, TT.generation());
        }

        root_score = depth_best_value;

        // Publish this iteration's node-effort numbers for the next
        // iteration's time-management check
        prev_depth_nodes = nodes.load(std::memory_order_relaxed) - nodes_at_depth_start;
        prev_best_nodes = nodes_spent_on_best;

        // Flush local node count to atomic for accurate reporting
        nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
        last_reported_nodes = local_nodes;

        // Calculate elapsed time for NPS
        auto search_end = std::chrono::steady_clock::now();
        int time_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count());
        last_iteration_ms = time_ms - iteration_start_ms;

        // Send UCI info (global counter — helpers' nodes must be included).
        // The PV starts with this iteration's move rather than the root's
        // hash entry, which may hold an older search's deeper result.
        uci_info(pos, root_depth, depth_best_value, nodes.load(std::memory_order_relaxed), time_ms,
                 1, depth_best_move);
        last_line = {root_depth, depth_best_value, depth_best_move, false};
    }

    // Fallback: if best_move is still MOVE_NONE, use the first legal move we found
    if (best_move == MOVE_NONE) {
        if (initial_end > initial_moves) {
            best_move = tb_root_count > 0 ? tb_root_moves[0] : initial_moves[0].move;
        } else {
            return MOVE_NONE;  // No legal moves
        }
    }

    // SAFETY: Verify the piece on the from-square belongs to side to move
    if (best_move != MOVE_NONE) {
        Piece pc = pos.piece_on(best_move.from());
        if (pc == NO_PIECE || color_of_piece(pc) != pos.side_to_move()) {
            // Move references wrong-color piece - fall back
            ScoredMove fallback_moves[MAX_MOVES];
            ScoredMove* fallback_end = generate<MOVES_LEGAL>(pos, fallback_moves);
            best_move = (fallback_end > fallback_moves) ? fallback_moves[0].move : MOVE_NONE;
        }
    }

    // Final safety: verify best_move is actually in the legal move list
    if (best_move != MOVE_NONE) {
        ScoredMove verify_moves[MAX_MOVES];
        ScoredMove* verify_end = generate<MOVES_LEGAL>(pos, verify_moves);
        bool found_in_legal = false;
        for (ScoredMove* vit = verify_moves; vit != verify_end; ++vit) {
            if (vit->move.raw() == best_move.raw()) {
                found_in_legal = true;
                break;
            }
        }
        if (!found_in_legal) {
            // Fallback to first legal move
            if (verify_end > verify_moves) {
                best_move = verify_moves[0].move;
            } else {
                best_move = MOVE_NONE;
            }
        }
    }

    // Signal and stop helper threads
    stop.store(true, std::memory_order_relaxed);
    for (auto& t : helper_threads) {
        if (t.joinable()) t.join();
    }
    helper_threads.clear();
    helpers_running = false;

    // This search's own time (for the next own move's lag sample) is taken
    // when its reply is released: finish_clock(), after hold_reply()

    // Keep main worker alive — history persists for next search in same game
    worker = nullptr;

    // Search statistics are opt-in (LUMINEX_SEARCH_STATS=1): STATS info strings
    // plus one line per search appended to /tmp/luminex_game_stats.txt.
    static const bool search_stats = std::getenv("LUMINEX_SEARCH_STATS") != nullptr;
    {
        // Node distribution
        int64_t total_nodes = g_stats.main_nodes + g_stats.qs_nodes;

        // Compute key ratios for file dump
        int64_t main_search_nodes = g_stats.main_nodes;
        // First-move cutoff rate (best predictor of search efficiency)
        int64_t total_search_nodes_with_moves = g_stats.first_move_cutoffs
            + (main_search_nodes > g_stats.first_move_cutoffs ? main_search_nodes - g_stats.first_move_cutoffs : 0);
        int first_move_pct = total_search_nodes_with_moves > 0
            ? g_stats.first_move_cutoffs * 1000 / total_search_nodes_with_moves : 0;

        // Quiet pruning efficiency: what fraction of generated quiets are actually searched?
        int quiet_search_pct = g_stats.quiets_generated > 0
            ? g_stats.quiets_searched * 1000 / g_stats.quiets_generated : 0;

        // Write compact single-line stats to file for aggregation
        FILE* sf = search_stats ? fopen("/tmp/luminex_game_stats.txt", "a") : nullptr;
        if (sf) {
            fprintf(sf, "game_ply=%d final_depth=%d nodes=%lld main=%lld qs=%lld "
                "tt_hit_permille=%d tt_cutoff_permille=%d "
                "eval_main_hit_pct=%d eval_qs_hit_pct=%d "
                "null_move=%lld futility=%lld rev_futility=%lld razoring=%lld "
                "probcut=%lld lmp=%lld history_prune=%lld "
                "lmr_total=%lld lmr_research_permille=%d "
                "check_ext=%lld singular_ext=%lld recapture_ext=%lld "
                "first_move_cutoff_pct=%d.%d quiet_search_pct=%d.%d "
                "quiets_gen=%lld quiets_searched=%lld caps_searched=%lld "
                "pmg_tt_cutoffs=%lld pmg_cap_cutoffs=%lld pmg_quiet_cutoffs=%lld\n",
                pos.game_ply(), root_depth,
                (long long)total_nodes, (long long)main_search_nodes, (long long)g_stats.qs_nodes,
                g_stats.tt_probes > 0 ? (int)(g_stats.tt_hits * 1000 / g_stats.tt_probes) : 0,
                g_stats.tt_probes > 0 ? (int)(g_stats.tt_cutoffs * 1000 / g_stats.tt_probes) : 0,
                (g_stats.eval_cache_hits_main + g_stats.eval_cache_misses_main) > 0
                    ? (int)(g_stats.eval_cache_hits_main * 100 / (g_stats.eval_cache_hits_main + g_stats.eval_cache_misses_main)) : 0,
                (g_stats.eval_cache_hits_qs + g_stats.eval_cache_misses_qs) > 0
                    ? (int)(g_stats.eval_cache_hits_qs * 100 / (g_stats.eval_cache_hits_qs + g_stats.eval_cache_misses_qs)) : 0,
                (long long)g_stats.null_move_prunes, (long long)g_stats.futility_prunes,
                (long long)g_stats.rev_futility_prunes, (long long)g_stats.razoring_prunes,
                (long long)g_stats.probcut_prunes, (long long)g_stats.lmp_prunes,
                (long long)g_stats.history_prunes,
                (long long)g_stats.lmr_total,
                g_stats.lmr_total > 0 ? (int)(g_stats.lmr_researches * 1000 / g_stats.lmr_total) : 0,
                (long long)g_stats.check_extensions, (long long)g_stats.singular_extensions,
                (long long)g_stats.recapture_extensions,
                first_move_pct / 10, first_move_pct % 10,
                quiet_search_pct / 10, quiet_search_pct % 10,
                (long long)g_stats.quiets_generated, (long long)g_stats.quiets_searched,
                (long long)g_stats.captures_searched,
                (long long)g_stats.pmg_tt_cutoffs, (long long)g_stats.pmg_capture_cutoffs,
                (long long)g_stats.pmg_quiet_cutoffs);
            fclose(sf);
        }

        // NNUE_CORR_STATS: stand-pat |correction| distribution (see corr_sample)
        if (std::getenv("NNUE_CORR_STATS")) {
            static const char* corr_labels[6] = {"<16", "16-32", "32-64", "64-128", "128-200", ">=200"};
            long long tot = 0;
            for (long long b : corr_buckets) tot += b;
            if (tot > 0) {
                long long acc = 0; int p50 = 5, p90 = 5;
                for (int i = 0; i < 6; ++i) {
                    acc += corr_buckets[i];
                    if (p50 == 5 && acc >= tot / 2) p50 = i;
                    if (p90 == 5 && acc >= (tot * 9) / 10) p90 = i;
                }
                char buf[256];
                std::snprintf(buf, sizeof buf,
                    "info string CORR samples=%lld p50=%scp p90=%scp | <16:%.1f%% 16-32:%.1f%% 32-64:%.1f%% 64-128:%.1f%% 128-200:%.1f%% >=200:%.1f%%\n",
                    tot, corr_labels[p50], corr_labels[p90],
                    100.0 * corr_buckets[0] / tot, 100.0 * corr_buckets[1] / tot,
                    100.0 * corr_buckets[2] / tot, 100.0 * corr_buckets[3] / tot,
                    100.0 * corr_buckets[4] / tot, 100.0 * corr_buckets[5] / tot);
                uci_safe_output(buf);
            }
        }

        if (!search_stats) return best_move;

        std::ostringstream s;
        s << "info string STATS nodes: main=" << g_stats.main_nodes
          << " qs=" << g_stats.qs_nodes;
        if (total_nodes > 0)
            s << " qs_ratio=" << (g_stats.qs_nodes * 100 / total_nodes) << "%";
        s << "\n";
        uci_safe_output(s.str());

        // TT stats
        std::ostringstream tt;
        tt << "info string STATS tt: probes=" << g_stats.tt_probes
           << " hits=" << g_stats.tt_hits
           << " cutoffs=" << g_stats.tt_cutoffs
           << " hit_shallow=" << g_stats.tt_hit_but_shallow;
        if (g_stats.tt_probes > 0)
            tt << " hit_rate=" << (g_stats.tt_hits * 1000 / g_stats.tt_probes) << "permille";
        tt << "\n";
        uci_safe_output(tt.str());

        // Eval cache stats
        int64_t main_eval_total = g_stats.eval_cache_hits_main + g_stats.eval_cache_misses_main;
        int64_t qs_eval_total = g_stats.eval_cache_hits_qs + g_stats.eval_cache_misses_qs;
        std::ostringstream ec;
        ec << "info string STATS eval_cache: main_hits=" << g_stats.eval_cache_hits_main
           << " main_misses=" << g_stats.eval_cache_misses_main;
        if (main_eval_total > 0)
            ec << " main_rate=" << (g_stats.eval_cache_hits_main * 100 / main_eval_total) << "%";
        ec << " qs_hits=" << g_stats.eval_cache_hits_qs
           << " qs_misses=" << g_stats.eval_cache_misses_qs;
        if (qs_eval_total > 0)
            ec << " qs_rate=" << (g_stats.eval_cache_hits_qs * 100 / qs_eval_total) << "%";
        ec << "\n";
        uci_safe_output(ec.str());

        // Qsearch breakdown
        std::ostringstream qs;
        qs << "info string STATS qsearch: stand_pat=" << g_stats.qs_stand_pat_cutoffs
           << " delta=" << g_stats.qs_delta_prunes
           << " cap_searched=" << g_stats.qs_cap_searched
           << " cap_cutoffs=" << g_stats.qs_cap_cutoffs
           << " no_moves=" << g_stats.qs_no_moves;
        if (g_stats.qs_nodes > 0) {
            int64_t total_qs = g_stats.qs_stand_pat_cutoffs + g_stats.qs_delta_prunes
                             + g_stats.qs_cap_searched + g_stats.qs_no_moves;
            // remaining are in-check nodes that searched evasions
            qs << " accounted=" << (total_qs * 100 / g_stats.qs_nodes) << "%";
        }
        qs << "\n";
        uci_safe_output(qs.str());

        // Pruning breakdown
        std::ostringstream pr;
        pr << "info string STATS pruning: null_move=" << g_stats.null_move_prunes
           << " futility=" << g_stats.futility_prunes
           << " rev_futility=" << g_stats.rev_futility_prunes
           << " razoring=" << g_stats.razoring_prunes
           << " probcut=" << g_stats.probcut_prunes
           << " delta_qs=" << g_stats.delta_prunes_qs
           << " lmp=" << g_stats.lmp_prunes
           << " history=" << g_stats.history_prunes
           << "\n";
        uci_safe_output(pr.str());

        // LMR stats
        std::ostringstream lmr;
        lmr << "info string STATS lmr: total=" << g_stats.lmr_total
            << " researches=" << g_stats.lmr_researches;
        if (g_stats.lmr_total > 0)
            lmr << " research_rate=" << (g_stats.lmr_researches * 1000 / g_stats.lmr_total) << "permille";
        lmr << "\n";
        uci_safe_output(lmr.str());

        // Move ordering
        std::ostringstream mo;
        mo << "info string STATS move_order: caps_gen=" << g_stats.captures_generated
           << " caps_searched=" << g_stats.captures_searched
           << " quiets_gen=" << g_stats.quiets_generated
           << " quiets_searched=" << g_stats.quiets_searched
           << " first_move_cutoffs=" << g_stats.first_move_cutoffs
           << " iir_reductions=" << g_stats.iir_reductions
           << "\n";
        uci_safe_output(mo.str());

        // Extensions
        std::ostringstream ext;
        ext << "info string STATS extensions: singular=" << g_stats.singular_extensions
            << " check=" << g_stats.check_extensions
            << " recapture=" << g_stats.recapture_extensions
            << "\n";
        uci_safe_output(ext.str());

        // PMG phase statistics
        int64_t total = g_stats.pmg_tt_cutoffs + g_stats.pmg_capture_cutoffs
                      + g_stats.pmg_quiet_cutoffs + (g_stats.pmg_quiet_generated - g_stats.pmg_quiet_cutoffs);
        std::ostringstream pmg;
        pmg << "info string PMG: tt_cutoffs=" << g_stats.pmg_tt_cutoffs
            << " cap_cutoffs=" << g_stats.pmg_capture_cutoffs
            << " quiet_gen=" << g_stats.pmg_quiet_generated
            << " quiet_cutoffs=" << g_stats.pmg_quiet_cutoffs;
        if (g_stats.pmg_quiet_generated > 0) {
            int quiet_rate = g_stats.pmg_quiet_cutoffs * 1000 / g_stats.pmg_quiet_generated;
            pmg << " quiet_cutoff_rate=" << quiet_rate / 10 << "." << quiet_rate % 10 << "%";
        }
        pmg << " total_nodes=" << total << "\n";
        uci_safe_output(pmg.str());
    }

    return best_move;
}

void uci_info(const Position& pos, int depth, Value score, uint64_t node_count, int time_ms,
              int multipv, Move seed_move, bool lower_bound) {
    line_since_hit = true;
    std::string line;
    uint64_t nps = time_ms > 0 ? node_count * 1000 / uint64_t(time_ms) : 0;
    // In MultiPV mode every line names its index, the best one too (UCI: "for
    // the best move/pv add multipv 1 in the string"); with one line, none does
    const bool mpv = params.multi_pv > 1;
    const std::string mpv_tag = mpv ? std::format(" multipv {}", multipv) : "";
    const char* bound = lower_bound ? " lowerbound" : "";
    const std::string tbhits = tb::max_men() ? std::format(" tbhits {}", tb_hits.load(std::memory_order_relaxed)) : "";
    if (tb_root_shown && std::abs(score) < VALUE_MATE_IN_MAX_PLY) score = tb_root_value;

    // Handle mate scores
    // Note: -VALUE_INFINITE is not a mate score, it means no valid search result
    if (score >= VALUE_MATE_IN_MAX_PLY && score < VALUE_INFINITE) {
        // Root moves are searched at ply 0, so a mate found at ply p is p + 1
        // plies from the root position.
        int mate_in = (VALUE_MATE - score + 2) / 2;                       // Mate in N moves
        std::format_to(std::back_inserter(line), "info depth {}{} score mate {}{} nodes {} nps {}{} pv", depth,
                       mpv_tag, mate_in, bound, node_count, nps, tbhits);
    } else if (score <= -VALUE_MATE_IN_MAX_PLY && score > -VALUE_INFINITE) {
        int mate_in = -(VALUE_MATE + score + 1) / 2;                      // Being mated in N moves
        std::format_to(std::back_inserter(line), "info depth {}{} score mate {}{} nodes {} nps {}{} pv", depth,
                       mpv_tag, mate_in, bound, node_count, nps, tbhits);
    } else {
        // Normal score in centipawns (score is side-to-move relative, like evaluate())
        int score_cp = score * 100 / PAWN_VALUE;
        std::string wdl;
        if (params.show_wdl) {
            // Approximate per-mille model: logistic win curve over the eval;
            // draw share falls as the eval leaves zero and as the board
            // empties (simpler positions convert more decisively).
            double decisive = 1.0 / (1.0 + std::exp(-std::abs(score_cp) / 172.0));
            double draw = 0.50 * std::exp(-(std::abs(score_cp) / 280.0)
                                          * (std::abs(score_cp) / 280.0));
            if (popcount(pos.pieces()) <= 20) draw *= 0.7;
            double win  = score_cp >= 0 ? decisive * (1.0 - draw) : (1.0 - decisive) * (1.0 - draw);
            double loss = 1.0 - draw - win;
            wdl = std::format(" wdl {} {} {}", int(win * 1000), int(draw * 1000), int(loss * 1000));
        }
        std::format_to(std::back_inserter(line), "info depth {}{} score cp {}{}{} nodes {} nps {}{} pv", depth,
                       mpv_tag, score_cp, bound, wdl, node_count, nps, tbhits);
    }

    // Extract PV from TT (uses std::formatter<luminex::Move> for each move).
    // MultiPV lines are seeded with their own root move; the TT walk then
    // continues from the resulting position.
    // The printed line stops at the first position where the game is over by
    // the 50-move rule, repetition or insufficient material: moves past it are
    // what fastchess reports as "PV continues after fifty-move rule". The walk
    // itself runs on unchanged, because its TT probes refresh entry ages and
    // stopping it early would change later searches.
    Position pv_pos = pos;
    Move pv_moves[64];
    int pv_count = 0;
    uint64_t pv_keys[64];
    bool pv_game_over = false;

    if (seed_move != MOVE_NONE) {
        pv_keys[0] = pv_pos.key();
        pv_moves[0] = seed_move;
        pv_count = 1;
        std::format_to(std::back_inserter(line), " {}", seed_move);
        pv_pos.do_move(seed_move);
        pv_game_over = pv_pos.is_draw();
    }

    for (int i = 0; i < 64 - pv_count; ++i) {
        bool found;
        TTEntry* pv_tte = TT.probe(pv_pos.key(), found);
        if (!found || pv_tte->move() == MOVE_NONE) break;

        Move m = pv_tte->move();
        // Validate move is legal
        if (!pv_pos.legal(m)) break;

        // Cycle detection
        for (int j = 0; j < pv_count; ++j) {
            if (pv_keys[j] == pv_pos.key()) { pv_count = -1; break; }
        }
        if (pv_count < 0) break;

        pv_keys[pv_count] = pv_pos.key();
        pv_moves[pv_count++] = m;
        if (!pv_game_over) std::format_to(std::back_inserter(line), " {}", m);
        if (!pv_pos.do_move(m)) break;
        if (!pv_game_over) pv_game_over = pv_pos.is_draw();
    }

    // Undo PV moves to restore position
    for (int i = pv_count - 1; i >= 0; --i) {
        pv_pos.undo_move(pv_moves[i]);
    }

    line += "\n";

    // Thread-safe output
    uci_safe_output(line);
}

void init_search_params() {
    init_reductions();
}

void clear_correction_history() {
    // Tables live per-worker, and every worker persists across searches (the
    // main one and the helpers'), so all of them are cleared between games.
    auto clear = [](SearchWorker* w) {
        std::memset(&w->corrhist_pawn, 0, sizeof(CorrHistTable));
        std::memset(w->corrhist_nonpawn, 0, sizeof(CorrHistTable) * 2);
        std::memset(&w->corrhist_minor, 0, sizeof(CorrHistTable));
        std::memset(&w->corrhist_major, 0, sizeof(CorrHistTable));
        std::memset(&w->corrhist_kingpawns, 0, sizeof(CorrHistTable));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_search_history() {
    auto clear = [](SearchWorker* w) {
        std::memset(w->history, 0, sizeof(w->history));
        std::memset(w->capture_history, 0, sizeof(w->capture_history));
        std::memset(w->counter_move_table, 0, sizeof(w->counter_move_table));
        std::memset(w->low_ply_history, 0, sizeof(w->low_ply_history));
        std::memset(w->killers, 0, sizeof(w->killers));
        std::memset(w->counter_moves, 0, sizeof(w->counter_moves));
        std::memset(w->continuation_history, 0, sizeof(w->continuation_history));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_clock_lag() {
    reset_clock_lag();
}

// =====================================================================================================================
// Endgame tables
// =====================================================================================================================
// Ronald de Man's Syzygy tables (github.com/syzygy1/tb) hold every position of up to 7 men: its value under the
// 50-move rule (the .rtbw files) and the plies to its next capture or pawn move on the best line (the .rtbz files).
// This reader is ours, written for Luminex from the format, which we learned from python-chess's reader (Niklas
// Fiekas, chess/syzygy.py); our tests compare its every probe with that reader's. The index tables are built from
// their definitions here, not copied.

namespace tb {

namespace {

constexpr int MEN = 7;                      // the most men in a table
constexpr uint32_t WDL_MAGIC = 0x5d23e871;  // a file's first four bytes, little-endian
constexpr uint32_t DTZ_MAGIC = 0xa50c66d7;

uint32_t le16(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; }
uint32_t le32(const uint8_t* p) { return le16(p) | le16(p + 2) << 16; }
uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint64_t be64(const uint8_t* p) { return uint64_t(be32(p)) << 32 | be32(p + 4); }

// --- a position's index ----------------------------------------------------------------------------------------------
// A table without pawns folds the board's 8 symmetries into the triangle a1-d1-d4: its first man stands in the
// triangle and, when that man stands on the a1-h8 diagonal, the first man of its leading group off the diagonal
// stands below it. The leading group (the two kings, or three men each alone of its kind) is one digit of the
// index; every other group of like men is a combination of the squares the men before it leave free. A table with
// pawns folds the board left to right only, and keeps a sub-table per file a-d of its leading pawn: of the leading
// side's pawns, the one nearest the a/h-file and then the 2nd rank.

uint64_t choose_[MEN][64];    // choose_[k][n] = C(n, k)
int8_t tri_[64];              // a square's class in the triangle: b1 c1 d1 c2 d2 d3 0-5, a1 b2 c3 d4 6-9
uint8_t lower_[64];           // below the diagonal 0-27 in square order, on it 28-35, above it its mirror's
int16_t kings_[10][64];       // the kings' digit: the first king's class, the second's square
uint8_t flap_[64];            // a pawn's file folded to a-d, times 6, plus its rank - 2: the leader's is the lowest
uint8_t twist_[64];           // the other leading pawns' order: files d/e, c/f, b/g, a/h, each from the 7th rank down
uint64_t lead_at_[MEN][24];   // the leader's digit with k more leading pawns: where its flap_ starts
uint64_t lead_n_[MEN][4];     // and the digit's values on each file

constexpr int CLASS_SQ[10] = {1, 2, 3, 10, 11, 19, 0, 9, 18, 27};

constexpr int sq_file(int s) { return s & 7; }
constexpr int sq_rank(int s) { return s >> 3; }
constexpr int diag_side(int s) { return sq_rank(s) - sq_file(s); }   // < 0 below the a1-h8 diagonal, > 0 above it
constexpr int diag_flip(int s) { return ((s >> 3) | (s << 3)) & 63; }

void init_index() {
    for (int n = 0; n < 64; ++n)
        for (int k = 0; k < MEN; ++k)
            choose_[k][n] = k == 0 ? 1 : n == 0 ? 0 : choose_[k - 1][n - 1] + choose_[k][n - 1];
    for (int s = 0; s < 64; ++s) {
        int f = sq_file(s), r = sq_rank(s);
        if (f > 3) f = 7 - f;
        if (r > 3) r = 7 - r;
        if (r > f) std::swap(r, f);
        for (int c = 0; c < 10; ++c)
            if (CLASS_SQ[c] == r * 8 + f) tri_[s] = int8_t(c);
    }
    int below = 0;
    for (int s = 0; s < 64; ++s)
        if (diag_side(s) < 0) lower_[s] = uint8_t(below++);
    for (int s = 0; s < 64; ++s) {
        if (diag_side(s) == 0) lower_[s] = uint8_t(28 + sq_file(s));
        if (diag_side(s) > 0) lower_[s] = lower_[diag_flip(s)];
    }
    // The kings never touch. A first king on the diagonal has the second below it, or on it after all the others.
    const auto touch = [](int a, int b) {
        return std::abs(sq_file(a) - sq_file(b)) <= 1 && std::abs(sq_rank(a) - sq_rank(b)) <= 1;
    };
    int16_t kk = 0;
    for (int c = 0; c < 10; ++c)
        for (int s = 0; s < 64; ++s)
            kings_[c][s] = touch(CLASS_SQ[c], s) || (c >= 6 && diag_side(s) >= 0) ? int16_t(-1) : kk++;
    for (int c = 6; c < 10; ++c)
        for (int s = 0; s < 64; s += 9)
            if (!touch(CLASS_SQ[c], s)) kings_[c][s] = kk++;
    for (int s = 0; s < 64; ++s) {
        const int r = sq_rank(s), f = std::min(sq_file(s), 7 - sq_file(s));
        const bool pawn_rank = r >= 1 && r <= 6;
        flap_[s] = pawn_rank ? uint8_t(f * 6 + r - 1) : 0;
        twist_[s] = pawn_rank ? uint8_t((3 - f) * 12 + (6 - r) * 2 + (sq_file(s) < 4)) : 0;
    }
    for (int k = 0; k < MEN; ++k)
        for (int f = 0; f < 4; ++f) {
            uint64_t n = 0;
            for (int j = 0; j < 6; ++j) {
                lead_at_[k][f * 6 + j] = n;
                n += choose_[k][twist_[(j + 1) * 8 + f]];
            }
            lead_n_[k][f] = n;
        }
}

// How a table orders the men of one side to move (and one file of its leading pawn)
struct Layout {
    uint8_t man[MEN] = {};       // the format's codes: 1-6 pawn to king, plus 8 for black
    uint8_t group[MEN] = {};     // at a group's first man: its size
    uint64_t weight[MEN] = {};   // at a group's first man: its digit's weight in the index
    uint64_t size = 0;           // the positions
};

// Sets the groups and weights: the digits run in the men's order, the leading group's at place 'order' and the
// other side's pawns' at 'order2', the first digit the lowest. False for a header that makes no sense.
bool weigh(Layout& L, int men, bool pawns, int lead, int other, int order, int order2, int file) {
    L.group[0] = uint8_t(lead);
    int i = lead;
    if (other) {
        L.group[i] = uint8_t(other);
        i += other;
    }
    while (i < men) {
        int j = i;
        while (j < men && L.man[j] == L.man[i]) ++j;
        L.group[i] = uint8_t(j - i);
        i = j;
    }
    i = lead + (other && order2 < 15 ? other : 0);
    int free = 64 - i;
    uint64_t w = 1;
    for (int k = 0; i < men || k == order || (other && k == order2); ++k) {
        if (k > 15) return false;
        if (k == order) {
            L.weight[0] = w;
            w *= pawns ? lead_n_[lead - 1][file] : lead == 3 ? 31332 : 462;
        } else if (other && k == order2) {
            L.weight[lead] = w;
            w *= choose_[other][48 - lead];
        } else {
            if (i >= men) return false;
            L.weight[i] = w;
            w *= choose_[L.group[i]][free];
            free -= L.group[i];
            i += L.group[i];
        }
    }
    L.size = w;
    return true;
}

// A group of like men as a combination of the squares the men before it leave free (off: 8 for pawns, which
// stand on ranks 2-7); sorts the group's squares
uint64_t combination(int* sq, int from, int count, int off) {
    for (int a = from + 1; a < from + count; ++a)
        for (int b = a; b > from && sq[b - 1] > sq[b]; --b) std::swap(sq[b - 1], sq[b]);
    uint64_t c = 0;
    for (int m = 0; m < count; ++m) {
        const int s = sq[from + m];
        int earlier = 0;
        for (int l = 0; l < from; ++l) earlier += sq[l] < s;
        c += choose_[m + 1][s - earlier - off];
    }
    return c;
}

// The index of a position in a table without pawns. sq: the men's squares in the layout's order (the symmetry is
// applied to them); lead: the leading group's men, 3 or 2.
uint64_t index_pieces(const Layout& L, int men, int lead, int* sq) {
    if (sq[0] & 4)
        for (int i = 0; i < men; ++i) sq[i] ^= 7;
    if (sq[0] & 32)
        for (int i = 0; i < men; ++i) sq[i] ^= 56;
    for (int i = 0; i < lead; ++i)
        if (diag_side(sq[i])) {
            if (diag_side(sq[i]) > 0)
                for (int j = 0; j < men; ++j) sq[j] = diag_flip(sq[j]);
            break;
        }
    uint64_t idx;
    if (lead == 2)
        idx = uint64_t(kings_[tri_[sq[0]]][sq[1]]);
    else {
        const int a = sq[1] > sq[0], b = (sq[2] > sq[0]) + (sq[2] > sq[1]);
        if (diag_side(sq[0]))
            idx = uint64_t(tri_[sq[0]] * 63 * 62 + (sq[1] - a) * 62 + (sq[2] - b));
        else if (diag_side(sq[1]))
            idx = uint64_t(6 * 63 * 62 + sq_file(sq[0]) * 28 * 62 + lower_[sq[1]] * 62 + (sq[2] - b));
        else if (diag_side(sq[2]))
            idx = uint64_t(6 * 63 * 62 + 4 * 28 * 62 + sq_file(sq[0]) * 7 * 28 + (sq_file(sq[1]) - a) * 28
                           + lower_[sq[2]]);
        else
            idx = uint64_t(6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + sq_file(sq[0]) * 7 * 6 + (sq_file(sq[1]) - a) * 6
                           + (sq_file(sq[2]) - b));
    }
    idx *= L.weight[0];
    for (int i = lead; i < men; i += L.group[i]) idx += combination(sq, i, L.group[i], 0) * L.weight[i];
    return idx;
}

// The index of a position in a table with pawns: sq starts with the leading pawns, the leader first, then the
// other side's pawns
uint64_t index_pawns(const Layout& L, int men, int lead, int other, int* sq) {
    if (sq[0] & 4)
        for (int i = 0; i < men; ++i) sq[i] ^= 7;
    for (int i = 1; i < lead; ++i)
        for (int j = i + 1; j < lead; ++j)
            if (twist_[sq[i]] < twist_[sq[j]]) std::swap(sq[i], sq[j]);
    uint64_t idx = lead_at_[lead - 1][flap_[sq[0]]];
    for (int i = 1; i < lead; ++i) idx += choose_[lead - i][twist_[sq[i]]];
    idx *= L.weight[0];
    int i = lead;
    if (other) {
        idx += combination(sq, i, other, 8) * L.weight[i];
        i += other;
    }
    for (; i < men; i += L.group[i]) idx += combination(sq, i, L.group[i], 0) * L.weight[i];
    return idx;
}

// --- the values --------------------------------------------------------------------------------------------------------
// A table's values are the leaves of a grammar of pairs of symbols; the symbols are Huffman-coded (canonically,
// longer codes numerically lower) in blocks of 2^block_bits bytes, and an index every 2^index_bits values says
// where in which block the middle one starts.

struct Coder {
    const uint8_t* index = nullptr;   // per index entry: the block (le32) and the place in it (le16)
    const uint8_t* sizes = nullptr;   // per block: its values - 1 (le16)
    const uint8_t* blocks = nullptr;
    const uint8_t* pairs = nullptr;   // per symbol, 3 bytes: two 12-bit halves; the second 0xfff: a value
    const uint8_t* first = nullptr;   // per code length from min_len: its first symbol (le16)
    std::vector<uint64_t> base;       // per code length from min_len: its lowest code, left-aligned in 64 bits
    std::vector<uint16_t> span;       // per symbol: the values it stands for - 1
    uint64_t index_bytes = 0, size_bytes = 0, block_bytes = 0;
    int block_bits = 0, index_bits = 0, min_len = 0;
    int constant = -1;                // >= 0: every position's value (the table stores no blocks)
    uint8_t flags = 0;
};

// Reads the coder's header at p for a table of 'positions' positions: returns the byte after it, null if broken
const uint8_t* setup(Coder& c, const uint8_t* p, const uint8_t* end, uint64_t positions, bool wdl) {
    if (end - p < 2) return nullptr;
    c.flags = p[0];
    if (p[0] & 0x80) {
        c.constant = wdl ? p[1] : 0;
        return p + 2;
    }
    if (end - p < 12) return nullptr;
    c.block_bits = p[1];
    c.index_bits = p[2];
    const uint64_t real_blocks = le32(p + 4);
    const uint64_t blocks = real_blocks + p[3];
    const int max_len = p[8];
    c.min_len = p[9];
    const int lengths = max_len - c.min_len + 1;
    if (c.min_len < 1 || lengths < 1 || max_len > 64 || c.index_bits < 1 || c.index_bits > 40 || c.block_bits > 30
        || end - p < 12 + 2 * lengths)
        return nullptr;
    c.first = p + 10;
    const int symbols = int(le16(p + 10 + 2 * lengths));
    c.pairs = p + 12 + 2 * lengths;
    const uint8_t* next = c.pairs + 3 * symbols + (symbols & 1);
    if (next > end) return nullptr;
    c.index_bytes = 6 * ((positions + (uint64_t(1) << c.index_bits) - 1) >> c.index_bits);
    c.size_bytes = 2 * blocks;
    c.block_bytes = real_blocks << c.block_bits;
    // Each symbol's span from its halves' (depth first: a symbol's halves can come after it)
    c.span.assign(size_t(symbols), 0);
    std::vector<uint8_t> state(size_t(symbols), 0);   // 0 new, 1 waiting for its halves, 2 done
    std::vector<int> stack;
    for (int root = 0; root < symbols; ++root) {
        if (state[root] == 2) continue;
        stack.assign(1, root);
        while (!stack.empty()) {
            const int s = stack.back();
            if (state[s] == 2) {
                stack.pop_back();
                continue;
            }
            const uint8_t* w = c.pairs + 3 * s;
            const int left = w[0] | (w[1] & 15) << 8, right = w[1] >> 4 | w[2] << 4;
            if (right == 0xfff) {
                state[s] = 2;
                stack.pop_back();
                continue;
            }
            if (left >= symbols || right >= symbols) return nullptr;
            if (state[left] == 2 && state[right] == 2) {
                c.span[s] = uint16_t(std::min(c.span[left] + c.span[right] + 1, 0xffff));
                state[s] = 2;
                stack.pop_back();
                continue;
            }
            if (state[left] == 1 || state[right] == 1) return nullptr;   // a cycle
            state[s] = 1;
            if (state[left] == 0) stack.push_back(left);
            if (state[right] == 0 && right != left) stack.push_back(right);
        }
    }
    c.base.assign(size_t(lengths), 0);
    for (int i = lengths - 2; i >= 0; --i)
        c.base[i] = (c.base[i + 1] + le16(c.first + 2 * i) - le16(c.first + 2 * i + 2)) / 2;
    for (int i = 0; i < lengths; ++i) c.base[i] <<= 64 - (c.min_len + i);
    return next;
}

// The value at index idx
int decode(const Coder& c, uint64_t idx, bool wdl) {
    if (c.constant >= 0) return c.constant;
    const uint8_t* entry = c.index + 6 * (idx >> c.index_bits);
    int64_t lit = int64_t(idx & ((uint64_t(1) << c.index_bits) - 1)) - (int64_t(1) << (c.index_bits - 1))
                + int64_t(le16(entry + 4));
    uint32_t block = le32(entry);
    while (lit < 0) lit += int64_t(le16(c.sizes + 2 * --block)) + 1;
    while (lit > int64_t(le16(c.sizes + 2 * block))) lit -= int64_t(le16(c.sizes + 2 * block++)) + 1;
    const uint8_t* p = c.blocks + (uint64_t(block) << c.block_bits);
    uint64_t code = be64(p);
    p += 8;
    int used = 0;   // code's empty low bits
    int sym;
    for (;;) {
        int i = 0;
        while (code < c.base[i]) ++i;
        const int len = c.min_len + i;
        sym = int(le16(c.first + 2 * i)) + int((code - c.base[i]) >> (64 - len));
        if (lit <= c.span[sym]) break;
        lit -= int64_t(c.span[sym]) + 1;
        code <<= len;
        used += len;
        if (used >= 32) {
            used -= 32;
            code |= uint64_t(be32(p)) << used;
            p += 4;
        }
    }
    while (c.span[sym]) {
        const uint8_t* w = c.pairs + 3 * sym;
        const int left = w[0] | (w[1] & 15) << 8;
        if (lit <= c.span[left])
            sym = left;
        else {
            lit -= int64_t(c.span[left]) + 1;
            sym = w[1] >> 4 | w[2] << 4;
        }
    }
    const uint8_t* w = c.pairs + 3 * sym;
    return wdl ? w[0] : w[0] | (w[1] & 15) << 8;
}

// --- the files -----------------------------------------------------------------------------------------------------------

// A file mapped read-only
struct Mapped {
    const uint8_t* data = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE mapping = nullptr;
#endif

    bool open(const std::string& path) {
#ifdef _WIN32
        HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER bytes;
        const bool sized = GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0;
        HANDLE m = sized ? CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        CloseHandle(file);
        if (!m) return false;
        void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(m);
            return false;
        }
        mapping = m;
        data = static_cast<const uint8_t*>(view);
        size = uint64_t(bytes.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat info;
        if (fstat(fd, &info) != 0 || info.st_size <= 0) {
            ::close(fd);
            return false;
        }
        void* view = mmap(nullptr, size_t(info.st_size), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) return false;
#ifdef MADV_RANDOM
        madvise(view, size_t(info.st_size), MADV_RANDOM);
#endif
        data = static_cast<const uint8_t*>(view);
        size = uint64_t(info.st_size);
#endif
        return true;
    }

    void close() {
        if (!data) return;
#ifdef _WIN32
        UnmapViewOfFile(data);
        CloseHandle(mapping);
        mapping = nullptr;
#else
        munmap(const_cast<uint8_t*>(data), size_t(size));
#endif
        data = nullptr;
        size = 0;
    }
};

// One material's tables
struct Table {
    std::string wdl_path, dtz_path;      // empty: no such file
    int men = 0, lead = 0, other = 0;    // lead: the leading group's men; other: the other side's pawns
    bool pawns = false, symmetric = false;
    uint32_t key = 0;                    // the material, the file name's first side as white
    uint32_t wdl_key = 0, dtz_key = 0;   // the material with each file's first colour as white
    std::mutex lock;
    std::atomic<int> wdl_state{0}, dtz_state{0};   // 0 not opened, 1 ready, -1 missing or broken
    Mapped wdl, dtz;
    int wdl_sides = 0;
    Layout wdl_layout[4][2], dtz_layout[4];
    Coder wdl_coder[4][2], dtz_coder[4];
    const uint8_t* dtz_maps = nullptr;   // the DTZ file's value maps
    uint32_t dtz_map_at[4][4] = {};      // per file and WDL value: where its map starts
};

// The material in 3 bits per colour and piece type, pawn to queen, white's in the low 15
uint32_t material(const Position& pos) {
    uint32_t key = 0;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 5; ++t)
            key |= uint32_t(popcount(pos.pieces(Color(c), PieceType(t)))) << (3 * (5 * c + t));
    return key;
}

uint32_t swap_colours(uint32_t key) { return key >> 15 | (key & 0x7fff) << 15; }

// A layout's material, its first colour as white; -1 unless it has one king of each colour
int64_t layout_material(const Layout& L, int men) {
    uint32_t key = 0;
    int kings = 0;
    for (int i = 0; i < men; ++i) {
        const int type = L.man[i] & 7, colour = L.man[i] >> 3;
        if (type < 1 || type > 6 || colour > 1) return -1;
        if (type == 6)
            kings += colour ? 16 : 1;
        else
            key += uint32_t(1) << (3 * (5 * colour + type - 1));
    }
    return kings == 17 ? int64_t(key) : -1;
}

// Whether a layout's men are the table's (in either colour order) with the leading group the format's
bool valid(const Table& t, const Layout& L, uint32_t key) {
    if (layout_material(L, t.men) != int64_t(key) || (key != t.key && key != swap_colours(t.key))) return false;
    if (t.pawns) {
        for (int i = 0; i < t.lead + t.other; ++i)
            if ((L.man[i] & 7) != 1 || L.man[i] != L.man[i < t.lead ? 0 : t.lead]) return false;
        return !t.other || L.man[t.lead] != L.man[0];
    }
    if (t.lead == 2) return (L.man[0] == 6 && L.man[1] == 14) || (L.man[0] == 14 && L.man[1] == 6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < t.men; ++j)
            if (j != i && L.man[j] == L.man[i]) return false;
    return true;
}

int nibble(uint8_t b, int side) { return side ? b >> 4 : b & 15; }

// Reads the men's orders for every file (one with no pawns) and side into at(file, side); returns the byte after
template <class At>
const uint8_t* read_layouts(const Table& t, const uint8_t* p, const uint8_t* end, int sides, At at) {
    const int files = t.pawns ? 4 : 1;
    const int head = t.other ? 2 : 1;
    for (int f = 0; f < files; ++f) {
        if (end - p < head + t.men) return nullptr;
        for (int s = 0; s < sides; ++s) {
            Layout& L = at(f, s);
            for (int i = 0; i < t.men; ++i) L.man[i] = uint8_t(nibble(p[head + i], s));
            if (!weigh(L, t.men, t.pawns, t.lead, t.other, nibble(p[0], s), t.other ? nibble(p[1], s) : 15, f))
                return nullptr;
        }
        p += head + t.men;
    }
    return p;
}

const uint8_t* align(const uint8_t* base, const uint8_t* p, int to) {
    return base + ((uint64_t(p - base) + uint64_t(to) - 1) & ~uint64_t(to - 1));
}

bool open_wdl(Table& t) {
    if (t.wdl_path.empty() || !t.wdl.open(t.wdl_path)) return false;
    const uint8_t* const d = t.wdl.data;
    const uint8_t* const end = d + t.wdl.size;
    if (t.wdl.size % 64 != 16 || le32(d) != WDL_MAGIC || bool(d[4] & 2) != t.pawns) return false;
    t.wdl_sides = d[4] & 1 ? 2 : 1;
    const uint8_t* p = read_layouts(t, d + 5, end, 2, [&](int f, int s) -> Layout& { return t.wdl_layout[f][s]; });
    if (!p || layout_material(t.wdl_layout[0][0], t.men) < 0) return false;
    t.wdl_key = uint32_t(layout_material(t.wdl_layout[0][0], t.men));
    const int files = t.pawns ? 4 : 1;
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < 2; ++s)
            if (!valid(t, t.wdl_layout[f][s], t.wdl_key)) return false;
    p = align(d, p, 2);
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s)
            if (!(p = setup(t.wdl_coder[f][s], p, end, t.wdl_layout[f][s].size, true))) return false;
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            t.wdl_coder[f][s].index = p;
            p += t.wdl_coder[f][s].index_bytes;
        }
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            t.wdl_coder[f][s].sizes = p;
            p += t.wdl_coder[f][s].size_bytes;
        }
    for (int f = 0; f < files; ++f)
        for (int s = 0; s < t.wdl_sides; ++s) {
            p = align(d, p, 64);
            t.wdl_coder[f][s].blocks = p;
            p += t.wdl_coder[f][s].block_bytes;
        }
    return p <= end;
}

bool open_dtz(Table& t) {
    if (t.dtz_path.empty() || !t.dtz.open(t.dtz_path)) return false;
    const uint8_t* const d = t.dtz.data;
    const uint8_t* const end = d + t.dtz.size;
    if (t.dtz.size % 64 != 16 || le32(d) != DTZ_MAGIC || bool(d[4] & 2) != t.pawns) return false;
    const uint8_t* p = read_layouts(t, d + 5, end, 1, [&](int f, int) -> Layout& { return t.dtz_layout[f]; });
    if (!p || layout_material(t.dtz_layout[0], t.men) < 0) return false;
    t.dtz_key = uint32_t(layout_material(t.dtz_layout[0], t.men));
    const int files = t.pawns ? 4 : 1;
    for (int f = 0; f < files; ++f)
        if (!valid(t, t.dtz_layout[f], t.dtz_key)) return false;
    p = align(d, p, 2);
    for (int f = 0; f < files; ++f)
        if (!(p = setup(t.dtz_coder[f], p, end, t.dtz_layout[f].size, false))) return false;
    // The maps from a stored value to plies, per WDL value: win, loss, cursed win, blessed loss
    t.dtz_maps = p;
    for (int f = 0; f < files; ++f) {
        const int flags = t.dtz_coder[f].flags;
        if (!(flags & 2)) continue;
        if (flags & 16) p = align(d, p, 2);
        for (int i = 0; i < 4; ++i) {
            if (end - p < 2) return false;
            if (flags & 16) {
                t.dtz_map_at[f][i] = uint32_t((p + 2 - t.dtz_maps) / 2);
                p += 2 + 2 * le16(p);
            } else {
                t.dtz_map_at[f][i] = uint32_t(p + 1 - t.dtz_maps);
                p += 1 + p[0];
            }
        }
    }
    p = align(d, p, 2);
    for (int f = 0; f < files; ++f) {
        t.dtz_coder[f].index = p;
        p += t.dtz_coder[f].index_bytes;
    }
    for (int f = 0; f < files; ++f) {
        t.dtz_coder[f].sizes = p;
        p += t.dtz_coder[f].size_bytes;
    }
    for (int f = 0; f < files; ++f) {
        p = align(d, p, 64);
        t.dtz_coder[f].blocks = p;
        p += t.dtz_coder[f].block_bytes;
    }
    return p <= end;
}

// Opens a table's file on its first probe
bool ready(Table& t, bool dtz) {
    std::atomic<int>& state = dtz ? t.dtz_state : t.wdl_state;
    if (const int s = state.load(std::memory_order_acquire)) return s > 0;
    std::lock_guard<std::mutex> hold(t.lock);
    int s = state.load(std::memory_order_relaxed);
    if (!s) {
        s = (dtz ? open_dtz(t) : open_wdl(t)) ? 1 : -1;
        if (s < 0) (dtz ? t.dtz : t.wdl).close();
        state.store(s, std::memory_order_release);
    }
    return s > 0;
}

std::vector<std::unique_ptr<Table>> tables_;
struct Slot {
    uint32_t key = 0;
    Table* table = nullptr;
};
constexpr uint32_t SLOTS = 1 << 13;
Slot slots_[SLOTS];
int max_men_ = 0;

uint32_t slot_of(uint32_t key) { return (key * 0x9e3779b1u) >> 19; }

Table* find(uint32_t key) {
    for (uint32_t h = slot_of(key); slots_[h].table; h = (h + 1) & (SLOTS - 1))
        if (slots_[h].key == key) return slots_[h].table;
    return nullptr;
}

void insert(uint32_t key, Table* t) {
    uint32_t h = slot_of(key);
    while (slots_[h].table && slots_[h].key != key) h = (h + 1) & (SLOTS - 1);
    slots_[h] = Slot{key, t};
}

// A file name's material ("KRPvKR": white first) and men; false for any other name
bool parse_stem(const std::string& stem, uint32_t& key, int& men) {
    static constexpr char LETTERS[] = "PNBRQK";
    const size_t v = stem.find('v');
    if (v == std::string::npos || stem.empty() || stem[0] != 'K' || v + 1 >= stem.size() || stem[v + 1] != 'K')
        return false;
    key = 0;
    men = 0;
    for (size_t i = 0; i < stem.size(); ++i) {
        if (i == v) continue;
        const char* at = stem[i] ? std::strchr(LETTERS, stem[i]) : nullptr;
        if (!at) return false;
        const int type = int(at - LETTERS);
        if (type == 5 && i != 0 && i != v + 1) return false;
        if (type < 5) key += uint32_t(1) << (3 * (5 * (i > v) + type));
        ++men;
    }
    return men >= 3 && men <= MEN;
}

// --- probing -------------------------------------------------------------------------------------------------------------

enum class Found : uint8_t { Value, OtherSide, Missing };

// The value pos's table stores for it: its WDL (dtz false), or its DTZ in plies with wdl, pos's WDL, choosing the
// map. A position whose best move is a capture may store anything: the callers settle the captures first.
Found read_table(const Position& pos, bool dtz, int wdl, int& out) {
    const uint32_t mat = material(pos);
    Table* t = find(mat);
    if (!t || !ready(*t, dtz)) return Found::Missing;
    const bool black = pos.side_to_move() == BLACK;
    // The table's first colour is white with the colours as they stand, or swapped (the board flipped with them)
    const bool flip = t->symmetric ? black : mat != (dtz ? t->dtz_key : t->wdl_key);
    const int side = flip != black;
    const int sflip = flip && t->pawns ? 56 : 0;
    int sq[MEN];
    int i = 0, file = 0;
    if (t->pawns) {
        const int lead_man = (dtz ? t->dtz_layout[0] : t->wdl_layout[0][0]).man[0];
        for (Bitboard b = pos.pieces(Color((lead_man >> 3) ^ flip), PAWN); b;) sq[i++] = pop_lsb(b) ^ sflip;
        for (int j = 1; j < t->lead; ++j)
            if (flap_[sq[j]] < flap_[sq[0]]) std::swap(sq[0], sq[j]);
        file = std::min(sq_file(sq[0]), 7 - sq_file(sq[0]));
    }
    const Coder* c;
    const Layout* L;
    if (dtz) {
        c = &t->dtz_coder[file];
        if ((t->pawns || !t->symmetric) && (c->flags & 1) != side) return Found::OtherSide;
        L = &t->dtz_layout[file];
    } else {
        if (side >= t->wdl_sides) return Found::Missing;
        c = &t->wdl_coder[file][side];
        L = &t->wdl_layout[file][side];
    }
    while (i < t->men) {
        const int man = L->man[i];
        for (Bitboard b = pos.pieces(Color((man >> 3) ^ flip), PieceType((man & 7) - 1)); b;)
            sq[i++] = pop_lsb(b) ^ sflip;
    }
    int v = decode(*c, t->pawns ? index_pawns(*L, t->men, t->lead, t->other, sq)
                                : index_pieces(*L, t->men, t->lead, sq), !dtz);
    if (!dtz) {
        out = v - 2;
        return Found::Value;
    }
    if (c->flags & 2) {
        const uint32_t at = t->dtz_map_at[file][wdl == 2 ? 0 : wdl == -2 ? 1 : wdl == 1 ? 2 : 3];
        v = c->flags & 16 ? int(le16(t->dtz_maps + 2 * (at + uint32_t(v)))) : int(t->dtz_maps[at + uint32_t(v)]);
    }
    if (!(c->flags & (wdl == 2 ? 4 : wdl == -2 ? 8 : 0)) || (wdl & 1)) v *= 2;
    out = v;
    return Found::Value;
}

// The WDL value with the captures settled: the tables leave a position whose best move is a capture any value, so
// alpha-beta over the captures (en passant aside: the tables know none) decides. capture_wins: set when the best
// move is a winning capture, which makes the DTZ one ply.
int settle(Position& pos, int alpha, int beta, bool& ok, bool* capture_wins) {
    if (popcount(pos.pieces()) == 2) return 0;
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!m.is_capture() || m.is_en_passant() || !pos.do_move(m)) continue;
        const int v = -settle(pos, -beta, -alpha, ok, nullptr);
        pos.undo_move(m);
        if (!ok) return 0;
        if (v > alpha) {
            if (v >= beta) {
                if (capture_wins) *capture_wins = true;
                return v;
            }
            alpha = v;
        }
    }
    int v = 0;
    if (read_table(pos, false, 0, v) != Found::Value) {
        ok = false;
        return 0;
    }
    if (alpha >= v) {
        if (capture_wins) *capture_wins = alpha > 0;
        return alpha;
    }
    return v;
}

// The best en passant capture's settled value (-3: none), and whether every legal move is one
int en_passant(Position& pos, bool& ok, bool& only) {
    int best = -3;
    only = true;
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!m.is_en_passant()) {
            only = false;
            continue;
        }
        if (!pos.do_move(m)) continue;
        const int v = -settle(pos, -2, 2, ok, nullptr);
        pos.undo_move(m);
        if (!ok) return -3;
        best = std::max(best, v);
    }
    return best;
}

int wdl_full(Position& pos, bool& ok) {
    int v = settle(pos, -2, 2, ok, nullptr);
    if (!ok || pos.ep_square() == SQUARE_NONE) return v;
    bool only = false;
    const int ep = en_passant(pos, ok, only);
    if (!ok) return 0;
    if (ep > -3 && (ep >= v || (v == 0 && only))) v = ep;
    return v;
}

int dtz_before_zeroing(int wdl) { return wdl == 2 ? 1 : wdl == 1 ? 101 : wdl == -1 ? -101 : wdl == -2 ? -1 : 0; }

bool mated(const Position& pos) {
    ScoredMove list[Position::MAX_MOVES];
    return pos.is_check() && generate<MOVES_LEGAL>(pos, list) == list;
}

int dtz_full(Position& pos, bool& ok);

int dtz_no_ep(Position& pos, bool& ok) {
    bool capture_wins = false;
    const int wdl = settle(pos, -2, 2, ok, &capture_wins);
    if (!ok || wdl == 0) return 0;
    if (capture_wins) return dtz_before_zeroing(wdl);
    ScoredMove list[Position::MAX_MOVES];
    const ScoredMove* end = generate<MOVES_LEGAL>(pos, list);
    if (wdl > 0)   // a pawn move that keeps the win zeroes at once
        for (const ScoredMove* it = list; it != end; ++it) {
            const Move m = it->move;
            if (pos.piece_type_on(m.from()) != PAWN || m.is_capture() || !pos.do_move(m)) continue;
            const int v = -wdl_full(pos, ok);
            pos.undo_move(m);
            if (!ok) return 0;
            if (v == wdl) return wdl == 2 ? 1 : 101;
        }
    int dtz = 0;
    const Found found = read_table(pos, true, wdl, dtz);
    if (found == Found::Value) return dtz_before_zeroing(wdl) + (wdl > 0 ? dtz : -dtz);
    if (found == Found::Missing) {
        ok = false;
        return 0;
    }
    // The table holds the other side to move: one ply
    if (wdl > 0) {
        int best = 0xffff;
        for (const ScoredMove* it = list; it != end; ++it) {
            const Move m = it->move;
            if (pos.piece_type_on(m.from()) == PAWN || m.is_capture() || !pos.do_move(m)) continue;
            const int v = -dtz_full(pos, ok);
            const bool mate = v == 1 && mated(pos);
            pos.undo_move(m);
            if (!ok) return 0;
            if (mate)
                best = 1;
            else if (v > 0 && v + 1 < best)
                best = v + 1;
        }
        return best;
    }
    int best = -1;
    for (const ScoredMove* it = list; it != end; ++it) {
        const Move m = it->move;
        if (!pos.do_move(m)) continue;
        int v;
        if (pos.halfmove_clock() == 0)
            v = wdl == -2 ? -1 : settle(pos, 1, 2, ok, nullptr) == 2 ? 0 : -101;
        else
            v = -dtz_full(pos, ok) - 1;
        pos.undo_move(m);
        if (!ok) return 0;
        best = std::min(best, v);
    }
    return best;
}

int dtz_full(Position& pos, bool& ok) {
    int v = dtz_no_ep(pos, ok);
    if (!ok || pos.ep_square() == SQUARE_NONE) return v;
    bool only = false;
    const int ep = en_passant(pos, ok, only);
    if (!ok) return 0;
    if (ep == -3) return v;
    const int e = dtz_before_zeroing(ep);
    if (v < -100) {
        if (e >= 0) v = e;
    } else if (v < 0) {
        if (e >= 0 || e < -100) v = e;
    } else if (v > 100) {
        if (e > 0) v = e;
    } else if (v > 0) {
        if (e == 1) v = e;
    } else if (e >= 0 || only)
        v = e;
    return v;
}

} // namespace

int init(const std::string& paths) {
    static std::once_flag built;
    std::call_once(built, init_index);
    for (const std::unique_ptr<Table>& t : tables_) {
        t->wdl.close();
        t->dtz.close();
    }
    tables_.clear();
    std::fill(std::begin(slots_), std::end(slots_), Slot{});
    max_men_ = 0;
    if (paths.empty() || paths == "<empty>") return 0;
#ifdef _WIN32
    constexpr char SEPARATOR = ';';
#else
    constexpr char SEPARATOR = ':';
#endif
    int found = 0;
    for (size_t at = 0; at <= paths.size();) {
        size_t end = paths.find(SEPARATOR, at);
        if (end == std::string::npos) end = paths.size();
        const std::string dir = paths.substr(at, end - at);
        at = end + 1;
        if (dir.empty()) continue;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec);
        for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            const std::filesystem::path& path = it->path();
            const std::string ext = path.extension().string();
            if (ext != ".rtbw" && ext != ".rtbz") continue;
            uint32_t key = 0;
            int men = 0;
            if (!parse_stem(path.stem().string(), key, men)) continue;
            Table* t = find(key);
            if (!t) {
                tables_.push_back(std::make_unique<Table>());
                t = tables_.back().get();
                t->key = key;
                t->men = men;
                t->symmetric = key == swap_colours(key);
                const int white_pawns = int(key & 7), black_pawns = int(key >> 15 & 7);
                t->pawns = white_pawns + black_pawns > 0;
                if (t->pawns) {
                    t->lead = !white_pawns ? black_pawns : !black_pawns ? white_pawns
                                                                        : std::min(white_pawns, black_pawns);
                    t->other = white_pawns + black_pawns - t->lead;
                } else {
                    int alone = 2;   // the kings
                    for (int s = 0; s < 10; ++s) alone += (key >> (3 * s) & 7) == 1;
                    t->lead = alone >= 3 ? 3 : 2;
                }
                insert(key, t);
                insert(swap_colours(key), t);
            }
            std::string& file = ext == ".rtbw" ? t->wdl_path : t->dtz_path;
            if (file.empty()) {
                file = path.string();
                ++found;
            }
        }
    }
    for (const std::unique_ptr<Table>& t : tables_)
        if (!t->wdl_path.empty()) max_men_ = std::max(max_men_, t->men);
    return found;
}

int max_men() { return max_men_; }

int probe_wdl(Position& pos, bool& ok) {
    ok = true;
    return wdl_full(pos, ok);
}

int probe_dtz(Position& pos, bool& ok) {
    ok = true;
    return dtz_full(pos, ok);
}

} // namespace tb

} // namespace luminex
