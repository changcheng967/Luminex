#include "luminex.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace luminex {

// The GUI's word to end the search. The UCI reader sets it with `stop`, and
// only hold_reply() reads it: a ponder or infinite reply ready early waits for
// the GUI, not for the search's own limit.
std::atomic<bool> g_stop_requested{false};

// Thread-local: shared, these counters would bounce one cache line across every
// core on every node. Node counting uses the `nodes` atomic instead.
thread_local SearchStats g_stats;

// Search globals
static SearchBudget budget;   // this search's "go" (search() takes a copy)
SearchParams params;
std::atomic<uint64_t> nodes;
std::atomic<bool> stop;
int root_depth;
// The depth of the root iteration this thread is searching (root_iteration sets it)
static thread_local int iter_depth = 1;
// The root's static eval sits in stack[0], the root's entry, so the improving and worsening tests of plies 0 to 3
// can reach back to it. False when the root is in check.
static thread_local bool root_eval_known = false;
// The deepest ply any node of this thread's current root iteration reached, printed as seldepth
static thread_local int sel_depth = 0;
Value root_score;

// Lazy SMP thread management
int num_threads = 1;

// Pondering support
std::atomic<bool> ponder_mode{false};
std::atomic<bool> ponderhit_received{false};

namespace {

// Parts that can be taken out (KO_NAME=1 in the environment), to hold this branch against Stockfish 19's search without
// the same ones. Only for measuring
struct KnockOuts {
    static bool on(const char* name) { return std::getenv(name) != nullptr; }
    const bool sing = on("KO_SING"), corr = on("KO_CORR"), hist_prune = on("KO_HISTPRUNE"), stat_score = on("KO_STATSCORE"),
               deeper = on("KO_DEEPER"), threat = on("KO_THREAT"), qsee = on("KO_QSEE"), all_node = on("KO_ALLNODE"),
               small_pc = on("KO_SMALLPC"), tt_eval = on("KO_TTEVAL"), eval_diff = on("KO_EVALDIFF"), qs_mc = on("KO_QSMC"),
               qs_fut = on("KO_QSFUT"), step19 = on("KO_STEP19"), corr_use = on("KO_CORRUSE"),
               sing_ext2 = on("KO_SINGEXT2"), neg_ext = on("KO_NEGEXT"), sing_pv = on("KO_SINGPV");
};
const KnockOuts ko;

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
// its best outcome (tb_root_count of them in tb_root_moves, -1: every move)
int tb_cardinality = 0;
Move tb_root_moves[MAX_MOVES];
int tb_root_count = -1;
std::atomic<uint64_t> tb_hits{0};   // the probes that found their position, every thread's (UCI "tbhits")
// A root the DTZ tables ranked has its value from them: the info line shows it
// in place of any score but a mate (the search inside probes nothing)
bool tb_root_shown = false;
Value tb_root_value = VALUE_DRAW;

// The root moves the tables keep, moved to the front. Returns the new end
ScoredMove* tb_filter(ScoredMove* moves, ScoredMove* end) {
    if (tb_root_count < 0) return end;
    return std::stable_partition(moves, end, [](const ScoredMove& sm) {
        return std::find(tb_root_moves, tb_root_moves + tb_root_count, sm.move) != tb_root_moves + tb_root_count;
    });
}

// The root moves "go searchmoves" names, in generation order. Returns the new
// end (every move when it names none)
ScoredMove* searchmoves_filter(ScoredMove* moves, ScoredMove* end) {
    const std::vector<Move>& allowed = budget.search_moves;
    if (allowed.empty()) return end;
    return std::remove_if(moves, end, [&](const ScoredMove& sm) {
        return std::find(allowed.begin(), allowed.end(), sm.move) == allowed.end();
    });
}

// The moves an iteration searches at the root: the legal moves "go
// searchmoves" allows, and of those the ones the endgame tables keep (they rank
// the allowed moves only). The main thread and every helper take them from here.
ScoredMove* generate_root_moves(const Position& pos, ScoredMove* moves) {
    return tb_filter(moves, searchmoves_filter(moves, generate<MOVES_LEGAL>(pos, moves)));
}

constexpr int TB_SURE = 1 << 18;   // the rank of a sure win

// Ranks the root moves with the endgame tables (Stockfish's root probe) and
// keeps the best in tb_root_moves. By DTZ, every win that zeroes within the
// 50-move counter ranks alike, a win that may not (or after a repetition since
// the last zeroing move) by its distance, and losses alike unless the counter
// may save them. Without DTZ the WDL values rank. Returns 2 if DTZ ranked, 1 if
// WDL did, 0 if neither could, and sets best to the best rank. Only the moves
// "go searchmoves" allows are ranked.
int tb_rank_root(Position& pos, int& best) {
    ScoredMove list[MAX_MOVES];
    const int n = int(searchmoves_filter(list, generate<MOVES_LEGAL>(pos, list)) - list);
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

// The histories' gravity: an entry moves by the step less its own share of it,
// so it stays within HISTORY_MAX of zero however often it learns.
constexpr int HISTORY_MAX = 16368;
inline void history_step(int16_t& entry, int step) {
    step = std::clamp(step, -HISTORY_MAX, HISTORY_MAX);
    entry += step - entry * std::abs(step) / HISTORY_MAX;
}

// Per-thread search state for lazy SMP
constexpr int MAX_PLY_PLUS_6 = MAX_PLY + 6;

// Correction history (from Stash): each table learns the eval errors tied to one
// aspect of the position. The errors are side-to-move relative, so each table
// keeps one half per side to move, or opposite errors would cancel in one entry.
constexpr int CORRHIST_SIZE = 16384;
constexpr int CORRHIST_GRAIN = 256;       // Internal scaling: stored = actual * GRAIN
constexpr int CORRHIST_MAX = 256 * 32;    // +-32 cp per table after dividing by GRAIN
constexpr int CORRHIST_WEIGHT_SCALE = 256;

struct CorrHistTable {
    int16_t data[2][CORRHIST_SIZE];  // [side to move][key]
};

constexpr int REPLY_ROWS = 4 * 12 * 64;   // the earlier moves told apart: their kind (note_move), piece and destination
constexpr int PAWN_ROWS = 8192;           // the pawn structures told apart, by the low bits of their key
constexpr int PAIR_ROWS = 12 * 64;        // the first moves of a pair told apart, by their piece and destination
using PieceToHistory = int16_t[12][64];   // a history by the piece that moves and its destination

// Sets every entry of a history table
template <class Table>
inline void fill_history(Table& table, int value) {
    if constexpr (std::is_array_v<Table>)
        for (auto& part : table) fill_history(part, value);
    else
        table = int16_t(value);
}

// The key's low bits choose the slot and its high half tells the position, as in
// the TT, so an entry is 8 bytes and the cache half a megabyte.
struct EvalCacheEntry {
    uint32_t check;
    int32_t value;
};
constexpr int EVAL_CACHE_SIZE = 65536;

constexpr int LINE_MOVES = 63;   // the most moves of a best line, from the root's on

struct SearchWorker {
    Stack stack[MAX_PLY_PLUS_6];
    // 16 bits suffice (history_step). The main history is indexed by the side
    // to move and the move's from and to squares: the reply tables and the
    // pawn history already index the moving piece and its destination, and
    // this table adds where the move starts.
    int16_t history[2][64][64] = {};
    int16_t capture_history[12][64][2][7] = {};   // CaptureEntries finds its entries
    // Per worker, not shared: these are written on every beta cutoff. They
    // stand on large pages, since each node reads rows far apart in them.
    LargeArray<ReplyRows> replies;            // 4.5 MiB
    LargeArray<PieceToHistory> pawn_history;  // 12 MiB
    int16_t low_ply_history[4][12][64] = {};  // Plies 1-3 history (index 0 unused)
    // Per worker: shared, these 384 KiB (six 64 KiB tables) would be written six
    // times per node by every thread.
    CorrHistTable corrhist_pawn = {};
    CorrHistTable corrhist_nonpawn[2] = {};  // Per color
    CorrHistTable corrhist_minor = {};
    CorrHistTable corrhist_major = {};
    CorrHistTable corrhist_kingpawns = {};   // King safety: pawn structure + king squares
    // By pairs of moves (pair_correction): a row for each move of the side to move, by its piece and destination, and
    // in it the opponent's answers
    LargeArray<PieceToHistory> corrhist_pairs;   // 1.13 MiB
    // Per worker: shared, every miss write would bounce cache lines across
    // threads, and the TT already shares evals between threads. It keeps its
    // entries from one search to the next (clear_search_history clears it).
    EvalCacheEntry eval_cache[EVAL_CACHE_SIZE] = {};
    // Ply below which null moves are banned while a null-move verification
    // search is running (0 = no ban)
    int nmp_disabled_ply = 0;
    // The best line from the root on and from the node of each ply on (keep_line), and the root's of the last finished
    // iteration, which the next one follows (Stack::on_line). MOVE_NONE ends a line
    Move best_line[LINE_MOVES][LINE_MOVES + 1] = {};
    Move followed_line[LINE_MOVES + 1] = {};

    SearchWorker() {
        replies.reset(REPLY_ROWS);
        pawn_history.reset(PAWN_ROWS);
        corrhist_pairs.reset(PAIR_ROWS);
        start_histories();
    }

    // The histories of a new game. They start below 0, so that a move nobody has tried stands below one that proved
    // average. Known from Stockfish. The low-ply history starts again at every search (begin_worker_search)
    void start_histories() {
        fill_history(history, START_MAIN);
        fill_history(capture_history, START_CAPTURE);
        for (int i = 0; i < REPLY_ROWS; ++i) {
            fill_history(replies[i].one_ply, START_REPLY);
            fill_history(replies[i].two_ply, START_REPLY);
        }
        for (int i = 0; i < PAWN_ROWS; ++i) fill_history(pawn_history[i], START_PAWNS);
    }
};

// A worker, kept until the program ends. Its own tables are a little under a megabyte, read at random by every node, so
// they stand together on one large page and share its translation
static_assert(sizeof(SearchWorker) <= LARGE_PAGE);
static SearchWorker* new_worker() { return new (large_alloc(sizeof(SearchWorker))) SearchWorker(); }

static thread_local SearchWorker* worker = nullptr;

// Persistent main worker that keeps history alive across searches within a game
static SearchWorker* main_search_worker = nullptr;

// Lazy SMP helper threads, helper i on helper_threads[i - 1]. They wait for the
// next search like the main one (SearchThread, thread.h)
static std::vector<std::unique_ptr<SearchThread>> helper_threads;
static std::atomic<bool> helpers_running{false};
// Helper workers persist across searches like the main worker, indexed by
// thread id (0 unused): a helper keeps its histories and corrections from one
// move to the next instead of starting every search with empty tables.
static std::vector<SearchWorker*> helper_workers;
// The depth the main thread's iteration is searching. A helper never starts an
// iteration below it: that work is in the hash table already.
static std::atomic<int> main_depth{0};



// Prefetches the child's eval-cache entry, called right after do_move: a node
// whose hash entry holds no eval probes this cache next. (do_move cannot
// call it: the tools link the position without the search.)
inline void prefetch_eval_cache(uint64_t key) {
    __builtin_prefetch(&worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)], 0, 3);
}

// The uncorrected eval from the thread's cache, or computed and kept there.
// tactical is the HCE's qsearch mode. The network gives both modes one value,
// and where the HCE evaluates (no network, or UseNNUE off) their entries take
// different checks. Every check is odd, so a slot never written, which holds 0,
// matches no position.
inline Value cached_evaluate(const Position& pos, bool tactical, StatCount& hits, StatCount& misses) {
    const uint64_t key = pos.key();
    EvalCacheEntry& e = worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)];
    const uint32_t check = (uint32_t(key >> 32) ^ (tactical && !nnue::enabled() ? 0x9E3779B9u : 0u)) | 1u;
    if (e.check == check) {
        hits++;
    } else {
        misses++;
        e.value = int32_t(evaluate(pos, tactical));
        e.check = check;
    }
    return Value(e.value);
}

inline int16_t corrhist_score(const CorrHistTable& table, Color stm, uint64_t key) {
    return table.data[stm][uint32_t(key) & (CORRHIST_SIZE - 1)] / CORRHIST_GRAIN;
}

// The pawn table's key takes a constant while a queen is on the board, so the error of a pawn structure with queens
// shares no entry with its error without them. Known from Stockfish (mstembera, 2026)
inline uint64_t pawn_correction_key(const Position& pos) {
    return pos.pawn_key() ^ (pos.pieces(QUEEN) ? 0xD6E8FEB86659FD93ULL : 0);
}

inline uint64_t kingpawns_key(const Position& pos) {
    return pos.pawn_key()
         ^ (uint64_t(pos.king_sq(WHITE)) * 0x9E3779B97F4A7C15ULL)
         ^ (uint64_t(pos.king_sq(BLACK)) * 0x58DEDDC021B79D2AULL);
}

// What the pair of the opponent's last move and our move `back` plies before the node of ss has taught, at 2 the move
// it answered and at 4 the one before. Null where either is missing or a pass. The tables above key on where the
// pieces stand, and this one on how the position arose. Known from Stockfish (Omer Faruk Tutkun, 2024) and shared by
// most strong engines since
inline int16_t* pair_correction(SearchWorker* w, const Stack* ss, int back) {
    if (ss->ply < back - 1) return nullptr;   // the root's entry stands at ply -1
    const Stack* const theirs = ss - 1;
    const Stack* const ours = ss - back;
    if (theirs->moved_piece == NO_PIECE || ours->moved_piece == NO_PIECE) return nullptr;
    return &w->corrhist_pairs[int(ours->moved_piece) * 64 + int(ours->current_move.to())]
                             [int(theirs->moved_piece)][int(theirs->current_move.to())];
}

// What all of them say of the node of ss together. At the root no move came before, so there is no pair
inline int get_total_correction(const Position& pos, const Stack* ss) {
    if (ko.corr) return 0;
    SearchWorker* w = worker;
    const Color stm = pos.side_to_move();
    int sum = corrhist_score(w->corrhist_pawn, stm, pawn_correction_key(pos))
            + corrhist_score(w->corrhist_nonpawn[0], stm, pos.nonpawn_key(WHITE))
            + corrhist_score(w->corrhist_nonpawn[1], stm, pos.nonpawn_key(BLACK))
            + corrhist_score(w->corrhist_minor, stm, pos.minor_key())
            + corrhist_score(w->corrhist_major, stm, pos.major_key())
            + corrhist_score(w->corrhist_kingpawns, stm, kingpawns_key(pos));
    if (const int16_t* entry = pair_correction(w, ss, 2)) sum += *entry / CORRHIST_GRAIN;
    if (const int16_t* entry = pair_correction(w, ss, 4)) sum += *entry / CORRHIST_GRAIN;
    return sum;
}

// `error` is the search value less the corrected eval. Each entry moves by
// weight/256 of it (stochastic least squares on the sum of them all), and the
// pair four plies back by half of that. Together they move 7.5 x weight/256 of
// the miss a step, which must stay below the whole miss: a CorrWeightMax past
// about 34 overshoots. Each entry is clamped to 32 cp.
static_assert(CORRHIST_GRAIN == CORRHIST_WEIGHT_SCALE,
              "the step below is error x weight in grain units only when the two scales are equal");
inline void correction_step(int16_t& entry, int32_t weight, int32_t error) {
    const int32_t step = error * weight;   // error x GRAIN x weight / WEIGHT_SCALE, in grain units
    entry = (int16_t)std::clamp((int32_t)entry + step, -CORRHIST_MAX, CORRHIST_MAX);
}
inline void corrhist_update(CorrHistTable& table, Color stm, uint64_t key, int32_t weight, int32_t error) {
    correction_step(table.data[stm][uint32_t(key) & (CORRHIST_SIZE - 1)], weight, error);
}

inline void update_all_corrections(const Position& pos, const Stack* ss, int depth, int error) {
    SearchWorker* w = worker;
    const Color stm = pos.side_to_move();
    const int32_t weight = std::min(SPSAParams::get().corr_weight_max, depth + 1);
    corrhist_update(w->corrhist_pawn, stm, pawn_correction_key(pos), weight, error);
    corrhist_update(w->corrhist_nonpawn[0], stm, pos.nonpawn_key(WHITE), weight, error);
    corrhist_update(w->corrhist_nonpawn[1], stm, pos.nonpawn_key(BLACK), weight, error);
    corrhist_update(w->corrhist_minor, stm, pos.minor_key(), weight, error);
    corrhist_update(w->corrhist_major, stm, pos.major_key(), weight, error);
    corrhist_update(w->corrhist_kingpawns, stm, kingpawns_key(pos), weight, error);
    if (int16_t* entry = pair_correction(w, ss, 2)) correction_step(*entry, weight, error);
    if (int16_t* entry = pair_correction(w, ss, 4)) correction_step(*entry, weight / 2, error);
}

// Correction size probe (a build with -DLUMINEX_STATS_BUILD, run with NNUE_CORR_STATS=1): samples the correction
// applied at qsearch stand-pat. Printed by the main worker, so main-thread samples only.
static thread_local long long corr_buckets[6] = {};
static inline void corr_sample([[maybe_unused]] int c) {
#ifdef LUMINEX_STATS_BUILD
    static thread_local long long samples = 0;
    if (++samples & 63) return;
    const int a = c < 0 ? -c : c;
    corr_buckets[a < 16 ? 0 : a < 32 ? 1 : a < 64 ? 2 : a < 128 ? 3 : a < 200 ? 4 : 5]++;
#endif
}

// Thread-local node counter to avoid atomic overhead on every node
static thread_local uint64_t local_nodes = 0;
static thread_local uint64_t last_reported_nodes = 0;

// A COUNT, not to be committed: every singular test by depth (6 to 7, 8 to 9, 10 to 12, 13 to 16, from 17 on) and by what
// came of it (0 nothing, 1 to 3 plies, 4 multi-cut, 5 fewer plies above beta, 6 fewer at a cut node), its nodes, and the
// search of the hash move after it: nodes, raised alpha, cut. Printed at the end to stderr
struct SingCount {
    unsigned long long n[5][7] = {}, vnodes[5][7] = {}, ttn[5][7] = {}, ttnodes[5][7] = {}, raised[5][7] = {}, cut[5][7] = {};
    ~SingCount() {
        for (int b = 0; b < 5; ++b)
            for (int o = 0; o < 7; ++o)
                if (n[b][o])
                    std::fprintf(stderr, "SING %d %d %llu %llu %llu %llu %llu %llu\n", b, o, n[b][o], vnodes[b][o], ttn[b][o],
                                 ttnodes[b][o], raised[b][o], cut[b][o]);
    }
};
static SingCount sing_count;
static int sing_band(int d) { return d <= 7 ? 0 : d <= 9 ? 1 : d <= 12 ? 2 : d <= 16 ? 3 : 4; }

static constexpr int LMR_PLY = 1024;   // a ply in the units of the reductions
// The logarithms of the depth and of a move's rank, whose product the rank
// reduction starts from (the chessprogramming wiki's late move reductions)
static const std::array<int, 256> log_table = [] {
    std::array<int, 256> t{};
    for (int i = 1; i < 256; ++i)
        t[i] = int(RANK_LOG / 100.0 * std::log(double(i)));
    return t;
}();

// The main history entry of a move by piece pc
inline int16_t& main_history(SearchWorker* w, Piece pc, Move m) {
    return w->history[int(color_of_piece(pc))][int(m.from())][int(m.to())];
}

// The capture history entries of a node's captures, each told by the piece that takes, its destination, the piece it
// takes and whether the opponent attacks that square, so that what takes there can be taken back. A square is looked at
// when a capture on it is first asked for, and the position must be the node's own then. The split by the guarded
// square is known from Stockfish (mstembera, 2026)
struct CaptureEntries {
    SearchWorker* const w;
    const Position& pos;
    Bitboard seen = 0, guarded = 0;   // the squares looked at, and those of them the opponent attacks

    // The entry of m, null where it takes nothing
    int16_t* operator()(Move m) {
        if (!m.is_capture()) return nullptr;
        const Bitboard to = square_bb(m.to());
        if (!(seen & to)) {
            seen |= to;
            if (pos.attackers_to(m.to()) & pos.pieces(Color(pos.side_to_move() ^ 1))) guarded |= to;
        }
        const PieceType victim = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
        return &w->capture_history[int(pos.piece_on(m.from()))][int(m.to())][(guarded & to) != 0][int(victim)];
    }
};

// The reply rows of a stack entry that holds no move or a pass: zeros, read as any others are and never written
alignas(64) static ReplyRows no_replies{};

// Notes the move m by piece pc in the entry of the node about to make it, where the nodes below look for it. Its reply
// rows are found here, once for all their readers. The replies to a move that answered a check, and to one that
// captured or promoted, have rows apart from the others'. Known from Stockfish (VoyagerOne, 2019). capture_entry is the
// move's in the capture history, null where it takes nothing
inline void note_move(SearchWorker* w, Stack* ss, bool in_check, Move m, Piece pc, int16_t* capture_entry) {
    const int kind = (in_check ? 2 : 0) + (m.is_capture() || m.is_promotion() ? 1 : 0);
    ss->current_move = m;
    ss->moved_piece = pc;
    ss->capture_entry = capture_entry;
    ss->replies = &w->replies[(kind * 12 + int(pc)) * 64 + int(m.to())];
}

// The move m has beaten alpha at the node of ss, so the best line from there on is m and the best line of the node it
// led to. The root's entry stands at ply -1, so its line is the first row. No line goes further than LINE_MOVES moves
// from the root, so each row has room for what stands below it
inline void keep_line(SearchWorker* w, const Stack* ss, Move m) {
    const int row = ss->ply + 1;
    if (row >= LINE_MOVES) return;
    Move* line = w->best_line[row];
    *line++ = m;
    if (row + 1 < LINE_MOVES)
        for (const Move* below = w->best_line[row + 1]; *below != MOVE_NONE; ++below) *line++ = *below;
    *line = MOVE_NONE;
}

// What is known of the moves after the one made `back` plies before the node of ss, zeros where there was none
inline ReplyRows& replies_to(const Stack* ss, int back) {
    return ss->ply >= back - 1 ? *(ss - back)->replies : no_replies;   // the root's entry stands at ply -1
}

// The pawn history's row for the pawn structure on the board. Known from Stockfish (Michael Chaly, 2023)
inline PieceToHistory& pawn_history_row(SearchWorker* w, const Position& pos) {
    return w->pawn_history[uint32_t(pos.pawn_key()) & (PAWN_ROWS - 1)];
}

// The rows that say what is known of a node's quiet moves, found once for all of them: the main history's by the
// squares a move leaves and enters, and those of the replies to the opponent's last move and of the moves after our own
// last one, by the type of the piece that moves and its destination
struct QuietRows {
    const int16_t (*main)[64];
    const int16_t (*one_ply)[64];
    const int16_t (*two_ply)[64];
    QuietRows(const SearchWorker* w, const Stack* ss, Color us)
        : main(w->history[int(us)]), one_ply(replies_to(ss, 1).one_ply), two_ply(replies_to(ss, 2).two_ply) {}
};
struct QuietHistory {
    int main = 0, one_ply = 0, two_ply = 0;
};
inline QuietHistory quiet_history(const QuietRows& rows, PieceType pt, Move m) {
    const int to = int(m.to());
    return {rows.main[int(m.from())][to], rows.one_ply[pt][to], rows.two_ply[pt][to]};
}

// Their sum as the order of the quiet moves weighs it, the reply tables about twice (Stockfish's shape)
inline int combined_history(const QuietHistory& h) {
    return h.main + h.one_ply * ORDER_ONE_PLY / 100 + h.two_ply * ORDER_TWO_PLY / 100;
}

// The order of a quiet move in check, in the main search and in qsearch alike: the main history and the replies to the
// check alone. Known from Stockfish
inline int evasion_history(const QuietRows& rows, PieceType pt, Move m) {
    return rows.main[int(m.from())][int(m.to())] + rows.one_ply[pt][int(m.to())] * ORDER_EVASION / 100;
}

// Loads ahead what a node's quiet moves read of one row, two cache lines for each of the side to move's six pieces
inline void prefetch_row(const int16_t (*row)[64]) {
    for (int pt = PAWN; pt <= KING; ++pt) {
        __builtin_prefetch(&row[pt][0]);
        __builtin_prefetch(&row[pt][32]);
    }
}

// The reply tables learn a quiet move by piece pc played at the node of ss. The moves made three, four and six plies
// before it learn too, by their parts of the two-ply step, but not where the node was in check. The move three plies
// back is the other side's, as the last one is, so its rows are the one-ply ones. Known from Stockfish: loco-loco (four
// plies, 2016) and Michael Chaly (six in 2019 and three in 2023)
inline void teach_replies(const Stack* ss, bool in_check, Piece pc, Move m, int one_ply_step, int two_ply_step) {
    const int pt = piece_type_of(pc), to = int(m.to());
    if (ReplyRows& r = replies_to(ss, 1); &r != &no_replies) history_step(r.one_ply[pt][to], one_ply_step);
    if (ReplyRows& r = replies_to(ss, 2); &r != &no_replies) history_step(r.two_ply[pt][to], two_ply_step);
    if (in_check) return;
    if (ReplyRows& r = replies_to(ss, 3); &r != &no_replies)
        history_step(r.one_ply[pt][to], two_ply_step * REPLY_THREE_PLY / REPLY_PARTS);
    if (ReplyRows& r = replies_to(ss, 4); &r != &no_replies)
        history_step(r.two_ply[pt][to], two_ply_step * REPLY_FOUR_PLY / REPLY_PARTS);
    if (ReplyRows& r = replies_to(ss, 6); &r != &no_replies)
        history_step(r.two_ply[pt][to], two_ply_step * REPLY_SIX_PLY / REPLY_PARTS);
}

// The main history and the reply tables learn it, each by its own step. The one-ply table adds a fixed part, whatever
// the step, so every quiet move that leads to a failing node gains a little as a reply. Known from Stockfish
inline void teach_quiet(SearchWorker* w, const Stack* ss, bool in_check, Piece pc, Move m, int main_step,
                        int one_ply_step, int two_ply_step) {
    history_step(main_history(w, pc, m), main_step);
    teach_replies(ss, in_check, pc, m, one_ply_step + REPLY_FIXED, two_ply_step);
}

// The opponent's last move, when it was quiet, is refuted at the node of ss although its own node turned to it early.
// It loses these steps in its side's reply tables. Known from Stockfish (Joost VandeVondele, 2019, and Michael Chaly,
// 2020), and Reckless and Obsidian share it
inline void teach_refuted(const Stack* ss, int one_ply_step, int two_ply_step) {
    const Move m = (ss - 1)->current_move;
    const Piece pc = (ss - 1)->moved_piece;
    if (pc != NO_PIECE && !m.is_capture() && !m.is_promotion())
        teach_replies(ss - 1, (ss - 1)->forced_ply_count > 0, pc, m, -one_ply_step, -two_ply_step);
}

// A quiet move searched at the node of ss was the right one there (steps above 0 as a rule), or failed (below 0): the
// pawn history's row of the node and near the root the low-ply history learn it beside those tables
inline void teach_searched(SearchWorker* w, const Stack* ss, PieceToHistory& pawn_row, bool in_check, Piece pc, Move m,
                           int main_step, int one_ply_step, int two_ply_step) {
    main_step = std::clamp(main_step, -HISTORY_MAX, HISTORY_MAX);   // before the pawn history takes its share
    teach_quiet(w, ss, in_check, pc, m, main_step, one_ply_step, two_ply_step);
    history_step(pawn_row[int(pc)][int(m.to())], main_step * (main_step > 0 ? BONUS_PAWNS : PENALTY_PAWNS) / 1000);
    if (ss->ply >= 1 && ss->ply <= 3) history_step(w->low_ply_history[ss->ply][int(pc)][int(m.to())], main_step);
}

inline Value eval_cached(const Position& pos, const Stack* ss) {
    // Known endgames are taken as they are: no cache, and no correction, whose
    // hashed keys would add position-dependent noise to the mating gradient
    Value known;
    if (known_endgame(pos, known)) return known;

    const Value eval = cached_evaluate(pos, false, g_stats.eval_cache_hits_main, g_stats.eval_cache_misses_main);
    return Value(eval + std::clamp(get_total_correction(pos, ss), -200, 200));
}

// The eval cache's value without the correction: the TT keeps the
// uncorrected eval, and every read adds the current correction
inline Value eval_cached_raw(const Position& pos) {
    return cached_evaluate(pos, false, g_stats.eval_cache_hits_main, g_stats.eval_cache_misses_main);
}

// The root's static eval, built as search_worker's prologue builds any node's (the cached evaluation plus the
// clamped correction, then the draw-clock damping, a known endgame as it is), written into the root's entry
static void set_root_eval(const Position& pos, Stack* root) {
    root_eval_known = !pos.is_check();
    if (!root_eval_known) return;
    Value known;
    if (known_endgame(pos, known)) {
        root->static_eval = known;
        return;
    }
    const Value base = Value(eval_cached_raw(pos) + std::clamp(get_total_correction(pos, root), -200, 200));
    root->static_eval = pos.halfmove_clock() > 0 ? Value(base * (200 - pos.halfmove_clock()) / 200) : base;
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
// draw at -contempt/2 for it, wherever the draw is found. Set by search()
// before any helper thread starts.
static std::atomic<int> root_side{WHITE};

// Set when the first iteration has finished: until then a clock limit does not
// stop the search, so the move played is always one the search has scored.
static std::atomic<bool> depth1_done{false};
// INVARIANT: both are written once per search, before the helper threads are
// created, which makes them safe to read without atomics. Keep the assignment
// above the thread spawn (see search(): "Time management").
static int ideal_time = 0;  // Ideal time to use for this search
static int max_time = 0;    // Maximum time to use

// Value-weighted horizon for the controls without a per-move increment to
// pace the late game (TimeZeroInc, TimeMovesToGo): the expected number of own
// moves still to be played from own move m through own move last (0 = to the
// end of the game), each weighted by what thinking time is worth there
// relative to move m. Value of time: tempered phase values, linear between the
// phase midpoints. Survival: the game ends after own move k with probability
// 3.2% scaled by (k-20)/50 clamped to [0, 1], fitted to game lengths. last is
// 64-bit, since a movestogo near the int range puts its block's last move past it.
static double value_horizon(int m, int64_t last) {
    static constexpr double AT[] = {8, 23, 40, 65, 100};
    static constexpr double BV[] = {1.25, 1.55, 0.80, 0.60, 0.60};
    auto value = [](int64_t k) {
        if (k <= AT[0]) return BV[0];
        for (int i = 1; i < 5; ++i)
            if (k <= AT[i])
                return BV[i - 1] + (BV[i] - BV[i - 1]) * (k - AT[i - 1]) / (AT[i] - AT[i - 1]);
        return BV[4];
    };
    m = std::max(1, m);
    const int64_t end = last > 0 ? last : int64_t(m) + 400;
    double h = 0.0, survive = 1.0, vm = value(m);
    for (int64_t j = m; j <= end && survive > 1e-4; ++j) {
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
// thinking (the GUI's or the server's round trip). A sample is the previous own
// move's clock plus its increment, less this move's clock, less the previous
// search's own time. It needs two consecutive own moves of one game, both on the
// clock. A ponder search's own time starts at the ponderhit, and a missed ponder
// records nothing. Samples are held to [0, LAG_SAMPLE_CAP_MS] and averaged with
// weight 1/8 on the newest, so one bad sample moves the estimate 50 ms at most.
static constexpr int LAG_SAMPLE_CAP_MS = 400;
static struct {
    int time_left = 0, inc = 0, ply = -1, think_ms = 0;
    bool timed = false;
} prev_clock;
// This search's clock, committed to prev_clock by finish_clock() if its move is
// played. A ponder search keeps its sample here until the ponderhit
static struct {
    int time_left = 0, inc = 0, ply = -1;
    int64_t sample = 0;   // 64-bit: a clock near the int range plus its increment passes that range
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

static void add_lag_sample(int64_t sample) {
    lag_ms += (std::clamp<int64_t>(sample, 0, LAG_SAMPLE_CAP_MS) - lag_ms) / 8.0;
    ++lag_samples;
}

// At the start of a search: the previous own move's sample when there is one
// (a ponder search takes it at the ponderhit), and this search's clock.
static void note_clock(const Position& pos, const SearchBudget& request) {
    const bool timed = request.on_clock();
    const int time_left = std::max(0, request.clock_ms);
    const int inc = std::max(0, request.increment_ms);
    const bool has_sample = timed && prev_clock.timed && pos.game_ply() == prev_clock.ply + 2;
    const int64_t sample = has_sample
        ? int64_t(prev_clock.time_left) + prev_clock.inc - time_left - prev_clock.think_ms : 0;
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


// Whether the search must stop: `stop` already set (by a limit or the UCI
// reader), or a limit reached now, which sets it
bool check_time() {
    if (stop.load(std::memory_order_relaxed)) {
        return true;
    }

    // A node limit, like a clock, lets depth 1 finish: `go nodes 1` would
    // otherwise play the first legal move, never searched
    if (budget.max_nodes && nodes >= budget.max_nodes && depth1_done.load(std::memory_order_relaxed)) {
        stop = true;
        return true;
    }

    // No limit stops a ponder search. The main thread takes the ponderhit
    // (helpers stay in ponder mode until its release store), which starts the
    // own clock. The stop rule then counts pondering as thinking time: an
    // iteration it would not have started (begun past the limit, or a forced
    // reply) is dropped and the last finished iteration's move is played.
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
        // Hard limit on the own clock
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

// Whether a pseudo-legal move gives check: direct, discovered (en passant too), by the castling rook, or as the
// promoted piece, worked out on the board after the move. CheckSquares below answers for most moves at once.
static bool move_gives_check(const Position& pos, Move m) {
    Color us = pos.side_to_move();
    Color them = Color(us ^ 1);
    Square opp_ksq = pos.king_sq(them);
    Bitboard occ = pos.pieces();
    Square from = m.from();
    Square to = m.to();

    // Occupancy after the move
    Bitboard occ_after = (occ ^ square_bb(from)) | square_bb(to);
    if (m.is_en_passant()) {
        occ_after ^= square_bb(Square(to - (us == WHITE ? 8 : -8)));
    }
    if (m.is_castling()) {
        // The rook moves too, so approximate by removing both and adding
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
    // type, and castling is handled separately below via the rook square)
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
}

// Check seen from the enemy king's square, one look at the board for every move of a node: the squares from which
// each kind of piece attacks the king, and our pieces that alone stand between one of our sliders and the king, which
// may uncover a check by moving. Stockfish keeps the same sets in its position's state.
struct CheckSquares {
    Bitboard from[KING + 1];
    Bitboard blockers = 0;

    explicit CheckSquares(const Position& pos) {
        const Color us = pos.side_to_move(), them = Color(us ^ 1);
        const Square ksq = pos.king_sq(them);
        const Bitboard occ = pos.pieces();
        from[PAWN] = pawn_attacks_bb(them, ksq);
        from[KNIGHT] = knight_attacks_bb(ksq);
        from[BISHOP] = bishop_attacks_bb(ksq, occ);
        from[ROOK] = rook_attacks_bb(ksq, occ);
        from[QUEEN] = from[BISHOP] | from[ROOK];
        from[KING] = 0;
        Bitboard snipers = (rook_attacks_bb(ksq) & pos.pieces(us, ROOK, QUEEN))
                         | (bishop_attacks_bb(ksq) & pos.pieces(us, BISHOP, QUEEN));
        while (snipers) {
            const Bitboard b = between_bb(ksq, pop_lsb(snipers)) & occ;
            if (b && !more_than_one(b) && (b & pos.pieces(us))) blockers |= b;
        }
    }

    // move_gives_check, for a move of the node. A piece that already stood on the line it moves along would have the
    // king in check before the move, so its own square never hides a direct check. Promotions, castling and en
    // passant change more of the board, and a blocker may stay on its line: the full test takes those
    bool gives_check(const Position& pos, Move m) const {
        const uint16_t f = m.flags();
        if ((f != MF_QUIET && f != MF_CAPTURE && f != MF_DOUBLE_PAWN) || (blockers & square_bb(m.from())))
            return move_gives_check(pos, m);
        return (from[pos.piece_type_on(m.from())] & square_bb(m.to())) != 0;
    }
};

// The first of the highest-scored moves in [it, end), it < end, as a scan finds it that keeps a move only when it
// beats the best so far. From eight moves up it takes eight scores a step: each lane keeps its best score and that
// move's place, the last step overlaps the one before, and the lanes then meet as 64-bit keys, the score above the
// inverted place, so that of equal scores the earliest wins.
static ScoredMove* best_scored(ScoredMove* it, ScoredMove* end) {
#if defined(__GNUC__) || defined(__clang__)
    static_assert(sizeof(ScoredMove) == 8 && offsetof(ScoredMove, value) == 4, "a score is its move's second half");
    if (const int n = int(end - it); n >= 8) {
        typedef int32_t I32x8 __attribute__((vector_size(32)));
        typedef int64_t I64x4 __attribute__((vector_size(32)));
        typedef int64_t I64x2 __attribute__((vector_size(16)));
        auto scores = [&](int i) {
            I32x8 a, b;
            std::memcpy(&a, it + i, sizeof a);
            std::memcpy(&b, it + i + 4, sizeof b);
            return __builtin_shufflevector(a, b, 1, 3, 9, 11, 5, 7, 13, 15);   // in an order AVX2 has in one shuffle
        };
        const I32x8 place = {0, 1, 4, 5, 2, 3, 6, 7};
        I32x8 best = scores(0), at = place;
        auto step = [&](int i) {
            const I32x8 v = scores(i), better = v > best;
            best = better ? v : best;
            at = better ? place + i : at;
        };
        for (int i = 8; i + 8 <= n; i += 8) step(i);
        if (n % 8) step(n - 8);
        const I32x8 inverted = ~at;
        const I64x4 lo = (I64x4)__builtin_shufflevector(inverted, best, 0, 8, 1, 9, 4, 12, 5, 13);
        const I64x4 hi = (I64x4)__builtin_shufflevector(inverted, best, 2, 10, 3, 11, 6, 14, 7, 15);
        const I64x4 four = lo > hi ? lo : hi;
        const I64x2 a = __builtin_shufflevector(four, four, 0, 1), b = __builtin_shufflevector(four, four, 2, 3);
        const I64x2 two = a > b ? a : b;
        const int64_t key = two[0] > two[1] ? two[0] : two[1];
        return it + int(~uint32_t(key));
    }
#endif
    ScoredMove* best = it;
    for (ScoredMove* jt = it + 1; jt != end; ++jt)
        if (jt->value > best->value) best = jt;
    return best;
}

// A draw's value for the side to move, with one point of noise either way by the count of nodes and the contempt of the
// side the engine plays
static Value draw_value(const Position& pos) {
    const Value noise = (local_nodes & 2) - 1;
    const bool own_side = int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed);
    return VALUE_DRAW + noise - (own_side ? params.contempt / 2 : -params.contempt / 2);
}

// That value where it lies above alpha and the side to move can repeat a position now, else the lowest value
static Value repetition_draw(const Position& pos, Value alpha) {
    if (pos.halfmove_clock() < 3) return -VALUE_INFINITE;
    const Value draw = draw_value(pos);
    return draw > alpha && pos.can_repeat() ? draw : -VALUE_INFINITE;
}

// Quiescence search
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth) {
    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return evaluate(pos, true);
    }
    if (ss->ply > sel_depth) sel_depth = ss->ply;

    // Captures are followed until the exchanges end, as in the chessprogramming
    // wiki's quiescence search, which has no depth limit, and evasions while
    // the checks go on. A hard cap at -12 ends what is left. A side in check
    // must not stand pat there: with no legal evasion it scores as mated, not
    // by its eval.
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

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    ++local_nodes;
    g_stats.qs_nodes++;

    // A draw returns its own value even at or below alpha, so the bound its
    // parent gets is the draw's, not alpha
    if (pos.is_draw()) return draw_value(pos);

    // The draw a side to move can have at once, as in the main search below
    if (!ss->excluded_move) {
        const Value draw = repetition_draw(pos, alpha);
        if (draw >= beta) return draw;
        alpha = std::max(alpha, draw);
    }

    // TT probe. An entry of depth 0 or more is at least as deep as qsearch.
    bool tt_found = false;
    TTEntry* tte = TT.probe(pos.key(), tt_found);
    // Read the slot once: helper threads may rewrite it at any moment, so
    // fields read at different times could mix two positions. The node uses
    // this copy, checked against the key again, and keeps tte only to store.
    const TTEntry tt_entry = *tte;
    tt_found = tt_found && tt_entry.key32 == uint32_t(pos.key() >> 32);
    const bool pv_flag = tt_found && tt_entry.is_pv();   // every store here writes it back, as the main search does
    Value tt_value = tt_found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    Move tt_move = MOVE_NONE;
    bool in_check = pos.is_check();

    if (tt_found) {
        Move m = tt_entry.move();
        // A colliding entry's move may not fit here. Out of check only a
        // capture or a promotion is taken, since no quiet move is searched there
        if (m && pos.legal(m)
            && (in_check || m.is_capture() || m.is_promotion())) {
            tt_move = m;
        }
        // Mate-range values need repetition context qsearch cannot verify,
        // so cutoffs are restricted to bounded non-mate scores
        if (tt_entry.depth() >= 0 && std::abs(tt_value) < VALUE_KNOWN_WIN) {
            if (tt_value >= beta && (tt_entry.bound() & BOUND_LOWER)) return tt_value;
            if (tt_value <= alpha && (tt_entry.bound() & BOUND_UPPER)) return tt_value;
        }
    }

    // raw_eval is corrected, tt_eval_store is what the cache and TT hold, and
    // the damped eval is what stand pat sees.
    // The node fails soft: it returns the best value it found (the stand pat
    // or a searched move), not alpha, so a node that fails low reports how far
    // below the window it lies. In check there is no stand pat.
    Value best_value = -VALUE_INFINITE;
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
        } else if (tt_found && tt_entry.eval() != VALUE_INFINITE) {
            // The stored eval is uncorrected, so each read adds the current
            // correction
            raw_eval = tt_entry.eval();
            tt_eval_store = raw_eval;
            raw_eval = Value(raw_eval + std::max(-200, std::min(200, get_total_correction(pos, ss))));
        } else {
            // Qsearch reads and fills the cache in the HCE's tactical mode
            raw_eval = cached_evaluate(pos, true, g_stats.eval_cache_hits_qs, g_stats.eval_cache_misses_qs);
            tt_eval_store = raw_eval;   // uncorrected
            int correction = get_total_correction(pos, ss);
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

        // Stand pat returns halfway from beta to the eval (beta itself near
        // known-win scores). The shape is Stockfish's (sf_18)
        if (eval >= beta) {
            g_stats.qs_stand_pat_cutoffs++;
            if (std::abs(int(eval)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN)
                return Value((int(eval) + int(beta)) / 2);
            return beta;
        }
        best_value = eval;
        if (eval > alpha) {
            alpha = eval;
        }
    }

    // Delta pruning: if best possible capture can't raise alpha, skip captures.
    // No capture can lift the node above eval + delta, which is the bound it
    // returns
    if (!in_check) {
        Value delta = 200 + QUEEN_VALUE;  // Assume best case: can capture a queen
        if (eval + delta < alpha) {
            g_stats.delta_prunes_qs++;
            g_stats.qs_delta_prunes++;
            return Value(eval + delta);
        }
    }

    // Captures, or every evasion (king moves and blocks too) when in check
    MoveStorage<MAX_MOVES> move_storage;
    ScoredMove* const moves = move_storage.data();
    ScoredMove* end;
    if (in_check) {
        end = generate<MOVES_LEGAL>(pos, moves);
    } else {
        end = generate<MOVES_CAPTURES>(pos, moves);
    }

    int moves_searched = 0;
    CaptureEntries capture_entry{worker, pos};

    // A move alone needs no order, and nothing reads its score then
    const bool several = end - moves > 1;

    // Captures by MVV-LVA and half their history, the TT move first. The history
    // is known from Stockfish's move picker, and Reckless, Berserk and Integral
    // teach it in qsearch too (at the cutoff below)
    if (several && !in_check) {
        for (ScoredMove* it = moves; it != end; ++it) {
            static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
            if (it->move.is_capture()) {
                PieceType captured = it->move.is_en_passant() ? PAWN : pos.piece_type_on(it->move.to());
                PieceType attacker = pos.piece_type_on(it->move.from());
                it->value = pv[captured] * 10 - pv[attacker] + *capture_entry(it->move) / 2;
                if (it->move.is_promotion()) it->value += pv[it->move.promotion_type()];
            } else {
                // Quiet queen promotion: ordered by its material gain (Q - P),
                // between a pawn capturing a queen and one capturing a rook
                it->value = (pv[QUEEN] - pv[PAWN]) * 10 - pv[PAWN];
            }
            if (it->move == tt_move) it->value += 1000000;
        }
    } else if (several) {
        // Evasions: the TT move, then captures by MVV-LVA, then the rest by
        // history
        static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
        const QuietRows rows(worker, ss, pos.side_to_move());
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
                it->value = evasion_history(rows, pos.piece_type_on(m.from()), m);
        }
    }

    // The exchange a capture must reach outside check. It may lose more with
    // every ply down to QS_LOOSE_PLIES, and nothing below them
    const int exchange_bar = depth < -QS_LOOSE_PLIES ? 0 : SPSAParams::get().qs_see_coeff * depth;
    // The square of the opponent's last move, none after a pass
    const Square last_to = (ss - 1)->moved_piece != NO_PIECE ? (ss - 1)->current_move.to() : SQUARE_NONE;

    // Whether a move gives check, the node's check squares worked out at the first question
    std::optional<CheckSquares> check_squares;
    auto gives_check = [&](Move m) -> bool {
        if (!check_squares) check_squares.emplace(pos);
        return check_squares->gives_check(pos, m);
    };

    // The captures searched without a cutoff, which pay where a later one cuts
    Move captures_searched[32];
    int capture_count = 0;

    for (ScoredMove* it = moves; it != end; ++it) {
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
        const Move m = it->move;

        if (in_check) {
            // The evasions are legal already. Once a move returned anything
            // better than a mate or a table loss, no quiet one is searched. The
            // hash move, the captures and the promotions come before every other
            // quiet evasion, so only those are left and the loop ends. Known from
            // Stockfish (Michael Chaly 2022, today's rule by Shawn Xu 2024),
            // Obsidian, PlentyChess, Viridithas and Berserk
            if (best_value > -VALUE_TB_WIN_IN_MAX_PLY && !m.is_capture() && !m.is_promotion()) break;
        } else if (!pos.legal(m, true)) {
            continue;
        } else if (!m.is_promotion() && m.to() != last_to) {
            // Two rules leave captures out, but never a promotion, a recapture on the square of the opponent's last move
            // or one that gives check. Once QS_CAPTURES moves were searched, all others go. Known from Stockfish
            // (Michael Chaly's count in qsearch), Reckless, PlentyChess, Obsidian and Halogen. Before that a capture
            // goes when the eval, a margin and its victim do not beat alpha, and that sum joins best_value. It goes too
            // when its exchange falls short of about half of what the eval and the margin leave to alpha (the exchange
            // counts a pawn as 100), and then the smaller of alpha and those two joins. Not on a known win's eval,
            // which is no scale for the margin. Known from Stockfish (Michael Chaly, 2023)
            const bool late = !ko.qs_mc && moves_searched >= QS_CAPTURES;
            const bool eval_tells = !ko.qs_fut && std::abs(int(eval)) < VALUE_KNOWN_WIN;
            const int base = int(eval) + QS_FUT_BASE;
            const int sum = base + CAPTURE_FUT_VICTIM[m.is_en_passant() ? PAWN : pos.piece_type_on(m.to())];
            const bool futile = eval_tells && sum <= alpha;
            if ((late || futile || (eval_tells && !pos.see_ge(m, Value((alpha - base) * QS_FUT_EXCHANGE / 100))))
                && !gives_check(m)) {
                if (!late) best_value = std::max(best_value, Value(futile ? sum : std::min(int(alpha), base)));
                continue;
            }
        }
        TT.prefetch(pos.key_after(m));   // loads during the exchange test below

        // The exchange test takes no promotion and no evasion
        if (!in_check && !m.is_promotion() && !pos.see_ge(m, Value(exchange_bar))) continue;

        note_move(worker, ss, in_check, m, pos.piece_on(m.from()), nullptr);   // no child here teaches a capture

        if (!pos.do_move(m)) {
            continue;   // refused, and the position is unchanged: nothing to undo
        }
        prefetch_eval_cache(pos.key());

        moves_searched++;

        Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);

        // A stopped search's value is not used
        if (stop.load(std::memory_order_relaxed)) {
            pos.undo_move(m);
            return VALUE_ZERO;
        }

        pos.undo_move(m);

        if (value >= beta) {
            g_stats.qs_cap_cutoffs++;
            // A capture that cuts gains in the capture history, and the ones before it lose as much
            if (m.is_capture()) {
                history_step(*capture_entry(m), QS_CAPTURE_STEP);
                for (int i = 0; i < capture_count; ++i)
                    history_step(*capture_entry(captures_searched[i]), -QS_CAPTURE_STEP);
            }
            // The node returns the value halfway to beta, as its stand pat does,
            // and as it is near the known-win scores. Known from Stockfish
            // (Michael Chaly, 2023)
            if (std::abs(int(value)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN)
                value = (value + beta) / 2;
            // A cutoff proves a lower bound and names the move that proved
            // it: keep both, so the next visit cuts on the bound or tries that
            // move first.
            if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
                tte->save(pos.key(), value_to_tt(value, ss->ply), pv_flag, BOUND_LOWER, 0,
                          m, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
            }
            return value;  // fail-soft
        }
        if (m.is_capture() && capture_count < 32) captures_searched[capture_count++] = m;
        if (value > best_value) {
            best_value = value;
            if (value > alpha) alpha = value;
        }
    }

    if (moves_searched > 0) g_stats.qs_cap_searched++;
    else if (!in_check) g_stats.qs_no_moves++;

    if (in_check && moves_searched == 0) {
        return -VALUE_MATE + ss->ply;
    }

    // should_store keeps deeper entries. The cutoffs above stored their own
    // lower bounds, so this value is below beta: an upper bound.
    if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
        tte->save(pos.key(), value_to_tt(best_value, ss->ply), pv_flag, BOUND_UPPER, 0,
                  MOVE_NONE, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
    }

    return best_value;
}

// Main search function (internal worker)
[[maybe_unused]] static Value search_worker(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cut_node) {
    Value original_alpha = alpha;
    Move best_move_found = MOVE_NONE;
    CaptureEntries capture_entry{worker, pos};

    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return eval_cached(pos, ss);
    }
    if (ss->ply > sel_depth) sel_depth = ss->ply;

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    // As in qsearch, a draw returns its own value even at or below alpha
    if (pos.is_draw()) return draw_value(pos);

    // A horizon node (depth <= 0) is counted by qsearch, which it calls below: count it once
    if (depth > 0) {
        ++local_nodes;
        g_stats.main_nodes++;
    }

    // Flush the node count and check the time every 1024 nodes
    if ((local_nodes - last_reported_nodes) >= 1024) {
        nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
        last_reported_nodes = local_nodes;
        if (check_time()) {
            return VALUE_ZERO;
        }
    }

    const bool pv_node = (beta - alpha > 1);

    // Mate distance pruning
    alpha = std::max(Value(-VALUE_MATE + ss->ply), alpha);
    beta = std::min(Value(VALUE_MATE - ss->ply - 1), beta);
    if (alpha >= beta) {
        return alpha;
    }

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    // The best line from here on is empty until a move beats alpha (keep_line)
    if (ss->ply + 1 < LINE_MOVES) worker->best_line[ss->ply + 1][0] = MOVE_NONE;

    // Quiescence search at depth 0
    if (depth <= 0) {
        return qsearch(pos, ss, alpha, beta, 0);
    }

    // The cutoffs two plies down and the null moves that cut one ply down are counted from this node's entry (the stack
    // has six entries to spare)
    (ss + 2)->cutoff_count = 0;
    (ss + 1)->null_cuts = 0;

    // The node lies on the last finished iteration's best line when its parent does and the parent's move is the line's
    // move there. At ply 0 the parent is the root
    ss->on_line = (ss - 1)->on_line && ss->ply < LINE_MOVES && worker->followed_line[ss->ply] == (ss - 1)->current_move;

    // A side to move that can repeat a position now has the draw at least, so alpha rises to it, and a node whose beta
    // it reaches ends here (Position::can_repeat names whom the rule is known from). Not in a singular verification,
    // whose excluded move may be the one that repeats
    if (!ss->excluded_move) {
        const Value draw = repetition_draw(pos, alpha);
        if (draw >= beta) return draw;
        if (draw > alpha) alpha = original_alpha = draw;
    }

    // Transposition table lookup. do_move and do_null_move already prefetched
    // this entry when they finished the key.
    bool found;
    g_stats.tt_probes++;
    TTEntry* tte = TT.probe(pos.key(), found);
    // One read of the slot, as in qsearch: the node uses this copy, checked
    // against the key again, and keeps tte only to store
    const TTEntry tt_entry = *tte;
    found = found && tt_entry.key32 == uint32_t(pos.key() >> 32);
    if (found) g_stats.tt_hits++;

    // A colliding entry's move may not fit here: check it in full
    Move tt_move = MOVE_NONE;
    if (found) {
        Move m = tt_entry.move();
        if (m && m.from() < SQUARE_NONE && m.to() < SQUARE_NONE && pos.legal(m)) {
            tt_move = m;
        }
    }
    ss->hash_move = tt_move != MOVE_NONE;
    Value tt_value = found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    // probe() ages depth() by 2 plies per search since the store, so stale
    // entries lose cutoff authority and replacement priority together.
    Depth tt_depth = found ? tt_entry.depth() : DEPTH_ZERO;
    // The bound as probed: the cutoff and the singular test read this, not the
    // slot, which the null move or ProbCut may have overwritten since
    const int tt_bound_probed = found ? int(tt_entry.bound()) : 0;

    // A position that was once a PV node keeps the PV flag for as long as its entry is rewritten. The node takes it
    // from its type or its entry, every store writes it back, and pruning and reductions read it. A singular
    // verification leaves its node's as it is. The singular test alone reads the flag as probed, since a null move's
    // verification at this entry may change the node's. Known from Stockfish (MJZ1977, 2019)
    const bool on_pv_probed = pv_node || (found && tt_entry.is_pv());
    if (!ss->excluded_move) ss->on_pv = on_pv_probed;
    const bool all_node = !pv_node && !cut_node;

    // The static eval, worked out once, where the node first needs it. tt_store_eval is the undamped value saved to
    // the TT, while eval is draw-clock damped and drives pruning decisions.
    Value eval = VALUE_ZERO;
    Value tt_store_eval = VALUE_INFINITE;
    // A known endgame (a bare king on one side) is scored as it is: no damping,
    // no correction, and it teaches the correction history nothing
    bool known_eg = false;
    int correction = 0;   // what the correction history adds to the eval (0 in check and in a known endgame)
    // When the root has a static eval (its entry is at ply -1), each test of an earlier node's eval reaches one ply
    // nearer the root: the root's is read from ply 0 (hindsight, worsening) and 1 (improving, the in-check carry).
    const int root_reach = root_eval_known ? 1 : 0;
    bool evaluated = false;
    auto evaluate_node = [&]() {
        evaluated = true;
        if (!pos.is_check()) {
            Value known_value;
            known_eg = known_endgame(pos, known_value);
            // A stored TT eval skips the cache probe and the NNUE call
            // (VALUE_INFINITE: none stored). It is uncorrected, and every read
            // adds the current correction.
            Value base_eval;   // the static eval before damping
            if (known_eg) {
                tt_store_eval = known_value;
                base_eval = known_value;
            } else {
                tt_store_eval = (found && tt_entry.eval() != VALUE_INFINITE) ? tt_entry.eval() : eval_cached_raw(pos);
                correction = std::clamp(get_total_correction(pos, ss), -200, 200);
                base_eval = Value(tt_store_eval + correction);
            }
            // Draw-clock damping: decisive evals count for less as the 50-move
            // draw nears. Caches and the TT keep the undamped value.
            eval = pos.halfmove_clock() > 0 && !known_eg
                 ? Value(base_eval * (200 - pos.halfmove_clock()) / 200) : base_eval;
        }
        // A node in check has no static eval: eval stays 0 and nothing here
        // prunes on it. It passes on the one from two plies back, so the tests
        // of the nodes after it compare against an eval, not 0. Stockfish
        // carries the eval through a check the same way.
        ss->static_eval = pos.is_check() && ss->ply >= 2 - root_reach ? (ss - 2)->static_eval : eval;
    };

    // Hindsight: the static evals here and at the parent add up to what the move between them lost. Where the parent
    // took three plies or more off this node and the move lost nothing, one comes back, and where it took two or more
    // off and the move lost much, another one goes. The hash cutoff below reads the depth this leaves, and only a node
    // reduced that far pays for its eval here. Known from Stockfish: Daniel Monroe (2025)
    const int prior_reduction = (ss - 1)->reduction;
    (ss - 1)->reduction = 0;   // read once: the searches this node runs at its own entry must not apply it again
    if (prior_reduction >= HINDSIGHT_LESS && ss->ply >= (pos.is_check() ? 2 : 1) - root_reach) {
        evaluate_node();
        const int lost = ss->static_eval + (ss - 1)->static_eval;
        if (prior_reduction >= HINDSIGHT_MORE && lost <= 0) depth++;
        if (depth >= 2 && lost > HINDSIGHT_LOSS) depth--;
    }

    // TT cutoff. Never in an excluded node: the singular search probes the entry under test and would prove the bound
    // with itself. Nor near the 50-move draw: a bound proven with more clock left does not transfer. A value above beta
    // cuts only from an entry a ply deeper than the node, and near the leaves a cutoff has to fit the node's type, a
    // fail high a cut node and a fail low an all node. Known from Stockfish (Stefan Geschwentner, 2023, and Nonlinear2,
    // 2024), and Integral, Berserk, Obsidian and Stormphrax share the half with the type
    if (!pv_node && !ss->excluded_move && found && tt_depth >= depth + (tt_value > beta ? 1 : 0)) {
        const bool fails_high = tt_value >= beta;
        if (!(tt_bound_probed & (fails_high ? BOUND_LOWER : BOUND_UPPER))) {
            // A deep entry whose bound points the wrong way ages by a ply (Dubslow, 2026), unless a helper thread has
            // taken the slot since it was read
            if (depth >= HASH_AGE_DEPTH && tte->key32 == tt_entry.key32 && tte->depth() > DEPTH_ZERO) --tte->depth_;
        } else if (pos.halfmove_clock() < HASH_CUT_CLOCK && (depth > HASH_CUT_TYPE_DEPTH || cut_node == fails_high)) {
            if (fails_high && tt_move != MOVE_NONE) {
                // A quiet hash move that cuts here learns as one that cuts in the move loop does, at rates of its own
                // (they are Stockfish's too), the one-ply reply table a seventh as much as the main one and the two-ply
                // table two thirds of that
                if (!tt_move.is_capture() && !tt_move.is_promotion()) {
                    const int bonus = std::min(HASH_CUT_BONUS * depth, HISTORY_MAX);
                    const int reply_bonus = bonus / HASH_CUT_REPLY * REPLY_STEP / 100;
                    teach_searched(worker, ss, pawn_history_row(worker, pos), pos.is_check(),
                                   pos.piece_on(tt_move.from()), tt_move, bonus, reply_bonus,
                                   reply_bonus * HASH_CUT_TWO_PLY / HASH_CUT_PARTS);
                }
                // Whatever the hash move is, the opponent's last move pays if it came early in its node
                if ((ss - 1)->move_count <= EARLY_RANK) teach_refuted(ss, EARLY_ONE_PLY, EARLY_TWO_PLY);
            }
            // Away from the leaves the entry after the hash move, where there is one, has to lie on the same side of
            // beta (Daniel Monroe, 2025)
            bool agreed = true;
            if (depth >= HASH_CUT_AGREE_DEPTH && tt_move != MOVE_NONE
                && std::abs(int(tt_value)) < VALUE_TB_WIN_IN_MAX_PLY && pos.do_move(tt_move)) {
                if (const TTEntry* next = TT.peek(pos.key()))
                    agreed = fails_high == (-value_from_tt(next->value(), ss->ply + 1) >= beta);
                pos.undo_move(tt_move);
            }
            if (agreed) {
                g_stats.tt_cutoffs++;
                return tt_value;
            }
        }
    }

    // TT hit but not deep enough for cutoff
    if (found && tt_depth < depth) {
        g_stats.tt_hit_but_shallow++;
    }

    // Endgame tables, right after a capture or a pawn move: their WDL values
    // take the 50-move counter as zero. A win the rule draws scores a draw
    // plus one (the opponent may still go wrong). A bound the window lets cut
    // is stored for good and returned. Any other goes on to the search.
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
                    tte->save(pos.key(), value_to_tt(value, ss->ply), ss->on_pv, bound,
                              std::min(MAX_PLY - 1, depth + 6), MOVE_NONE, VALUE_INFINITE, TT.generation());
                    return value;
                }
            }
        }
    }

    if (!evaluated) evaluate_node();

    // A node in check is never improving (no eval of its own). The rules before the move loop read the copy, since a
    // verification at this same entry writes the flag again
    ss->improving = (ss->ply >= 2 - root_reach && !pos.is_check() && eval > (ss - 2)->static_eval);
    const bool trend_improving = ss->improving;

    // Opponent worsening: their last move did not help them. A parent in check
    // holds the eval it carried.
    const bool opponent_worsening = (ss->ply >= 1 - root_reach && eval > -(ss - 1)->static_eval);

    // The opponent's last move, when it was quiet, learns in the main history from the change it made to the static
    // eval, seen from its own side and before any search. Neither side in check, and once a visit. The rule is
    // Stockfish's (Guenther Demetz, 2020). Where the hash holds no entry the pawn history learns it too, unless a pawn
    // moved and the structure is no longer the one it was played in (Michael Chaly, 2023)
    if (!ko.eval_diff && !pos.is_check() && ss->ply >= 1 - root_reach && !ss->excluded_move && !ss->revisit
        && (ss - 1)->forced_ply_count == 0) {
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        if (prev_move != MOVE_NONE && prev_pc != NO_PIECE && !prev_move.is_capture() && !prev_move.is_promotion()) {
            const int change = std::clamp(-(int(eval) + int((ss - 1)->static_eval)), EVAL_CHANGE_MIN, EVAL_CHANGE_MAX);
            const int step = (EVAL_CHANGE_CP * change + EVAL_CHANGE_OFFSET) * EVAL_CHANGE_WEIGHT / 1024;
            history_step(main_history(worker, prev_pc, prev_move), step);
            if (!found && piece_type_of(prev_pc) != PAWN)
                history_step(pawn_history_row(worker, pos)[int(prev_pc)][int(prev_move.to())],
                             step * EVAL_CHANGE_PAWNS / 1000);
        }
    }

    // Forcing line tracking: a run of checks extends as a whole (below), which
    // single check extensions miss.
    ss->forced_ply_count = 0;

    if (pos.is_check()) {
        // Counted over the checked side's nodes: the parent is the checking
        // side's, rarely in check itself
        ss->forced_ply_count = ss->ply >= 2 ? (ss - 2)->forced_ply_count + 1 : 1;
    }

    // Tunable search constants (SPSAParams, luminex.h). The move lambdas below use them too
    const SPSAParams& sp = SPSAParams::get();

    // What the two rules below and a quiet move's reduction take the node to be worth: the static eval, or the hash
    // value where its bound says that the static eval is wrong in that direction, a lower bound above it or an upper
    // bound below it. Not in a singular verification, where Stockfish, the rule's source, reads the static eval too
    const Value worth = !ko.tt_eval && !pos.is_check() && !ss->excluded_move
                        && (tt_bound_probed & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER)) ? tt_value : eval;

    // Reverse futility pruning: a node worth more than beta by a margin ends. A ply of the margin costs more the deeper
    // the node is, up to a limit, and less without a hash entry. The margin is smaller when the side to move is
    // improving or the opponent worsening, and a large correction widens it, since the eval errs here. Never on the PV,
    // under a quiet hash move, with a known win or where beta is a proven loss. A singular verification whose hash move
    // is a capture takes part, as in Stockfish. Known from there: Stefan Geschwentner (2021), Michael Chaly (2023),
    // Taras Vuk (2023), Daniel Monroe (2025) and FauziAkram (2026)
    if (!ss->on_pv && !pos.is_check() && depth <= REVERSE_FUT_DEPTH && worth >= beta && worth < VALUE_KNOWN_WIN
        && beta > -VALUE_TB_WIN_IN_MAX_PLY
        && (tt_move == MOVE_NONE || tt_move.is_capture() || tt_move.promotion_type() == QUEEN)) {
        const int ply_cost = std::min(REVERSE_FUT_PLY + REVERSE_FUT_PLY_DEPTH * depth, REVERSE_FUT_PLY_MAX)
                           - (found ? 0 : REVERSE_FUT_NO_HASH);
        const int margin = ply_cost * depth
                         - ply_cost * ((trend_improving ? REVERSE_FUT_IMPROVING : 0)
                                       + (opponent_worsening ? REVERSE_FUT_WORSENING : 0)) / 100
                         + (ko.corr_use ? 0 : std::abs(correction) * REVERSE_FUT_CORRECTION / 10);
        if (worth - margin >= beta) {
            g_stats.rev_futility_prunes++;
            return Value(((1024 - REVERSE_FUT_VALUE) * beta + REVERSE_FUT_VALUE * worth) / 1024);
        }
    }

    // Razoring: an expected all node worth far less than alpha goes to qsearch at any depth, and what that says is
    // returned without a second look. Known from Stockfish: Michael Chaly and Adrian Ladoni (2026)
    if (all_node && !pos.is_check() && worth < alpha - RAZOR_PLY * depth) {
        g_stats.razoring_prunes++;
        return qsearch(pos, ss, alpha, beta, 0);
    }

    // Null move pruning: where passing still beats beta, a move would beat it too. Only an expected cut node passes, at
    // any depth, once its static eval clears a bar above beta. The bar falls with the depth, when improving and with
    // each null move that has cut at this ply under the same parent. The child goes shallower the deeper the node is
    // and the further its eval lies above beta, up to half the ply counted from the root, and at depth 0 or below it is
    // a qsearch. No second null move in a row, and none without a piece, since with king and pawns alone passing is the
    // move zugzwang forbids. Known from Stockfish: Shahin M. Shahin (2024), Joost VandeVondele (2026) and pull request
    // 7111 (2026)
    const Color stm = pos.side_to_move();
    const int own_pieces = popcount(pos.pieces(stm)) - popcount(pos.pieces(stm, PAWN)) - 1;
    if (cut_node && !pos.is_check() && !ss->excluded_move && own_pieces >= 1 && beta >= NULL_BETA_MIN
        && ss->ply >= worker->nmp_disabled_ply && (ss - 1)->current_move != MOVE_NULL
        && eval + NULL_BAR_CUTS * ss->null_cuts
           >= beta + NULL_BAR - NULL_BAR_PLY * depth - (trend_improving ? NULL_BAR_IMPROVING : 0)) {
        // The child reads this ply as its (ss-1): MOVE_NULL bans a second null,
        // a pass has no replies to learn or to read and no record, and no LMR
        // reduction was applied to reach it.
        ss->current_move = MOVE_NULL;
        ss->moved_piece = NO_PIECE;
        ss->replies = &no_replies;
        ss->record = 0;
        ss->reduction = 0;
        const int R = NULL_PLIES + depth / NULL_DEPTH_PART
                    + std::clamp((eval - beta) / NULL_EVAL_PLY, 0, (ss->ply + 1) / 2);
        pos.do_null_move();
        const Value null_value = -search_worker(pos, ss + 1, -beta, -beta + 1, depth - R, false);
        pos.undo_null_move();

        // The value stands unless it is a proven win. A deep node confirms it by a search of its own without null moves
        // for the first three quarters of what is left, but not inside another such search
        if (null_value >= beta && null_value < VALUE_TB_WIN_IN_MAX_PLY) {
            bool confirmed = depth < NULL_VERIFY_DEPTH || worker->nmp_disabled_ply != 0;
            if (!confirmed) {
                worker->nmp_disabled_ply = ss->ply + 3 * (depth - R) / 4;
                ss->revisit = true;
                confirmed = search_worker(pos, ss, beta - 1, beta, depth - R, false) >= beta;
                ss->revisit = false;
                worker->nmp_disabled_ply = 0;
            }
            if (confirmed) {
                ++ss->null_cuts;
                g_stats.null_move_prunes++;
                return null_value;
            }
        }
    }

    // Internal iterative reduction: a PV node or an expected cut node without a hash move is searched a ply shallower,
    // and an expected all node never. Not in check, nor on the last finished iteration's best line. Known from
    // Stockfish: Daniel Monroe (2025) and ZlomenyMesic (2026)
    if (tt_move == MOVE_NONE && depth >= NO_HASH_DEPTH && !all_node && !pos.is_check() && !ss->on_line) {
        depth--;
        g_stats.iir_reductions++;
    }

    // ProbCut: a capture that reaches a bar above beta in a shallower search ends the node, a PV node and a singular
    // verification too. The bar lies lower and that search goes shallower when the side to move is improving or its
    // static eval is at beta. Nothing is tried where the hash value lies below the bar. A capturing hash move comes
    // first whatever it exchanges, then the captures and queen promotions by what they take and by their history. Their
    // exchange has to cover about half the gap from the static eval to the bar, since the eval counts a piece for more
    // than the exchange does. Each has to reach the bar in qsearch before it is searched. A success is stored at a ply
    // more than its search had, and the node returns its value less the bar's distance from beta. A decisive one is
    // stored but not returned, and the next capture is tried. Known from Stockfish: Michael Chaly (2020), Taras Vuk
    // (2023), Daniel Monroe (2025) and FauziAkram (2026)
    if (!pos.is_check() && depth >= PROBCUT_DEPTH && std::abs(int(beta)) < VALUE_TB_WIN_IN_MAX_PLY) {
        const bool better = trend_improving || eval >= beta;
        const int margin = PROBCUT_BAR - (better ? PROBCUT_BAR_BETTER : 0);
        const Value bar = beta + margin;
        const Value gap = (bar - eval) * PROBCUT_EXCHANGE / 1000;
        const Depth left = depth - (better ? PROBCUT_PLIES_BETTER : PROBCUT_PLIES);

        MoveStorage<MAX_MOVES> probcut_storage;
        ScoredMove* const probcut_moves = probcut_storage.data();
        ScoredMove* const probcut_end = found && tt_value < bar ? probcut_moves
                                                                : generate<MOVES_CAPTURES>(pos, probcut_moves);
        for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
            const Move m = it->move;
            if (m == tt_move) it->value = 4000000;
            else if (!m.is_capture()) it->value = 0;
            else {
                const PieceType victim = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                it->value = ORDER_VICTIM[victim] + *capture_entry(m);
            }
        }

        for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;
            std::swap(*it, *best_scored(it, probcut_end));
            const Move m = it->move;
            if (m == ss->excluded_move || (m != tt_move && !pos.see_ge(m, gap)) || !pos.legal(m, true)) continue;

            // The child's (ss-1) must describe this capture, not a stale move
            note_move(worker, ss, false, m, pos.piece_on(m.from()), capture_entry(m));
            ss->record = 0;
            ss->reduction = 0;
            if (!pos.do_move(m)) continue;
            Value value = -qsearch(pos, ss + 1, -bar, -bar + 1, 0);
            if (value >= bar && left > 0) value = -search_worker(pos, ss + 1, -bar, -bar + 1, left, !cut_node);
            pos.undo_move(m);

            if (value >= bar) {
                if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, found, left + 1 + sp.tt_store_slack))
                    tte->save(pos.key(), value_to_tt(value, ss->ply), ss->on_pv, BOUND_LOWER, left + 1, m,
                              tt_store_eval, TT.generation());
                if (std::abs(int(value)) < VALUE_TB_WIN_IN_MAX_PLY) {
                    g_stats.probcut_prunes++;
                    return value - margin;
                }
            }
        }
    }

    // ProbCut by the hash alone: an entry not much shallower than the node whose lower bound lies far above beta ends
    // the node, in check and at PV nodes too, but for no decisive value. Not in a singular verification, where the hash
    // move's own entry would prove that move not singular. Known from Stockfish (Michael Chaly, 2021)
    if (!ko.small_pc && !ss->excluded_move && (tt_bound_probed & BOUND_LOWER) && tt_depth >= depth - HASH_PROBCUT_PLIES
        && tt_value >= beta + HASH_PROBCUT_BAR && std::abs(int(beta)) < VALUE_TB_WIN_IN_MAX_PLY
        && std::abs(int(tt_value)) < VALUE_TB_WIN_IN_MAX_PLY) {
        g_stats.probcut_prunes++;
        return beta + HASH_PROBCUT_BAR;
    }

    // ================================================================
    // Staged move generation: the TT move, then captures and promotions,
    // then quiets, each phase generated only if no cutoff came before.
    // ================================================================

    Value best_value = -VALUE_INFINITE;   // it also takes the bounds that quiet moves pruned by futility claim
    int moves_played = 0;
    int moves_met = 0;   // the legal moves met, pruned ones too: a move's rank

    // Track quiet moves for history gravity (penalizing non-cutoff moves)
    Move quiets_searched[64];
    int quiet_count = 0;

    // Track captures for capture history malus (penalizing fail-low captures)
    Move capturesSearched[64];
    int capturesSearched_count = 0;

    // The most plies a move may gain, by its extensions and by a reduction below 0 together, so that no line extends
    // faster than its depth shrinks. A path as long as ext_path_cap/4 of the iteration's depth gains none
    int gain_max = 3;
    const bool past_path_cap = sp.ext_path_cap && 4 * ss->ply >= sp.ext_path_cap * iter_depth;

    // Singular extensions (Anantharaman, Campbell and Hsu, 1988): is the hash move the only good one here? The node is
    // searched without it at half the depth, against a bound below the hash value, about twice as far below it at a
    // non-PV node on the PV. When every other move misses the bound the hash move goes a ply deeper, and one more for
    // each of two margins they miss too. At a non-PV node a quiet hash move always gets all three and a capture two or
    // three, PV nodes have wider margins, and a large correction of the eval narrows them all. Known from Stockfish:
    // the wider bound by Michael Chaly (2020), the third ply by Viren6 (2024), the second one at PV nodes by Michael
    // Chaly (2024) and the guard against shuffling by pb00067 (2025)
    int singular_extension = 0;
    int sc_band = 0, sc_out = 0;
    uint64_t sc_nodes = 0;
    bool sc_now = false;
    // A piece that goes back and forth late in a long quiet line would only make that line longer
    const bool shuffling = ss->ply >= SINGULAR_SHUFFLE_PLY && pos.halfmove_clock() >= SINGULAR_SHUFFLE_CLOCK
                           && !tt_move.is_capture()
                           && (ss - 2)->moved_piece != NO_PIECE && (ss - 4)->moved_piece != NO_PIECE
                           && tt_move.from() == (ss - 2)->current_move.to()
                           && (ss - 2)->current_move.from() == (ss - 4)->current_move.to();
    // No singular test inside a verification search: the inner test's reset of excluded_move would wipe the outer
    // exclusion
    if (!ko.sing && !(ko.sing_pv && pv_node) && tt_move != MOVE_NONE && !ss->excluded_move && (tt_bound_probed & BOUND_LOWER)
        && std::abs(int(tt_value)) < VALUE_KNOWN_WIN && depth >= SINGULAR_DEPTH + (on_pv_probed ? 1 : 0)
        && tt_depth >= depth - SINGULAR_SLACK && !shuffling) {
        const Value bound = tt_value
                          - depth * (SINGULAR_BOUND + (on_pv_probed && !pv_node ? SINGULAR_BOUND_ON_PV : 0)) / 1024;
        const Depth half_depth = (depth - 1) * SINGULAR_VERIFY / 16;
        const int doubt = known_eg || ko.corr_use ? 0
                        : std::min(std::abs(get_total_correction(pos, ss)), 200) * SINGULAR_CORRECTION / 1000;
        ss->excluded_move = tt_move;
        // The verification searches this same node without its hash move, so it keeps the node's own label
        const uint64_t sc_from = local_nodes;
        const Value others = search_worker(pos, ss, bound - 1, bound, half_depth, cut_node);
        ss->excluded_move = MOVE_NONE;
        sc_band = sing_band(depth);
        sc_nodes = local_nodes - sc_from;
        sc_now = true;
        if (others < bound) {
            const bool quiet = !tt_move.is_capture() && !tt_move.is_promotion();
            const int second = SINGULAR_TWO + (pv_node ? SINGULAR_PV_NODE : 0) - (quiet ? SINGULAR_TWO_QUIET : 0)
                             - doubt;
            const int third = SINGULAR_THREE + (pv_node ? SINGULAR_PV_NODE + SINGULAR_THREE_PV_NODE : 0)
                            - (quiet ? SINGULAR_THREE_QUIET : 0) + (on_pv_probed ? SINGULAR_THREE_ON_PV : 0) - doubt;
            singular_extension = 1 + (others < bound - second ? 1 : 0) + (others < bound - third ? 1 : 0);
            if (ko.sing_ext2) singular_extension = std::min(singular_extension, 2);   // and no ply for the other moves
            // The first of these plies goes to the whole node, whose other moves are searched deeper with the hash
            // move. At PV nodes, where the plies add up down the principal variation, it counts among those a move may
            // gain, and there is none past the path cap
            if (!ko.sing_ext2 && (!pv_node || !past_path_cap)) {
                depth++;
                singular_extension--;
                if (pv_node) gain_max--;
            }
        } else if (others >= beta && std::abs(int(others)) < VALUE_TB_WIN_IN_MAX_PLY) {
            // Multi-cut (Miguel Lahoz, 2019): other moves beat beta too. A value above the static eval also proves that
            // eval too low here, which the correction history learns, known from Stockfish (mstembera, 2026) and
            // PlentyChess
            if (!stop.load(std::memory_order_relaxed) && !pos.is_check() && !known_eg && others > eval
                && std::abs(int(others)) < VALUE_KNOWN_WIN && std::abs(int(eval)) < VALUE_KNOWN_WIN)
                update_all_corrections(pos, ss, half_depth, others - eval);
            return others;
        } else if (ko.neg_ext && (tt_value >= beta || cut_node)) {
            singular_extension = tt_value >= beta ? -2 : -1;
        } else if (tt_value >= beta || cut_node) {
            // Another move comes near the hash value, so where a cutoff is likely the hash move gives depth back
            // (candirufish, 2022, Michael Chaly, 2023, and FauziAkram, 2026)
            singular_extension = SINGULAR_NOT;
        }
    }

    // What the rules of the move loop read of the node, once for all its moves. An eval at beta or above counts as
    // improving too
    const bool improving = ss->improving || (!pos.is_check() && eval >= beta);
    const bool on_pv = ss->on_pv;   // after the searches at this entry: one that fails low takes its parent's flag
    const int gap_eval = pos.is_check() ? ss->static_eval : worth;   // in check the one carried from two plies back
    const int rank_node_part = RANK_OFFSET - (pv_node ? RANK_PV_NODE : 0) + (on_pv ? RANK_ON_PV : 0);
    const int lmr_node_part = LMR_OFFSET - (ko.corr_use ? 0 : LMR_CORRECTION * std::abs(correction) / 100)
                            - (on_pv ? LMR_ON_PV + (pv_node ? LMR_PV_NODE : 0) : 0)
                            + (cut_node ? LMR_CUT + (tt_move == MOVE_NONE ? LMR_CUT_NO_HASH : 0) : 0)
                            + (tt_move.is_capture() ? LMR_HASH_CAPTURE : 0);
    const QuietRows rows(worker, ss, stm);
    PieceToHistory& pawn_row = pawn_history_row(worker, pos);

    // Whether a move gives check, the node's check squares worked out at the first question
    std::optional<CheckSquares> check_squares;
    auto gives_check = [&](Move m) -> bool {
        if (!check_squares) check_squares.emplace(pos);
        return check_squares->gives_check(pos, m);
    };

    // A move may be pruned once a searched one is not lost, and while the side to move has a piece. With king and pawns
    // alone every move may matter (zugzwang)
    auto may_prune = [&]() -> bool {
        return moves_played > 0 && best_value > -VALUE_TB_WIN_IN_MAX_PLY && own_pieces >= 1;
    };

    // Late move pruning: no quiet move is searched once the node has met this many legal moves. Not in check. A node
    // that has reached the count stays past it, since the moves met and the best value only grow and a raised alpha
    // only lowers the depth. The rule is Stockfish's (Gary Linscott, 2013, and VoyagerOne, 2017)
    auto quiet_moves_done = [&]() -> bool {
        return !pos.is_check() && may_prune() && moves_met >= (LATE_COUNT + depth * depth) / (improving ? 1 : 2);
    };

    // The histories learn from a node that a move decided, by a cutoff or as the last to raise alpha in a PV node's
    // window: that move gains and the moves that failed pay. The bonus rests on a depth one higher where the static
    // eval did not foresee the value, is larger for the hash move and against a move of good record, and grows with the
    // moves that failed. The penalty is far larger, and falls by a tenth with each failed quiet move. The quiet moves
    // pay only where a quiet move was right, since a capture says nothing of which quiet move was. The reply tables
    // learn about seven times slower than the main one. The opponent's last move pays too when it was its node's first
    // beside a hash move. The shape and the rates are Stockfish's, in these tables' units: the rates apart by Shawn Xu
    // (2024) and KazApps (2025), the falling penalty by Michael Chaly (2025) and the higher depth by Shreeyans Dodda
    // (2026)
    auto teach_node = [&](Move best, bool is_quiet, Value value) {
        const bool cut = value >= beta, in_check = pos.is_check();
        const int learn_depth = depth + (!in_check && eval <= value ? 1 : 0);
        int bonus = std::clamp(BONUS_PLY * learn_depth - BONUS_OFFSET, 0, BONUS_MAX)
                  + (best == tt_move ? BONUS_HASH_MOVE : 0) + BONUS_REFUTED * (ss - 1)->record / 1000;
        bonus += bonus * (cut ? moves_played - 1 : quiet_count + capturesSearched_count) / BONUS_FAILED;
        const int penalty = std::clamp(PENALTY_PLY * learn_depth - PENALTY_OFFSET, 0, PENALTY_MAX);
        if ((ss - 1)->move_count == ((ss - 1)->hash_move ? 2 : 1)) {
            // At a cutoff by the penalty of the depth as it is
            const int share = cut ? std::min(PENALTY_PLY * depth - PENALTY_OFFSET, PENALTY_MAX) : penalty;
            teach_refuted(ss, FIRST_ONE_PLY * share / PENALTY_MAX, FIRST_TWO_PLY * share / PENALTY_MAX);
        }
        if (is_quiet) {
            teach_searched(worker, ss, pawn_row, in_check, pos.piece_on(best.from()), best, bonus * BONUS_MAIN / 100,
                           bonus * BONUS_ONE_PLY / 100 * REPLY_STEP / 100,
                           bonus * BONUS_TWO_PLY / 100 * REPLY_STEP / 100);
            // The failed quiet moves pay in their order. A cutoff move stands last in the list
            int malus = -(penalty * PENALTY_MAIN / 100);
            for (int i = 0; i < quiet_count - (cut ? 1 : 0); ++i) {
                const Move qm = quiets_searched[i];
                malus = malus * PENALTY_FADE / 100;
                teach_searched(worker, ss, pawn_row, in_check, pos.piece_on(qm.from()), qm, malus,
                               malus * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100,
                               malus * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
            }
        } else if (int16_t* const entry = capture_entry(best))
            history_step(*entry, bonus * BONUS_CAPTURE / 100);

        // Every capture that failed pays, whatever move was right. A capture that cut stands last in the list
        const bool last_is_best = capturesSearched_count > 0 && capturesSearched[capturesSearched_count - 1] == best;
        const int cap_malus = -(penalty * PENALTY_CAPTURE / 100);
        for (int i = 0; i < capturesSearched_count - (last_is_best ? 1 : 0); ++i)
            history_step(*capture_entry(capturesSearched[i]), cap_malus);
    };

    // Searches one move. Returns true on a beta cutoff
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

        // Generated moves are pseudo-legal already
        if (!pos.legal(m, true)) return false;
        ++moves_met;
        TT.prefetch(pos.key_after(m));   // the child's hash entry loads during the pruning tests below

        // What the pruning rules and the reduction read of the move, once for all of them: its history, and in 1024ths
        // of a ply what its rank and the node alone take off its depth
        const Piece mover = pos.piece_on(m.from());
        const QuietHistory quiet_hist = is_quiet ? quiet_history(rows, piece_type_of(mover), m) : QuietHistory{};
        int16_t* const cap_entry = capture_entry(m);
        const int cap_hist = cap_entry ? *cap_entry : 0;
        const int log_product = log_table[std::min(depth, 255)] * log_table[std::min(moves_met, 255)];
        const int rank_reduction = log_product + (improving ? 0 : log_product * RANK_NOT_IMPROVING / 512)
                                 + rank_node_part;

        // Pruning. A move is judged at the depth its rank leaves it, never a promotion. The shape of these rules is
        // Stockfish's, the units are ours: pruning on the reduced depth by VoyagerOne (2016), futility there with the
        // history in it and for captures by Michael Chaly (2020 and 2021), pruning by exchange at every depth after
        // Joona Kiiski (2010) and Stefano80 (2016)
        if (may_prune() && !m.is_promotion()) {
            int left = depth - 1 - rank_reduction / LMR_PLY;
            const bool gives_chk = gives_check(m);
            // A node in check has no eval, and a known win's is no scale for a margin
            const bool eval_tells = !pos.is_check() && std::abs(int(eval)) < VALUE_KNOWN_WIN;
            if (m.is_capture() || gives_chk) {
                // A capture without check goes when the eval, a margin, the piece it takes and its history do not beat
                // alpha together
                if (!gives_chk && left < CAPTURE_FUT_DEPTH && eval_tells
                    && eval + CAPTURE_FUT_BASE + CAPTURE_FUT_PLY * left + CAPTURE_FUT_VICTIM[captured_pt]
                       + CAPTURE_FUT_HIST * cap_hist / 1024 <= alpha) {
                    g_stats.futility_prunes++;
                    return false;
                }
                // A capture or a quiet check goes when it loses more by exchange than its depth and history allow. Not
                // where it gives up our last piece while we stand worse than a draw, which may lead to stalemate
                const PieceType pt = piece_type_of(mover);
                const bool may_stalemate = alpha < VALUE_DRAW && own_pieces == 1 && pt != PAWN && pt != KING;
                if (!may_stalemate
                    && !pos.see_ge(m, Value(-(CAPTURE_EXCHANGE * depth + CAPTURE_EXCHANGE_HIST * cap_hist / 1024)))) {
                    g_stats.futility_prunes++;
                    return false;
                }
            } else if (!(pv_node && ss->on_line)) {
                // Any other quiet move goes when what the replies and the pawn structure say of it is too bad for the
                // depth. A PV node on the last finished iteration's line prunes none, so it cannot lose the reply that
                // iteration rested on. Known from Stockfish (ZlomenyMesic, 2026)
                const int context = (QUIET_ONE_PLY * quiet_hist.one_ply + QUIET_TWO_PLY * quiet_hist.two_ply
                                     + QUIET_PAWNS * pawn_row[int(mover)][int(m.to())]) / 1024;
                if (!ko.hist_prune && context < -QUIET_HIST_FLOOR * depth) {
                    g_stats.history_prunes++;
                    return false;
                }
                // Its whole history then moves the depth it is judged at, most at depths 8 and 9
                const int n = std::min(depth, QUIET_HIST_DEPTH_MAX);
                left += (context + QUIET_MAIN * quiet_hist.main / 1024)
                      / (QUIET_HIST_PLY + QUIET_HIST_CURVE * (n - 9) * (n - 8));
                // It goes when the eval and a margin do not beat alpha. That sum is the most the move is worth, so the
                // node still claims an upper bound
                if (left < QUIET_FUT_DEPTH && eval_tells) {
                    const int sum = eval + QUIET_FUT_BASE + QUIET_FUT_PLY * left + (eval > alpha ? QUIET_FUT_ABOVE : 0);
                    if (sum <= alpha) {
                        g_stats.futility_prunes++;
                        best_value = std::max(best_value, Value(sum));
                        return false;
                    }
                }
                // And when it loses more by exchange than that depth allows. The squared plies stop ten short of a pawn
                // at depth 3, so from there on it is a pawn at least, as in Stockfish
                const int plies = std::max(left, 0);
                const int may_lose = std::max(QUIET_EXCHANGE * plies * plies,
                                              plies >= QUIET_EXCHANGE_PAWN ? int(PAWN_VALUE) : 0);
                if (!ko.qsee && !pos.see_ge(m, Value(-may_lose))) {
                    g_stats.futility_prunes++;
                    return false;
                }
            }
        }

        // Extensions: what the singular test gave the hash move, and a ply where nothing else extends in a long run of
        // checks, whose moves LMR would reduce as late ones
        int ext_count = m == tt_move ? singular_extension : 0;
        if (ext_count > 0) g_stats.singular_extensions++;
        if (ss->forced_ply_count >= 3 && ext_count == 0 && depth >= 4) ext_count++;
        ext_count = std::min(ext_count, past_path_cap ? 0 : gain_max);
        // Every full-depth search keeps the extension
        const int full_depth = depth - 1 + ext_count;

        // The depth of the move's first search. From depth 2 every move after the first is reduced, checks, captures
        // and promotions too, by one sum in 1024ths of a ply, and the first move of a non-PV node reads it as well. The
        // shape is Stockfish's, its terms that read an eval, a correction, a history or a piece are in our units: more
        // at cut nodes by Marco Costalba (2013) and there without a hash move by candirufish (2023), less on the PV by
        // MJZ1977 (2019), the hash move and the history of captures by VoyagerOne (2017 and 2016), the child's cutoffs
        // by candirufish (2022), a move searched deeper by Michael Chaly (2021), the correction by Shawn Xu (2024), the
        // scale at all nodes by Stefan Geschwentner (2025), alpha less the eval by Adarsh Das (2026) and the bound by
        // the root's depth by Joost VandeVondele (2026). The chessprogramming wiki describes the product of logarithms
        const bool reduced = depth >= 2 && moves_played > 0;
        // The move's record, which that sum takes off: what its histories say of it, and for a capture what it takes.
        // The child reads it too, whether the move is reduced or not
        const int record = is_quiet ? (LMR_MAIN * quiet_hist.main + LMR_ONE_PLY * quiet_hist.one_ply
                                       + LMR_TWO_PLY * quiet_hist.two_ply) / 1024 * LMR_HISTORY / 100
                         : m.is_capture() ? LMR_VICTIM[captured_pt] * LMR_VICTIM_WEIGHT / 100
                                          + LMR_CAPTURE_HIST * cap_hist / 1024 * LMR_HISTORY / 100
                                          : 0;
        Depth new_depth = full_depth;
        if (reduced || (depth >= 2 && !pv_node)) {
            int r = rank_reduction + lmr_node_part - LMR_RANK * moves_met;
            // On the PV less again where the hash value beats alpha and where its search was as deep as this one
            if (on_pv)
                r -= (tt_bound_probed != 0 && tt_value > alpha ? LMR_HASH_ABOVE : 0)
                   + (tt_depth >= depth ? LMR_HASH_DEEP + (cut_node ? LMR_HASH_DEEP_CUT : 0) : 0);
            // More where nodes at the child's ply keep cutting, and less for the hash move where they do not
            const int child_cutoffs = (ss + 1)->cutoff_count;
            if (child_cutoffs > 1)
                r += LMR_CUTOFFS_2 + (child_cutoffs > 2 ? LMR_CUTOFFS_3 : 0) + (all_node ? LMR_CUTOFFS_ALL : 0);
            else if (m == tt_move)
                r -= LMR_HASH_MOVE;
            if (!ko.stat_score) r -= record;
            // For a quiet move how far the eval falls short of alpha
            if (is_quiet && std::abs(int(alpha)) < VALUE_TB_WIN_IN_MAX_PLY)
                r += LMR_ALPHA_GAP * std::clamp(int(alpha) - gap_eval, LMR_GAP_MIN, LMR_GAP_MAX) / 100;
            if (all_node && !ko.all_node) r += r * LMR_ALL_NODE / (LMR_ALL_PLY * depth + LMR_ALL_OFFSET);

            if (reduced) {
                // The sum's whole plies shallower, or up to LMR_DEEPER deeper, and a ply deeper again at a PV node.
                // The plies added share gain_max with the extensions and end at twice the iteration's depth and at the
                // path cap, so no line grows without end
                const bool may_deepen = ss->ply < 2 * iter_depth && !past_path_cap;
                const int most = may_deepen ? std::clamp(gain_max - ext_count, 0, LMR_DEEPER) : 0;
                new_depth = std::max(1, full_depth + std::min(-r / LMR_PLY, most)) + (pv_node ? 1 : 0);
                g_stats.lmr_total++;
            } else if (!ko.step19) {
                // The first move loses up to two plies. In practice a guess at a cut node does and a hash move does not
                if (tt_move == MOVE_NONE) r += LMR_FIRST_NO_HASH;
                new_depth -= (r > LMR_FIRST ? 1 : 0) + (r > LMR_FIRST + LMR_FIRST_SECOND && full_depth > 2 ? 1 : 0);
            }
        }

        // The child reads the move, its piece, its place among the legal moves met, its record and its reduction (the
        // hindsight rule), which leaves the extensions out and is below 0 for a move searched deeper
        note_move(worker, ss, pos.is_check(), m, mover, cap_entry);
        ss->move_count = moves_met;
        ss->record = record;
        ss->reduction = reduced ? full_depth - new_depth : 0;

        if (!pos.do_move(m)) {
            return false;
        }
        prefetch_eval_cache(pos.key());
        const uint64_t sc_from = local_nodes;

        Value value;
        if (reduced) {
            // LMR: reduced zero-window search. Its child is an expected cut node, at a cut node too: a cut node whose
            // first move did not cut is acting as an all node, and an all node's children are cut nodes (Knuth and
            // Moore's node types, as the chessprogramming wiki gives them)
            value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, new_depth, true);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return false;
            }
            // A reduced move that beats alpha is searched again unreduced
            // with a zero window. Its depth follows the reduced score: far
            // above the current best earns a ply more, barely above it a
            // ply less. Only a PV node whose score lands inside (alpha, beta)
            // then pays for the full window, as a PV child.
            ss->reduction = 0;   // the re-search is not a reduced child: the child's hindsight rule reads this
            if (value > alpha) {
                g_stats.lmr_researches++;
                const int r_depth = full_depth
                                  + (!ko.deeper && new_depth < full_depth && value > best_value + RESEARCH_DEEPER ? 1 : 0)
                                  - (!ko.deeper && value < best_value + RESEARCH_SHALLOWER ? 1 : 0);
                // Not at a depth the reduced search already ran, and not after one
                // that was not shallower than the full depth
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
            // PVS: zero-window scout search for non-first moves at depth 1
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
            // First move: full window search. At a non-PV node the child is
            // the opposite node type
            value = -search_worker(pos, ss + 1, -beta, -alpha, new_depth, all_node);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return false;
            }
        }

        pos.undo_move(m);
        if (sc_now && m == tt_move) {
            ++sing_count.ttn[sc_band][sc_out];
            sing_count.ttnodes[sc_band][sc_out] += local_nodes - sc_from;
            sing_count.raised[sc_band][sc_out] += value > alpha;
            sing_count.cut[sc_band][sc_out] += value >= beta;
            sc_now = false;
        }

        moves_played++;
        if (is_quiet) g_stats.quiets_searched++;
        else g_stats.captures_searched++;

        // A move that raises alpha without a cutoff did not fail, so neither list below takes it (Stockfish's rule)
        const bool raised = value > alpha && value < beta;

        // Track quiet moves for history gravity
        if (is_quiet && quiet_count < 64 && !raised) {
            quiets_searched[quiet_count++] = m;
        }

        // Track captures for capture history malus
        if (!is_quiet && captured_pt != PT_NONE && capturesSearched_count < 64 && !raised) {
            capturesSearched[capturesSearched_count] = m;
            capturesSearched_count++;
        }

        if (value > best_value) {
            best_value = value;
            best_move_found = m;

            if (value > alpha) {
                alpha = value;
                keep_line(worker, ss, m);
                // Once a move raised alpha without a cutoff, the other moves of a PV node are searched shallower. The
                // rule is Stockfish's (Stephane Nicolet, 2022)
                if (value < beta && depth >= RAISED_MIN_DEPTH && depth < RAISED_MAX_DEPTH
                    && std::abs(int(value)) < VALUE_TB_WIN_IN_MAX_PLY)
                    depth -= RAISED_PLIES;

                if (value >= beta) {
                // One cutoff more at this ply, unless a non-PV node had it from a move extended by two plies or more
                ss->cutoff_count += pv_node || ext_count < 2 ? 1 : 0;

                // The node returns, stores and teaches the value drawn toward beta, by half at depth 1 and less the
                // deeper it is, but not near the known wins. Known from Stockfish (Michael Chaly, 2024)
                if (std::abs(int(value)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN)
                    best_value = value = (value * depth + beta) / (depth + 1);

                teach_node(m, is_quiet, value);

                // An excluded (singular verification) node searched a different
                // move set than its key describes: it must not write the entry.
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move
                    && TT.should_store(tte, found, depth + sp.tt_store_slack)) {
                    tte->save(pos.key(), value_to_tt(value, ss->ply), ss->on_pv, BOUND_LOWER, depth, m, tt_store_eval,
                              TT.generation());
                }
                // A cutoff proves the node is worth at least `value`. Above the
                // static eval, that says the eval was too low here, so cut nodes
                // teach the correction history too, not only fail-low ends.
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move && !pv_node
                    && !pos.is_check() && !m.is_capture() && value > eval && !known_eg
                    && std::abs(value) < VALUE_KNOWN_WIN && std::abs(eval) < VALUE_KNOWN_WIN
                    && depth >= 2) {
                    update_all_corrections(pos, ss, depth, value - eval);
                }
                if (moves_played == 1) g_stats.first_move_cutoffs++;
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
            if (!stop.load(std::memory_order_relaxed)) {
                g_stats.pmg_tt_cutoffs++;
                return best_value;
            }
        }
    }

    // ========================================
    // PHASE 2: Good captures + promotions
    // Bad captures, which lose too much by exchange, deferred to Phase 4 (after quiets)
    // ========================================
    MoveStorage<64> bad_storage;
    ScoredMove* const bad_captures = bad_storage.data();
    int bad_cap_count = 0;
    {
        MoveStorage<MAX_MOVES> capture_storage;
        ScoredMove* const captures = capture_storage.data();
        ScoredMove* cap_end = generate<MOVES_CAPTURES>(pos, captures);
        g_stats.captures_generated += (cap_end - captures);

        // For the capture check bonus
        Square cap_opp_ksq = pos.king_sq(Color(pos.side_to_move() ^ 1));

        // A capture is ordered by the piece it takes and its history alone. It is a good one when it loses no more by
        // exchange than those two allow, so a sacrifice that has worked goes early and an even trade that never does
        // waits. Both are known from Stockfish (VoyagerOne, 2022), and the bar from Viridithas too. A good one that
        // gives check gets a bonus
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched in Phase 1, skip
            } else if (m.is_promotion()) {
                score = 1800000 + m.promotion_type() * 10000;
            } else {
                // EP target square is empty, the victim is a pawn
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                PieceType attacker = pos.piece_type_on(m.from());
                const int cap_hist = *capture_entry(m);
                const int order = ORDER_VICTIM[captured] + cap_hist;
                const int may_lose = GOOD_CAPTURE_VICTIM[captured] + GOOD_CAPTURE_HIST * cap_hist / 1024;
                if (pos.see_ge(m, Value(-may_lose))) {
                    score = 1500000 + order;
                } else {
                    // Bad capture: defer to Phase 4 (after quiets)
                    if (bad_cap_count < 64) {
                        bad_captures[bad_cap_count].move = m;
                        bad_captures[bad_cap_count].value = order;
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

    // Phase 4's loop, the best bad capture first. Phase 3 may run it early, and phase 4 then finds none left. Returns
    // true on a beta cutoff
    auto search_bad_captures = [&]() -> bool {
        const int count = std::exchange(bad_cap_count, 0);
        for (int i = 0; i < count; ++i) {
            if (stop.load(std::memory_order_relaxed)) return false;
            std::swap(bad_captures[i], *best_scored(bad_captures + i, bad_captures + count));
            if (search_move(bad_captures[i].move, false) && !stop.load(std::memory_order_relaxed)) return true;
        }
        return false;
    };

    // PHASE 3: Quiet moves (only if no cutoff from good captures, and not once
    // late move pruning's count is reached)
    // ========================================
    if (!quiet_moves_done()) {
        g_stats.pmg_quiet_generated++;
        // The rows that the order alone reads, and none of them in check: what is known of the moves after those three,
        // four and six plies back, the side to move's half of the pawn structure's row, and the low-ply history's at
        // plies 1 to 3. Every row loads while the moves are generated
        const bool in_check = pos.is_check();
        const int16_t (&three_ply)[6][64] = replies_to(ss, 3).one_ply;
        const int16_t (&four_ply)[6][64] = replies_to(ss, 4).two_ply;
        const int16_t (&six_ply)[6][64] = replies_to(ss, 6).two_ply;
        const Piece our_pawn = make_piece(stm, PAWN);   // the first of our six pieces
        const int16_t (*const pawns)[64] = &pawn_row[our_pawn];
        const int16_t (*const low_ply)[64] = ss->ply >= 1 && ss->ply <= 3 ? &worker->low_ply_history[ss->ply][our_pawn]
                                                                          : no_replies.two_ply;
        prefetch_row(rows.one_ply);
        prefetch_row(rows.two_ply);
        if (!in_check) {
            prefetch_row(three_ply);
            prefetch_row(four_ply);
            prefetch_row(six_ply);
            prefetch_row(pawns);
        }

        MoveStorage<MAX_MOVES> quiet_storage;
        ScoredMove* const quiets = quiet_storage.data();
        ScoredMove* quiet_end = generate<MOVES_QUIETS>(pos, quiets);
        g_stats.quiets_generated += (quiet_end - quiets);

        // A quiet move's score sums its histories, its worth where it leaves a square that a lesser piece attacks, the
        // same taken off where it enters one, and a fixed amount for a direct check that loses little by exchange.
        // Known from Stockfish: Michael Chaly (leaving, 2022), rn5f107s2 (entering, 2023) and mstembera (checks, 2022).
        // In check it is evasion_history alone. The squares a lesser piece attacks, by the type of the piece that moves:
        const Color them = Color(stm ^ 1);
        const Bitboard occ = pos.pieces();
        Bitboard lesser[6] = {};
        if (!in_check) {
            lesser[KNIGHT] = lesser[BISHOP] = lesser[ROOK] = pawn_attacks_bb(them, pos.pieces(them, PAWN));
            for (Bitboard b = pos.pieces(them, KNIGHT); b;) lesser[ROOK] |= knight_attacks_bb(pop_lsb(b));
            for (Bitboard b = pos.pieces(them, BISHOP); b;) lesser[ROOK] |= bishop_attacks_bb(pop_lsb(b), occ);
            lesser[QUEEN] = lesser[ROOK];
            for (Bitboard b = pos.pieces(them, ROOK); b;) lesser[QUEEN] |= rook_attacks_bb(pop_lsb(b), occ);
            if (!check_squares) check_squares.emplace(pos);
        }
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            const Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched
            } else if (in_check) {
                score = evasion_history(rows, pos.piece_type_on(m.from()), m);
            } else {
                const PieceType pt = pos.piece_type_on(m.from());
                const int to = int(m.to());
                score = combined_history(quiet_history(rows, pt, m)) + low_ply[pt][to]
                      + (three_ply[pt][to] + four_ply[pt][to] + six_ply[pt][to]) * ORDER_TWO_PLY / 100
                      + pawns[pt][to] * ORDER_PAWNS / 100;
                if (!ko.threat && (lesser[pt] & square_bb(m.from()))) score += ORDER_LESSER[pt];
                if (!ko.threat && (lesser[pt] & square_bb(m.to()))) score -= ORDER_LESSER[pt];
                if ((check_squares->from[pt] & square_bb(m.to())) && pos.see_ge(m, Value(-ORDER_CHECK_LOSS)))
                    score += ORDER_CHECK;
            }
            it->value = score;
        }

        // Pick-best through quiets
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            if (quiet_moves_done()) {
                g_stats.lmp_prunes += quiet_end - it;
                break;
            }

            // Pick best remaining
            std::swap(*it, *best_scored(it, quiet_end));

            // Skip TT move (already searched in Phase 1)
            if (it->move == tt_move) continue;   // not by its -1 mark: a quiet's history can be -1 too

            // The worst quiet moves come after the bad captures, which count among the moves met. Known from Stockfish
            // (mstembera, 2024)
            if (bad_cap_count > 0 && it->value < ORDER_LATE_QUIET) {
                if (search_bad_captures()) return best_value;
                if (quiet_moves_done()) {
                    g_stats.lmp_prunes += quiet_end - it;
                    break;
                }
            }

            if (search_move(it->move, true)) {
                if (!stop.load(std::memory_order_relaxed)) {
                    g_stats.pmg_quiet_cutoffs++;
                    return best_value;
                }
            }
        }
    }

    // ========================================
    // PHASE 4: Bad captures, deferred from Phase 2
    // Search after quiets: many will be pruned by cutoffs from earlier phases
    // ========================================
    if (search_bad_captures()) return best_value;

    // Checkmate/stalemate detection: only when NO legal moves exist
    if (moves_met == 0 && !stop.load(std::memory_order_relaxed)) {
        // In a singular verification search the excluded TT move was the only
        // legal move: that move is singular, the position is no mate or stalemate.
        if (ss->excluded_move) return alpha;
        if (pos.is_check()) {
            return -VALUE_MATE + ss->ply;
        }
        return VALUE_DRAW - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
    }

    // No legal move could be made (do_move refuses one when its state stack is full): the eval, never -INFINITE
    if (moves_played == 0 && !stop.load(std::memory_order_relaxed)) return eval;

    // Where every move failed low, the opponent's move that led here was probably good, so the position joins the line
    // and takes its parent's PV flag before it is stored. A singular verification does it too, and a node whose hash
    // move is singular then has the flag for its moves. Known from Stockfish (MJZ1977, 2020, and Stefan Geschwentner,
    // 2025)
    if (best_value <= original_alpha && (ss - 1)->on_pv) ss->on_pv = true;

    // A stopped search's result is incomplete and is not stored.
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
            tte->save(pos.key(), value_to_tt(best_value, ss->ply), ss->on_pv, bound, depth,
                      bound == BOUND_UPPER ? MOVE_NONE : best_move_found, tt_store_eval, TT.generation());

        // A PV node that ends in its window was decided too, by the last move that raised alpha (Stockfish's rule). An
        // underpromotion, which is generated among the quiet moves and learns as one from a cutoff, does not here
        if (bound == BOUND_EXACT && best_move_found != MOVE_NONE)
            teach_node(best_move_found, !best_move_found.is_capture() && !best_move_found.is_promotion(), best_value);

        // Where every move failed low, the opponent's move that led here held, and its own side's tables learn it. A
        // capture earns a fixed step. A quiet move earns more with the depth and with how much better it did than
        // expected: its record was bad, it came late among its node's legal moves, or the value here lies well below
        // the static eval of this node or of its own. At shallow depth it takes one of those to earn more than the
        // fixed part of a reply. The rule is Stockfish's (VoyagerOne, 2015, Michael Chaly, 2023, and Daniel Monroe,
        // 2025)
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        if (bound == BOUND_UPPER && prev_move != MOVE_NONE && prev_pc != NO_PIECE) {
            if (prev_move.is_capture()) {
                history_step(*(ss - 1)->capture_entry, HELD_CAPTURE);
            } else if (!prev_move.is_promotion()) {
                // The parent's own static eval counts unless it was in check, or is a root's that is not known
                const bool parent_eval_known = ss->ply >= 1 - root_reach && (ss - 1)->forced_ply_count == 0;
                int weight = HELD_OFFSET + std::min(HELD_PLY * depth, HELD_PLY_MAX)
                           - HELD_RECORD * (ss - 1)->record / 1000;
                if ((ss - 1)->move_count >= HELD_LATE_RANK) weight += HELD_LATE;
                if (!pos.is_check() && best_value <= eval - HELD_EVAL_GAP) weight += HELD_BELOW_EVAL;
                if (parent_eval_known && best_value <= -(ss - 1)->static_eval - HELD_PARENT_GAP)
                    weight += HELD_BELOW_PARENT;
                const int gain = std::clamp(HELD_BONUS_PLY * depth - HELD_BONUS_OFFSET, 0, HELD_BONUS_MAX)
                               * std::max(0, weight) * HELD_STEP / 100;
                if (gain > 0) {
                    teach_quiet(worker, ss - 1, (ss - 1)->forced_ply_count > 0, prev_pc, prev_move,
                                gain * HELD_MAIN / 10000, gain * HELD_ONE_PLY / 10000, gain * HELD_TWO_PLY / 10000);
                    // The pawn structure is the one it was played in, unless a pawn made it
                    if (piece_type_of(prev_pc) != PAWN)
                        history_step(pawn_row[int(prev_pc)][int(prev_move.to())], gain / 10 * HELD_PAWNS / 1000);
                } else if (ReplyRows& r = replies_to(ss - 1, 1); &r != &no_replies) {
                    // Most failing nodes are shallow and give the fixed part alone, so no other table is touched there
                    history_step(r.one_ply[piece_type_of(prev_pc)][int(prev_move.to())], REPLY_FIXED);
                }
            }
        }

        // Every move failed low here, so best_value is only an upper bound: it
        // proves the eval too high when below it and nothing when above. The
        // best move is only the least bad, so whether it captures says nothing.
        if (!pv_node && !pos.is_check() && best_value < eval && !known_eg
            && abs(best_value) < VALUE_KNOWN_WIN && abs(eval) < VALUE_KNOWN_WIN
            && moves_played > 0 && depth >= 2) {
            update_all_corrections(pos, ss, depth, best_value - eval);
        }
    }

    return best_value;
}

} // namespace

// A ponder or infinite search ends on the GUI's word only (UCI: "do not exit
// the search in ponder mode, even if it's mate"). A reply ready early (the
// depth limit, a forced mate, a book move) waits here for ponderhit or stop.
// After a ponderhit an infinite search still waits for stop.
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
// then captures by MVV-LVA, promotions, and quiet moves by history. The main
// thread and every helper order their roots this way.
static void order_root_moves(const Position& pos, ScoredMove* moves, ScoredMove* end, int depth,
                             Move pv_move, const SearchWorker* w) {
    for (ScoredMove* it = moves; it != end; ++it) {
        Move m = it->move;
        int score = 0;

        // The previous iteration's best move goes first
        if (depth > 1 && m == pv_move) {
            score = 2000000;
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
        // Quiet moves: by history
        else {
            Piece pc = pos.piece_on(m.from());
            if (pc != NO_PIECE) score = w->history[int(color_of_piece(pc))][int(m.from())][int(m.to())];
        }

        it->value = score;
    }

    // Stable, so equal scores keep the generation order: std::sort orders ties
    // differently in libc++ and libstdc++, and the trees would differ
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

// The plies a late quiet root move without check loses in its first search, after `rank` others were searched
static int root_reduction(int depth, int rank) {
    const auto scaled_log = [](int n) { return n > 0 ? int(ROOT_LOG * std::log(double(std::min(n, 63)))) : 0; };
    return std::clamp((scaled_log(depth) * scaled_log(rank) - ROOT_OFFSET) / LMR_PLY, 0, std::max(depth - 1, 0));
}

// One root iteration at `depth`: the aspiration loop around a root PVS. The
// main thread and every helper run it, so a helper's hash entries are the ones
// the main thread probes for.
static RootIteration root_iteration(Position& pos, ScoredMove* moves, ScoredMove* end, int depth,
                                    Value alpha, Value beta, int aspiration_delta) {
    RootIteration r;
    int fail_high_streak = 0;
    iter_depth = depth;
    sel_depth = 0;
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
        // A run of fail highs never takes the re-search below depth 1 (the
        // depth-1 iteration itself searches the root's children at depth 0)
        asp_depth = std::max(asp_depth, std::min(depth - 1, 1));

        // The nodes at ply 0 read the cutoffs of ply 1 and count their own null move cuts, both of which every other
        // node clears for the plies below it
        worker->stack[2].cutoff_count = 0;
        worker->stack[1].null_cuts = 0;

        // Search all root moves with current bounds
        int root_moves_searched = 0;
        Value running_alpha = alpha;  // PVS window only, NOT the aspiration bound

        for (ScoredMove* it = moves; it != end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;
            if (check_time()) break;

            // The root's stack entry holds the move it searches, as every
            // node's entry holds its move, for the replies' histories
            note_move(worker, &worker->stack[0], pos.is_check(), it->move, pos.piece_on(it->move.from()),
                      CaptureEntries{worker, pos}(it->move));
            worker->stack[0].move_count = root_moves_searched + 1;
            const bool late_quiet = root_moves_searched >= ROOT_RANK && !it->move.is_capture()
                                    && !it->move.is_promotion() && !move_gives_check(pos, it->move);
            const int reduction = late_quiet ? root_reduction(asp_depth, root_moves_searched) : 0;
            if (!pos.do_move(it->move)) continue;
            uint64_t nodes_before_move = nodes.load(std::memory_order_relaxed);

            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(it->move);
                break;
            }

            Value value;
            // PVS: first move gets full window, rest get zero-window scout
            if (root_moves_searched == 0) {
                value = -search_worker(pos, worker->stack + 1, -beta, -running_alpha,
                                       asp_depth, false);
            } else {
                // Zero-window scout search. A late quiet move's goes fewer plies deep first, which the hindsight rule
                // of the reply reads in the root's entry, and a second one at full depth only when that beats the
                // best. Known from Stockfish (Tord Romstad, 2009), and Hobbes and Ethereal reduce at the root too
                worker->stack[0].reduction = reduction;
                value = -search_worker(pos, worker->stack + 1, -running_alpha - 1, -running_alpha,
                                       asp_depth - reduction, true);
                worker->stack[0].reduction = 0;
                if (reduction > 0 && value > running_alpha)
                    value = -search_worker(pos, worker->stack + 1, -running_alpha - 1, -running_alpha,
                                           asp_depth, true);
                // A stopped scout's value is not used
                if (stop.load(std::memory_order_relaxed)) {
                    pos.undo_move(it->move);
                    break;
                }
                // Re-search with full window only if scout found something better
                if (value > running_alpha && value < beta) {
                    value = -search_worker(pos, worker->stack + 1, -beta, -running_alpha,
                                           asp_depth, false);
                }
            }

            // Nor is a stopped search's
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(it->move);
                break;
            }

            pos.undo_move(it->move);
            root_moves_searched++;

            // No clock check here: it would throw away the move just finished.
            // The check at the top of the loop stops before the next one.

            // Track node effort per root move
            uint64_t nodes_spent_on_move = nodes.load(std::memory_order_relaxed) - nodes_before_move;

            if (value > r.best_value) {
                r.best_value = value;
                r.best_move = it->move;
                r.nodes_on_best = nodes_spent_on_move;
            }
            if (value > running_alpha) {
                running_alpha = value;
                keep_line(worker, &worker->stack[0], it->move);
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
            // Fail low: widen downward and pull beta halfway down, but not below
            // the old alpha, since the fail-low refuted nothing above it
            fail_high_streak = 0;
            const Value old_alpha = alpha;
            alpha = std::max(Value(-VALUE_INFINITE),
                             Value(r.best_value - aspiration_delta));
            beta = Value((int(alpha) + int(beta)) / 2);
            if (beta < old_alpha) beta = old_alpha;
            aspiration_delta += aspiration_delta / 2;
        } else if (r.best_value >= beta) {
            // Fail high: widen upward (raise beta only, keep alpha)
            r.proven_move = r.best_move;
            r.proven_value = r.best_value;
            fail_high_streak++;
            // The move that failed high leads the re-search
            for (ScoredMove* it = moves + 1; it != end; ++it)
                if (it->move == r.best_move) { std::rotate(moves, it, it + 1); break; }
            beta = std::min(Value(VALUE_INFINITE),
                            Value(r.best_value + aspiration_delta));
            aspiration_delta += aspiration_delta / 2;
        } else {
            // Score inside window: accept result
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

// Ages a worker that persists across searches: the main history keeps
// HISTORY_KEEP of itself and the low-ply history starts again. The other
// histories keep all they know, since the gravity formula decays them within
// each search. Known from Stockfish
static void begin_worker_search(SearchWorker* w) {
    for (auto& by_from : w->history)
        for (auto& by_to : by_from)
            for (int16_t& entry : by_to) entry = int16_t(entry * HISTORY_KEEP / 1024);
    fill_history(w->low_ply_history, START_LOW_PLY);
}

// The search stack of a new search: stack[0] is the root's entry at ply -1 (it
// holds the root move being searched), stack[1] the root moves' children at
// ply 0
static void init_stack(SearchWorker* w, const Position& pos) {
    for (int i = 0; i < MAX_PLY_PLUS_6; ++i) {
        w->stack[i].ply = i - 1;
        w->stack[i].current_move = MOVE_NONE;
        w->stack[i].moved_piece = NO_PIECE;
        w->stack[i].replies = &no_replies;
    }
    w->stack[0].on_pv = w->stack[0].on_line = true;
    w->followed_line[0] = MOVE_NONE;   // no iteration has finished yet
    set_root_eval(pos, &w->stack[0]);
}

// The last iteration the search may start: "go depth", else MAX_PLY. "go mate
// N" sets no depth: a selective search's nominal depth does not bound the
// mates it can prove (a limit of 2N + 4 plies missed a mate in 2 on
// kbK5/pp6/1P6/8/8/8/8/R7 w at depth 8), so it searches until an iteration
// proves a mate in N (mate_proven) or the GUI stops it.
static int depth_limit() {
    return budget.max_depth == 0 ? MAX_PLY : budget.max_depth;
}

// "go mate N": v proves a mate in N moves or fewer for the side to move (the
// move count its info line prints)
static bool mate_proven(Value v) {
    return budget.mate > 0 && v >= VALUE_MATE_IN_MAX_PLY && v < VALUE_INFINITE
        && (VALUE_MATE - v + 2) / 2 <= budget.mate;
}

// Lazy SMP helper: the main thread's iterative deepening without its clock
// decisions or output. A helper never starts an iteration below the main
// thread's depth (that tree is in the hash table already). Odd-numbered helpers
// run one ply ahead of it, even ones at its depth.
static void helper_thread_func(Position& pos_copy, int thread_id) {
    // Seed this thread's NNUE accumulator (each thread has its own, which holds its last search's positions).
    if (nnue::loaded()) nnue::refresh(pos_copy);
    SearchWorker* w = helper_workers[thread_id];   // persistent (search() made it)
    worker = w;
    local_nodes = 0;
    last_reported_nodes = 0;
    begin_worker_search(w);
    init_stack(w, pos_copy);

    Move prev_best = MOVE_NONE;
    Value prev_value = -VALUE_INFINITE;
    const int effective_depth = depth_limit();

    for (int d = 1; d <= effective_depth; ) {
        if (stop.load(std::memory_order_relaxed)) break;

        // The main thread's aspiration window around this helper's last score
        Value alpha = -VALUE_INFINITE;
        Value beta = VALUE_INFINITE;
        const int aspiration_delta = SPSAParams::get().aspiration_delta;
        if (d >= 4 && prev_value > -VALUE_KNOWN_WIN && prev_value < VALUE_KNOWN_WIN) {
            alpha = std::max(Value(-VALUE_INFINITE), Value(prev_value - aspiration_delta));
            beta = std::min(Value(VALUE_INFINITE), Value(prev_value + aspiration_delta));
        }

        ScoredMove moves[MAX_MOVES];
        ScoredMove* end = generate_root_moves(pos_copy, moves);
        order_root_moves(pos_copy, moves, end, d, prev_best, w);
        const RootIteration r = root_iteration(pos_copy, moves, end, d, alpha, beta, aspiration_delta);
        if (stop.load(std::memory_order_relaxed)) break;

        // No root hash entry: the root is never searched, so only the main
        // thread's PV print reads that entry, and a helper's deeper one would
        // start the printed PV with a move the main thread does not play.
        if (r.best_move != MOVE_NONE) {
            prev_best = r.best_move;
            prev_value = r.best_value;
            std::ranges::copy(w->best_line[0], w->followed_line);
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
    // search starts: clearing them here would lose a "stop" sent right after "go".
    depth1_done.store(false, std::memory_order_relaxed);
    nodes = 0;
    tb_hits = 0;
    local_nodes = 0;
    last_reported_nodes = 0;
    g_stats = SearchStats{};

    // Track search start time for time management. While pondering the own
    // clock has not started, and take_ponderhit() starts it.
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
        // No legal moves for us: we are checkmated or stalemated
        bool is_checkmate = pos.is_check();
        if (is_checkmate) {
            uci_safe_output("info depth 1 score mate 0 nodes 0 nps 0\n");
        } else {
            uci_safe_output("info depth 1 score cp 0 nodes 0 nps 0\n");
        }

        return MOVE_NONE;
    }
    // The moves the search may play: "go searchmoves" can allow fewer (the
    // reply is forced when it allows one, and the fallback move comes from them)
    initial_end = searchmoves_filter(initial_moves, initial_end);
    // The endgame tables: nodes probe them, and a root in them ranks its moves
    // (tb_rank_root). Ranked by DTZ, the search needs no probes. Ranked by WDL,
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
    // A forced reply gains nothing from thought
    const bool single_reply = (tb_root_count >= 0 ? tb_root_count : int(initial_end - initial_moves)) == 1;
    past_soft_limit = false;

    // Age TT authority: each new "go" discounts entries from earlier searches
    TT.ensure_allocated();
    TT.begin_search();

    // Reuse or create persistent main worker (history persists across searches)
    if (!main_search_worker) {
        main_search_worker = new_worker();
    }
    worker = main_search_worker;
    init_stack(worker, pos);

    // Time management comes before the helpers are spawned: check_time() polls
    // max_time on every node, so every worker must start with this search's
    // budget, not the previous one's.
    note_clock(pos, budget);
    if (budget.on_clock()) {
        // In 64 bits: the clock, the increment and the moves to go each reach
        // the int range, and the sums and products below pass it from a few
        // hours of clock on (target * 116 from 5.1 hours). The budgets are
        // held to the clock at the end, so they fit the int limits exactly.
        const int64_t time_left = std::max(0, budget.clock_ms);
        const int64_t time_inc  = std::max(0, budget.increment_ms);
        const int64_t overhead  = std::max(0, params.move_overhead_ms);
        const int move_no = pos.game_ply() / 2 + 1;
        int64_t ideal = 0, maximum = 0;

        if (budget.moves_to_go > 0 && params.time_moves_to_go > 0) {
            // Moves to go: the clock above a small reserve (it refills after
            // this block, 0.1 s at the default overhead) spread over the
            // value-weighted horizon to the block's last move, plus 90% of
            // any increment. Before the last move of the block, one move takes
            // at most 2/3 of the excess.
            const int64_t mtg    = std::max(1, budget.moves_to_go);
            const int64_t excess = std::max<int64_t>(0, time_left - overhead - std::max<int64_t>(100, 3 * overhead));
            const int64_t target = int64_t(excess / value_horizon(move_no, move_no + mtg - 1)) + time_inc * 9 / 10;
            const int64_t hard   = (mtg > 1 ? excess * 2 / 3 : excess) + time_inc * 9 / 10;
            ideal   = std::min(target * 116 / 100, hard);
            maximum = std::min(hard, std::max(ideal * 2, time_inc + 50));
        } else if (budget.moves_to_go > 0) {
            const int64_t mtg = std::max(1, budget.moves_to_go);
            ideal   = time_left / mtg + time_inc - overhead;
            maximum = time_left / std::max<int64_t>(1, mtg / 2) + time_inc - overhead;
        } else if (time_inc == 0 && params.time_zero_inc > 0) {
            // No increment: the clock above a reserve spread over the
            // value-weighted horizon to the end of the game. The reserve pays
            // for a long game's tail at about 12 ms a move: 1 s, or 30 move
            // overheads if more. With lag (TimeLag) the moves still expected
            // pay it first (lag x moves_horizon()), and the tail reserve grows
            // to 1 s x (12 + lag) / 12.
            const int lag        = params.time_lag > 0 ? lag_estimate() : 0;
            const int64_t tail   = std::max<int64_t>({1000, 30 * overhead, 1000 * (12 + lag) / 12});
            const int64_t excess = std::max<int64_t>(0, time_left - overhead - tail
                                                        - int64_t(lag * moves_horizon(move_no)));
            const int64_t target = int64_t(excess / value_horizon(move_no, 0));
            const int64_t hard   = excess / 2;
            ideal   = std::min(target * 116 / 100, hard);
            maximum = std::min(hard, std::max<int64_t>(ideal * 2, 50));
        } else if (time_inc > 0 && params.time_schedule > 0) {
            // Solved schedule (dynamic programming over move number and clock,
            // with a floor of ten increments). The clock above the floor is
            // spread over a horizon (in moves, x100 here) that shrinks with the
            // move number, plus 90% of the increment. The stop rule spends
            // about 0.86 of ideal_time on average, hence the 116/100.
            const int64_t excess = std::max<int64_t>(0, time_left - overhead - 10 * time_inc);
            const int horizon    = params.time_schedule == 1 ? std::max(800, 5200 - 72 * move_no)
                                                             : std::max(1000, 4200 - 120 * move_no);
            const int64_t target = excess * 100 / horizon + time_inc * 9 / 10;
            const int64_t hard   = excess / 2 + time_inc * 9 / 10;
            ideal   = std::min(target * 116 / 100, hard);
            maximum = std::min(hard, std::max(ideal * 2, time_inc + 50));
        } else {
            // Sudden death with a reserve that scales with the increment,
            // floored at time_left/6 so zero-increment formats also hold back
            // ~17% of the clock. max_time is independently capped at usable/2.
            const int64_t mtg     = 30;
            const int64_t reserve = std::max(std::min(time_left / 3, 20 * time_inc + 300), time_left / 6);
            const int64_t usable  = std::max<int64_t>(1, time_left - overhead - reserve);

            const int64_t opt_time = (usable + time_inc * mtg * 3 / 4) / mtg;
            ideal   = std::min(opt_time, usable / 3);
            maximum = std::min(usable / 2, std::max(ideal * 2, time_inc + 50));
        }

        ideal = std::max<int64_t>(10, ideal);
        maximum = std::max(ideal, maximum);
        const int64_t cap = std::max<int64_t>(1, time_left - overhead);
        ideal_time = int(std::min(ideal, cap));
        max_time   = int(std::min(maximum, cap));
    } else {
        ideal_time = 0;
        max_time = 0;
    }

    // Start the helpers for lazy SMP (after the time budget is published).
    // Their workers persist across searches like the main worker (each helper
    // clears its own per-search state as it starts), and main_depth starts at 0 so
    // no helper jumps to the previous search's depth.
    main_depth.store(0, std::memory_order_relaxed);
    if (int(helper_workers.size()) < num_threads) helper_workers.resize(num_threads, nullptr);
    for (int i = 1; i < num_threads; ++i)
        if (!helper_workers[i]) helper_workers[i] = new_worker();
    helpers_running = true;
    helper_threads.resize(num_threads - 1);   // ends those a lower Threads leaves over
    for (int i = 1; i < num_threads; ++i) {
        std::unique_ptr<SearchThread>& thread = helper_threads[i - 1];
        if (!thread) thread = std::make_unique<SearchThread>();
        auto copy = std::make_shared<Position>(pos);
        thread->run([copy, i] { helper_thread_func(*copy, i); });
    }

    begin_worker_search(worker);

    // Iterative deepening, to the requested depth or MAX_PLY
    int effective_depth = depth_limit();
    int start_depth = 1;
    int last_aspiration_attempts = 1;  // root sharpness signal for time mgmt
    // Node-effort signals of the previous finished iteration, carried across
    // the loop boundary
    uint64_t prev_depth_nodes = 0;
    uint64_t prev_best_nodes = 0;
    int last_iteration_ms = 0;  // wall time of the last completed iteration

    for (root_depth = start_depth; root_depth <= effective_depth; ++root_depth) {
        if (stop.load(std::memory_order_relaxed)) {
            break;
        }

        // Node-effort tracking for time management (published to the
        // prev_* pair at the end of the iteration)
        uint64_t nodes_at_depth_start = nodes.load(std::memory_order_relaxed);
        uint64_t nodes_spent_on_best = 0;

        // The stop rule, before a new iteration. While pondering its limit is
        // computed (a ponderhit applies it, check_time()) but nothing stops the
        // search. The limit is on thinking time, pondering included, and the
        // hard limit on the own clock, from the ponderhit.
        if (budget.on_clock() && root_depth > 1) {
            const auto now = std::chrono::steady_clock::now();
            const int elapsed = ms_between(search_start, now);
            const int own = ms_between(clock_start, now);
            const bool pondering = ponder_mode.load(std::memory_order_relaxed);
            // Solved schedules: a forced reply moves at once, and an iteration
            // that would end past the hard limit even if it took no longer
            // than the last one is not started (it would be cut off there and
            // its result thrown away)
            if (!pondering && params.time_schedule > 0
                && (single_reply || int64_t(own) + last_iteration_ms > max_time)) {
                break;
            }
            // Reduce ideal time when best move is very stable. In 64 bits, as
            // the budget is: the factors below take a clock near the int range
            // past it.
            int64_t stability_reduction = (best_move_stability >= 4) ? int64_t(ideal_time) * 3 / 5
                                        : (best_move_stability >= 3) ? int64_t(ideal_time) * 3 / 4
                                        : int64_t(ideal_time);
            if (params.time_stability > 0) {
                // Measured stop rule: the soft limit follows the square root of
                // what doubling the time gains as the best move holds (moves
                // scored by Stockfish 19). Beyond 400 cp it gains nothing.
                static constexpr int STAB_PCT[] = {240, 170, 140, 105, 90, 90, 50};
                stability_reduction = int64_t(ideal_time) * STAB_PCT[std::min(best_move_stability, 6)] / 100;
                if (std::abs(int(best_value)) > 4 * PAWN_VALUE)
                    stability_reduction /= 2;   // decided: more time changes nothing
            }
            // Node-effort: if the best move dominated the PREVIOUS
            // iteration's effort (>80%), this position is easy, so save time
            if (prev_depth_nodes > 0 && prev_best_nodes * 100 / prev_depth_nodes > 80) {
                stability_reduction = stability_reduction * 3 / 4;
            }
            // Score-drop extension: when eval drops sharply, spend more time investigating
            if (score_dropped_sharply) {
                stability_reduction = std::min<int64_t>(stability_reduction * 3 / 2, max_time);
            }
            // Sharp-root extension: repeated aspiration widening at the last
            // depth means the top moves are close
            if (last_aspiration_attempts >= 3) {
                stability_reduction = std::min<int64_t>(stability_reduction * 3 / 2, max_time);
            }
            past_soft_limit = (params.time_schedule > 0 && single_reply) || elapsed > stability_reduction;
            if (!pondering && elapsed > stability_reduction) {
                break;
            }
        }
        // Movetime: no iteration starts past 70% of the budget, but only once
        // depth 1 has finished, or a tiny budget would play an unsearched move.
        if (budget.move_time_ms && depth1_done.load(std::memory_order_relaxed)
            && !ponder_mode.load(std::memory_order_relaxed)) {
            if (ms_since(clock_start) >= int64_t(budget.move_time_ms) * 7 / 10) {
                break;
            }
        }

        // Check time before starting a new depth
        check_time();
        if (stop.load(std::memory_order_relaxed)) break;
        const int iteration_start_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - search_start).count());

        // Aspiration window around the previous depth's score, from depth 4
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
        ScoredMove* end = generate_root_moves(pos, moves);
        order_root_moves(pos, moves, end, root_depth, best_move, worker);

        // The aspiration loop with root PVS (root_iteration, which the helpers
        // run too). With MultiPV this is the first line, the others follow below.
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
                // iteration's. When it starts with another move, print the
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
            // Root sharpness for the stop rule
            last_aspiration_attempts = aspiration_attempts;
            best_value = depth_best_value;
            best_move = depth_best_move;
            // The next iteration follows this one's best line. With MultiPV that is the first line, for the others too
            std::ranges::copy(worker->best_line[0], worker->followed_line);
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

        // MultiPV: lines 2..N are the same root search over the moves no
        // earlier line took, each with a full window, so each is the best of
        // the rest. The stop rule reads the first line alone, as with one line.
        // A stop inside these lines keeps the lines already found.
        Move line_move[MAX_MOVES];
        Value line_value[MAX_MOVES];
        int lines = 0;
        if (params.multi_pv > 1 && depth_best_move != MOVE_NONE && !stop.load(std::memory_order_relaxed)) {
            for (ScoredMove* it = moves; it != end; ++it)
                if (it->move == depth_best_move) { std::swap(*moves, *it); break; }
            line_move[0] = depth_best_move;
            line_value[0] = depth_best_value;
            lines = 1;
            const int want = std::min(params.multi_pv, int(end - moves));
            while (lines < want) {
                const RootIteration line = root_iteration(pos, moves + lines, end, root_depth,
                                                          -VALUE_INFINITE, VALUE_INFINITE, aspiration_delta);
                if (stop.load(std::memory_order_relaxed) || line.best_move == MOVE_NONE) break;
                for (ScoredMove* it = moves + lines; it != end; ++it)
                    if (it->move == line.best_move) { std::swap(moves[lines], *it); break; }
                line_move[lines] = line.best_move;
                line_value[lines] = line.best_value;
                ++lines;
            }
        }

        // Flush local node count to atomic for accurate reporting
        nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
        last_reported_nodes = local_nodes;

        // Calculate elapsed time for NPS
        auto search_end = std::chrono::steady_clock::now();
        int time_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count());
        last_iteration_ms = time_ms - iteration_start_ms;

        // Send UCI info (global counter: helpers' nodes must be included).
        // The PV starts with this iteration's move rather than the root's
        // hash entry, which may hold an older search's deeper result.
        if (lines > 1) {
            const uint64_t total_nodes = nodes.load(std::memory_order_relaxed);
            for (int k = 0; k < lines; ++k)
                uci_info(pos, root_depth, line_value[k], total_nodes, time_ms, k + 1, line_move[k]);
        } else {
            uci_info(pos, root_depth, depth_best_value, nodes.load(std::memory_order_relaxed), time_ms,
                     1, depth_best_move);
        }
        last_line = {root_depth, depth_best_value, depth_best_move, false};

        // "go mate N": a finished iteration proved the mate
        if (mate_proven(depth_best_value)) break;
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
            // Move references wrong-color piece, so fall back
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
    for (const auto& thread : helper_threads) thread->wait();
    helpers_running = false;

    // This search's own time (for the next own move's lag sample) is taken
    // when its reply is released: finish_clock(), after hold_reply()

    // Keep main worker alive, so history persists for next search in same game
    worker = nullptr;

    // Search statistics are opt-in (LUMINEX_SEARCH_STATS=1): STATS info strings
    // plus one line per search appended to /tmp/luminex_game_stats.txt. Only a
    // build that counts prints them (StatCount, search.h), another would print
    // zeros.
#ifdef LUMINEX_STATS_BUILD
    static const bool search_stats = std::getenv("LUMINEX_SEARCH_STATS") != nullptr;
#else
    constexpr bool search_stats = false;
#endif
    {
        // Node distribution
        int64_t total_nodes = g_stats.main_nodes + g_stats.qs_nodes;

        // Compute key ratios for file dump
        int64_t main_search_nodes = g_stats.main_nodes;
        // First-move cutoff rate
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
                "singular_ext=%lld "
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
                (long long)g_stats.singular_extensions,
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
        ext << "info string STATS extensions: singular=" << g_stats.singular_extensions << "\n";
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

// The printed score and the win, draw and loss estimate come from an ordered logit fitted to 747,998 scored moves of
// our own 40+0.4 games (OpenBench test 554, network gen768u_01q). With u = ln(men / 32), the side to move wins at
// score x with chance 1/(1+exp((a-x)/b)) and loses with 1/(1+exp((a+x)/b)), where a and b are cubics in u. a is
// the score at which the side to move wins half its games, so a score is printed as 100 x / a, and +1.00 means a
// 50% chance to win at any material. Refit when the network changes.
struct WinModel {
    double a, b;
};

static WinModel win_model(const Position& pos) {
    const double u = std::log(std::clamp(popcount(pos.pieces()), 2, 32) / 32.0);
    return {232.2563 + u * (-227.3647 + u * (-229.0449 + u * -141.586)),
            100.9483 + u * (91.0901 + u * (70.7332 + u * 12.0163))};
}

void uci_info(const Position& pos, int depth, Value score, uint64_t node_count, int time_ms,
              int multipv, Move seed_move, bool lower_bound) {
    line_since_hit = true;
    std::string line;
    uint64_t nps = time_ms > 0 ? node_count * 1000 / uint64_t(time_ms) : 0;
    // In MultiPV mode every line names its index, the best one too (UCI: "for
    // the best move/pv add multipv 1 in the string"). With one line, none does
    const bool mpv = params.multi_pv > 1;
    const std::string mpv_tag = mpv ? std::format(" multipv {}", multipv) : "";
    const char* bound = lower_bound ? " lowerbound" : "";
    const std::string tbhits = tb::max_men() ? std::format(" tbhits {}", tb_hits.load(std::memory_order_relaxed)) : "";
    // seldepth is the deepest ply this thread's iteration reached, hashfull the hash table's use in permille (a sample
    // of its clusters), and time the milliseconds since the search started
    const std::string sel = std::format(" seldepth {}", std::max(sel_depth, depth));
    const std::string tail = std::format(" hashfull {}{} time {}", TT.hashfull(), tbhits, time_ms);
    if (tb_root_shown && std::abs(score) < VALUE_MATE_IN_MAX_PLY) score = tb_root_value;

    // Handle mate scores
    // Note: -VALUE_INFINITE is not a mate score, it means no valid search result
    if (score >= VALUE_MATE_IN_MAX_PLY && score < VALUE_INFINITE) {
        // Root moves are searched at ply 0, so a mate found at ply p is p + 1
        // plies from the root position.
        int mate_in = (VALUE_MATE - score + 2) / 2;                       // Mate in N moves
        std::format_to(std::back_inserter(line), "info depth {}{}{} score mate {}{} nodes {} nps {}{} pv", depth, sel,
                       mpv_tag, mate_in, bound, node_count, nps, tail);
    } else if (score <= -VALUE_MATE_IN_MAX_PLY && score > -VALUE_INFINITE) {
        int mate_in = -(VALUE_MATE + score + 1) / 2;                      // Being mated in N moves
        std::format_to(std::back_inserter(line), "info depth {}{}{} score mate {}{} nodes {} nps {}{} pv", depth, sel,
                       mpv_tag, mate_in, bound, node_count, nps, tail);
    } else {
        // The side to move's score on the fitted scale (win_model above). Known wins and sure table results are
        // printed as they are, far above any fitted score
        const WinModel wm = win_model(pos);
        const int score_cp = std::abs(score) < VALUE_KNOWN_WIN ? int(std::lround(100.0 * score / wm.a))
                                                               : score * 100 / PAWN_VALUE;
        std::string wdl;
        if (params.show_wdl) {
            const double win = 1.0 / (1.0 + std::exp((wm.a - score) / wm.b));
            const double loss = 1.0 / (1.0 + std::exp((wm.a + score) / wm.b));
            const int w = int(std::lround(win * 1000));
            const int l = std::min(int(std::lround(loss * 1000)), 1000 - w);
            wdl = std::format(" wdl {} {} {}", w, 1000 - w - l, l);
        }
        std::format_to(std::back_inserter(line), "info depth {}{}{} score cp {}{}{} nodes {} nps {}{} pv", depth, sel,
                       mpv_tag, score_cp, bound, wdl, node_count, nps, tail);
    }

    // The PV from the TT. A MultiPV line is seeded with its own root move.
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

void clear_correction_history() {
    // Tables live per-worker, and every worker persists across searches (the
    // main one and the helpers'), so all of them are cleared between games.
    auto clear = [](SearchWorker* w) {
        std::memset(&w->corrhist_pawn, 0, sizeof(CorrHistTable));
        std::memset(w->corrhist_nonpawn, 0, sizeof(CorrHistTable) * 2);
        std::memset(&w->corrhist_minor, 0, sizeof(CorrHistTable));
        std::memset(&w->corrhist_major, 0, sizeof(CorrHistTable));
        std::memset(&w->corrhist_kingpawns, 0, sizeof(CorrHistTable));
        std::memset(w->corrhist_pairs.data(), 0, w->corrhist_pairs.size() * sizeof(PieceToHistory));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_search_history() {
    auto clear = [](SearchWorker* w) {
        w->start_histories();
        // Its evals may be another evaluator's: every change of the network comes here too
        std::memset(w->eval_cache, 0, sizeof(w->eval_cache));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_clock_lag() {
    reset_clock_lag();
}

} // namespace luminex
