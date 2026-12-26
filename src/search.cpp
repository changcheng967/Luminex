#include "luminex.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace luminex {

// The GUI's word to end the search. The UCI reader sets it with `stop`, and
// only hold_reply() reads it: a ponder or infinite reply ready early waits for
// the GUI, not for the search's own limit.
std::atomic<bool> g_stop_requested{false};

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

// Whether a value the hash holds (as stored) may be taken whatever the depth of its entry. A win of the endgame tables may
// not: it counts on a fresh 50-move counter. A mate may where it stands on this path too, and by the laws only two things
// can break it. The 50-move counter, so the mate must come before it ends (Stockfish's test, by Joost VandeVondele, 2019).
// And a third occurrence of a position, so none since the last pawn move or capture may have stood twice: every position of
// the mating line has a shorter mate than the one before it, so none comes twice in the line, and one that stood once
// before comes twice at the most
inline bool hash_value_stands(const Position& pos, Value stored) {
    const int size = std::abs(int(stored));
    return size < VALUE_TB_WIN_IN_MAX_PLY
        || (size >= VALUE_MATE_IN_MAX_PLY && VALUE_MATE - size + pos.halfmove_clock() <= 100 && !pos.repeated_since_zeroing());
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

constexpr int MAX_PLY_PLUS_6 = MAX_PLY + 6;

// The correction history (from Stash): six tables learn the eval errors tied to one
// part of the position each, and their sum corrects the eval (teach_correction
// says how they learn). The errors are side-to-move relative, so each table keeps
// one half per side to move, or opposite errors would cancel in one entry.
// An entry is one word, read and written whole: its value in 1/256 centipawns in
// the upper half, then a byte that says how unsure the value is (variance_of, 0 for
// an entry never taught), then a byte of the key, which tells the entry's own
// positions from the others that share it. For those it counts as empty.
constexpr int CORRECTION_BITS = 12;   // of the key find the entry, and the next 8 are kept in it
struct CorrectionTable {
    uint32_t data[2][1 << CORRECTION_BITS] = {};  // [side to move][key]
};

constexpr int REPLY_ROWS = 4 * 12 * 64;   // the earlier moves told apart: their kind (note_move), piece and destination
constexpr int PAWN_ROWS = 8192;           // the pawn structures told apart, by the low bits of their key
constexpr int OWN_ROWS = 8192;            // and the placements of a side's king and pieces, by those of theirs
using PieceToHistory = int16_t[12][64];   // a history by the piece that moves and its destination

// The key's low bits choose the slot and its high half tells the position, as in
// the TT, so an entry is 8 bytes and the cache half a megabyte.
struct EvalCacheEntry {
    uint32_t check;
    int32_t value;
};
constexpr int EVAL_CACHE_SIZE = 65536;

// What a node says of the chance of its next quiet move, in 65536ths of a unit of the log odds. The five add up, and
// learn as the moves' tables do (teach_by_search)
struct NodeOdds {
    int32_t place[6][16][8];   // the node's label and whether it is in check, its depth, how many moves were searched
    int32_t gap[6][17] = {};   // the label again, and the static eval less beta in steps of 50 centipawns
    int32_t hash[64][2] = {};  // what the hash entry says of the node, and whether the move is the entry's
    int32_t line[9][8] = {};   // the last move's place in its node (8: a null move), if it captured, improving, on the PV
    int32_t mover[6][2] = {};  // the piece that moves, and whether it gives check

    NodeOdds() {
        for (auto& by_depth : place)
            for (auto& by_count : by_depth)
                for (int32_t& entry : by_count) entry = NODE_START * 65536 / 1000;
    }
};

// The block of own-tables: a running mean that is quick at first. The n-th value counts one part in n, until n reaches the
// number of parts asked for. hear returns how far the value lies above the mean before it, 0 for the first one
struct RunningMean {
    int64_t mean = 0;
    int seen = 0;
    int hear(int64_t value, int parts) {
        const int64_t above = seen == 0 ? 0 : value - mean;
        if (seen < parts) ++seen;
        mean += (value - mean) / seen;
        return int(above);
    }
};

// What searches cost, as base 2 logarithms of their nodes in 16384ths (256 times 64ths)
struct Costs {
    RunningMean effort[2][64];     // of the search behind a hash entry, by whether it is a lower bound, since a cut takes far
                                   // fewer nodes, and by its depth, in 512ths of a doubling
    RunningMean of_depth[64];      // of a move's search, by the depth of the first one
    int32_t of_move[2][12][64] = {};   // how much more than usual a move costs: captures and quiet moves apart, by piece and square
    int64_t of_place[16][2] = {};  // the nodes that count as one place of the late move count, in 256ths, by the node's
                                   // depth and whether a move was searched before (BudgetCount)
    int64_t of_leaf_place[8] = {};   // the same for the count of the captures search, by the ply there (QsBudget)
    RunningMean of_leaf_ply[8];    // of a capture's search in the captures search, by the ply there (QsCost)
    int32_t of_leaf[12][64] = {};  // and how much more than usual such a capture costs, by piece and square

    // How dear a move has been against the usual one of its depth, in 64ths of a doubling
    int more(bool is_quiet, Piece pc, Move m) const { return of_move[is_quiet][int(pc)][int(m.to())] / 256; }
    // The same of the search that a hash entry stands for
    int more(const TTEntry& e) const {
        return (e.effort() * 256 - int(effort[e.bound() == BOUND_LOWER][std::clamp(e.depth(), 0, 63)].mean)) / 8;
    }
};

// The block of own-tables: small tables that speak for a quiet move beside the voices, in 65536ths of a unit of the log odds.
// They join its order and its pruning and learn from the same error, each at a rate of its own (find_facts)
struct FactOdds {
    int32_t to[2][64] = {};      // FocusTo: the side to move and the square it enters
    int32_t from[2][64] = {};    // FocusFrom: and the square it leaves
    int32_t answer[6][5] = {};   // AnswerClass: the piece that moves, and what the move has to do with the opponent's last one
    int32_t plan[6][5] = {};     // PlanClass: the same with our own last one
    int32_t threat[64][12][64] = {};   // ThreatSquare: the square of our piece in danger, the piece that moves and where to
    int32_t coarse[12 * 16][6][16] = {};   // CoarseReply: the opponent's last move and ours, by blocks of four squares
    int32_t branch[64][12][64] = {};   // RootBranch: where the root's move went, the piece that moves and where to
    int32_t both[16][16][12][16] = {};   // BothLast: where the opponent's last move and ours went, the piece and where to,
                                         // all squares by blocks of four
    int32_t kin[3][2][4] = {};   // KinClass: the node's label, whether its hash move captures, what the move shares with it
    int32_t line[6][3] = {};     // LineClass: the piece that moves, and whether it opens or closes a line of our own
    int32_t wanted[3] = {};      // PlanMove: the node's label
    int32_t reason[6][4] = {};   // ReasonGone: the piece that moves, and what became of the reason why the move failed last
    int32_t reply[3] = {};       // LastReply: the node's label
    int32_t former[3] = {};      // FormerBest: the node's label
    int32_t reach[3][18] = {};   // ReachFor: the label, and how far the eval and what the move changed last reach beyond alpha, in
                                 // steps of 50 centipawns, 17 where nothing is known of the move
    int32_t lesser[6][4] = {};   // LesserFor: the piece that moves, whether it enters a lesser piece's attack and leaves one
    int32_t their[6][5] = {};    // TheirBest: the piece that moves, and how well the opponent's quiet moves to its square do
    // How often quiet moves to a square beat alpha against all quiet moves, in 4096ths, by the side to move, and how often
    // all of them do, in 2^20ths (TheirBest)
    int works[2][64] = {}, usual = 0;
};

// VoiceWeights, ours in the search: how much each voice counts at a node, by its label and depth, in 2^24ths, learned from the
// same error. Predictions that are mixed in the log odds by weights learned on the way are known from data compression
// (Matt Mahoney's PAQ, 2005)
struct VoiceWeights {
    static constexpr int ONE = 1 << 24;
    int32_t of[3][5][Voices::COUNT];
    // VoiceSure, ours: and by how many lessons the voice's entry has had, since one lesson makes nothing sure
    int32_t by_lessons[Voices::COUNT][16];
    VoiceWeights() {
        std::fill_n(&of[0][0][0], 3 * 5 * Voices::COUNT, int32_t(ONE));
        std::fill_n(&by_lessons[0][0], Voices::COUNT * 16, int32_t(ONE));
    }
};

// The pace of the lessons, set before every search from the switches named Pace (set_pace, teach_at_pace)
struct Pace {
    alignas(32) int32_t rate[Voices::COUNT] = {};   // of each table, as teach_voices counts it
    alignas(16) uint8_t early[16] = {};             // the weight by the lessons that an entry has had, in 64ths. With marks
                                                    // the first eight are for an entry whose mark differs
    int find = 64, fail = 64, eval = 64;            // of a move that beat alpha, one that did not, and the static eval, in 64ths
    int ply = LESSON_PLY;                           // more for each ply of depth, percent
    int node = LESSON_NODE;                         // of the node's small tables, thousandths of a unit
    bool by_sign = false, by_search = false;        // what an entry marks: the way of its last lesson, or in which search it was
    bool by_worth = false;                          // whether a lesson counts only where its outcome was open
};

// Ours: the chance that a capture beats alpha, learned as the quiet moves learn theirs and on the same scale, by small tables
// of log odds in 65536ths of a unit that add up. So the two can be held against each other (TakeWorth, TakeTurn, TakeFor)
struct TakeOdds {
    int32_t place[6][16][4];        // the node's label and whether it is in check, its depth, how many moves were searched
    int32_t trade[2][6][6] = {};    // whether it loses by exchange, the taker and its victim, 5 for a promotion without one
    int32_t square[12][64] = {};    // the taker and where it takes
    int32_t lacks[6][17] = {};      // the label, and how far the eval and the victim reach beyond alpha, in steps of a pawn
    int32_t kind[2][2] = {};        // whether it gives check, and whether it takes the piece that has just moved
    int32_t losers[6][16];          // all captures that lose by exchange, by the label and the depth (QuietTail)
    RunningMean first_quiet[6][16];   // the log odds of a node's first quiet move, by the label and the depth (TakeWorth)

    TakeOdds() {
        std::fill_n(&place[0][0][0], 6 * 16 * 4, NODE_START * 65536 / 1000);
        std::fill_n(&losers[0][0], 6 * 16, NODE_START * 65536 / 1000);
    }
};

// Per-thread search state for lazy SMP
struct SearchWorker {
    // The search stack, whose entries before the root's hold no move ever: the nodes near the root find them where they
    // look for the moves that led to them, up to six plies back
    static constexpr int BEFORE_ROOT = 6;
    Stack stack_room[BEFORE_ROOT + MAX_PLY_PLUS_6];
    Stack* const stack = stack_room + BEFORE_ROOT;
    // 16 bits suffice (history_step). The main history is indexed by the side
    // to move and the move's from and to squares: the reply tables already
    // index the moving piece and its destination, and this table adds where
    // the move starts.
    int16_t history[2][64][64] = {};
    int16_t capture_history[12][64][7] = {};
    // Per worker, not shared: these are written after every quiet move. They
    // stand on large pages, since each node reads rows far apart in them.
    LargeArray<ReplyRows> replies;         // 9 MiB
    LargeArray<PieceToHistory> pawn_odds;  // 12 MiB
    LargeArray<PieceToHistory> own_odds;   // 12 MiB
    // The other tables that hold log odds, which start at 0 (teach_voices):
    // by the side to move and the move's squares, at plies 1 to 3 (index 0
    // unused, emptied before every search), and what the node itself says.
    int16_t move_odds[2][64][64] = {};
    int16_t low_ply_odds[4][12][64] = {};
    NodeOdds node_odds;
    // In correction_keys' order, 32 KiB each. Per worker: shared, every thread
    // would write six of their lines a node.
    CorrectionTable corrections[6];
    // Per worker: shared, every miss write would bounce cache lines across
    // threads, and the TT already shares evals between threads. It keeps its
    // entries from one search to the next (clear_search_history clears it).
    EvalCacheEntry eval_cache[EVAL_CACHE_SIZE] = {};
    // Ply below which null moves are banned while a null-move verification
    // search is running (0 = no ban)
    int nmp_disabled_ply = 0;
    // The block of own-tables. The usual log odds of a quiet check in the captures search, in 16ths of a point
    // (QsCheckOdds)
    int usual_check = 0;
    // The usual size of a change of the static eval, lately and over a long time (EvalUnit)
    RunningMean change_lately, change_always;
    // How often captures on a square beat alpha against all captures, in 4096ths, by the side to move, and how often all of
    // them do, in 2^20ths (FocusTake)
    int take_works[2][64] = {}, takes_work = 1 << 18;
    int usual_held = 0;   // how often the moves of the hash entries have held, in 65536ths (HeldMove)
    int usual_low = 0;    // and how often a position has failed low in a row (HeldLow)
    // Whether the last exchange test of a quiet move by that piece to that square was lost (LossMemory)
    uint8_t gave[12][64] = {};
    // How far a quiet move usually falls short of alpha by the best of the same piece before it, in 2^16ths of a centipawn
    RunningMean usual_gap;
    // What the older histories usually take off a reduction, by the node's depth, and what a losing exchange usually adds, by
    // its label, both in 2^16ths of its units. And what the cuts at the child's ply usually add (CutoffsFor)
    RunningMean usual_told[16], usual_gift[3], usual_cuts[16];
    // Why a move by that piece to that square failed last: the opponent's move that refuted it, or none where the eval or a
    // pass did, that move's piece, and what stood where it went (ReasonGone, LastReply)
    struct Reason {
        Move by;
        Piece piece, target;
        bool stands;   // the move has not beaten alpha since
    } reasons[12][64] = {};
    // The usual log odds of a quiet hash move, in 256ths of a point (TableDoubt, TableCount), and what the capture of such a
    // piece usually changes in the static eval, in 256ths of a centipawn (TakeEval)
    RunningMean usual_hash_odds, usual_take[6];
    // What a quiet move changed in the static eval when it was last made, by the side to move and its squares (ReachFor). 0 is
    // for a move that was never made, so a change of 0 counts as 1
    int16_t last_change[2][64 * 64] = {};
    VoiceWeights voice_weights;
    Costs costs;
    FactOdds fact_odds;
    TakeOdds take_odds;
    Pace pace;
    // Which kinds of its switches are on in this search (begin_worker_search), so that a node asks one question a kind: what
    // joins the log odds of a quiet move, small tables among it, a reduction, the lesson of a search, what counts costs or
    // efforts, and the order of the captures and of the quiet moves. And three parts that every quiet move meets
    struct OwnKinds {
        bool speaks = false, tables = false, reduces = false, teaches = false, costs = false, effort = false;
        bool takes = false, orders = false;
        bool take_odds = false, by_turns = false;   // the chances of the captures are learned, and losing ones have a turn
        bool pace = false;     // the lessons have a pace of their own
        bool doubts = false;   // the quiet hash move tells how far the tables are to be trusted
        bool gifts = false;    // what a move may lose by exchange has a part of our own
        bool sure = false;     // the voices weigh by the lessons of their entries
        bool stand_for = false, remembers = false;
        int low_plies = 3;   // the low-ply table speaks from ply 1 to here, and LowPlyOut takes it out
    } own;

    SearchWorker() {
        replies.reset(REPLY_ROWS);
        pawn_odds.reset(PAWN_ROWS);
        own_odds.reset(OWN_ROWS);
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
inline Value cached_evaluate(const Position& pos, bool tactical) {
    const uint64_t key = pos.key();
    EvalCacheEntry& e = worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)];
    const uint32_t check = (uint32_t(key >> 32) ^ (tactical && !nnue::enabled() ? 0x9E3779B9u : 0u)) | 1u;
    if (e.check != check) {
        e.value = int32_t(evaluate(pos, tactical));
        e.check = check;
    }
    return Value(e.value);
}

// The network's eval of a position from the cache by its key alone, or VALUE_INFINITE where the cache has none
inline Value peek_eval_cache(uint64_t key) {
    const EvalCacheEntry& e = worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)];
    return e.check == (uint32_t(key >> 32) | 1u) ? Value(e.value) : VALUE_INFINITE;
}

// The parts of a position the correction history looks at: the pawns, White's
// pieces, Black's pieces, the minor pieces, the major pieces, and the kings with
// the pawns.
inline std::array<uint64_t, 6> correction_keys(const Position& pos) {
    const uint64_t kings = (uint64_t(pos.king_sq(WHITE)) * 0x9E3779B97F4A7C15ULL)
                         ^ (uint64_t(pos.king_sq(BLACK)) * 0x58DEDDC021B79D2AULL);
    return {pos.pawn_key(), pos.nonpawn_key(WHITE), pos.nonpawn_key(BLACK), pos.minor_key(), pos.major_key(),
            pos.pawn_key() ^ kings};
}

inline uint32_t& correction_entry(CorrectionTable& table, Color stm, uint64_t key) {
    return table.data[stm][uint32_t(key) & ((1 << CORRECTION_BITS) - 1)];
}
inline uint8_t correction_tag(uint64_t key) { return uint8_t(key >> CORRECTION_BITS); }

inline int get_total_correction(const Position& pos) {
    const std::array<uint64_t, 6> keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    int sum = 0;
    for (int i = 0; i < 6; ++i) {
        const uint32_t entry = correction_entry(tables[i], stm, keys[i]);
        sum += uint8_t(entry) == correction_tag(keys[i]) ? int32_t(entry) >> 16 : 0;
    }
    return sum / 256;
}

// An entry keeps its variance in a byte, 32 steps to a doubling, from 4 square
// centipawns to 1008. Both functions count in sixteenths of one, and 0 is left to
// entries never taught. spread_of rounds to the nearest step.
constexpr int variance_of(uint8_t spread) { return (32 + (spread & 31)) << ((spread >> 5) + 1); }
constexpr uint8_t spread_of(int variance) {
    uint32_t v = uint32_t(std::clamp(variance, 66, 16128));
    v += 1u << (std::bit_width(v) - 7);
    const int octave = std::bit_width(v) - 7;
    return uint8_t(std::min(255, octave * 32 + int((v >> (octave + 1)) & 31)));
}
static_assert(spread_of(variance_of(1)) == 1 && spread_of(variance_of(100)) == 100 && spread_of(variance_of(255)) == 255);

// Teaches the six entries of a position from `error`, the search value less the
// corrected eval. An entry knows how unsure its value is, as the variance of its
// error, and the miss is shared by that: each entry takes P / (the six P together
// + the lesson's noise) of it, P being its variance. So a new entry learns at once,
// one that has seen much hardly moves, and the part of the position known least
// takes the most. The lesson makes the entry surer by the same share, and a little
// less sure again, since what it stands for changes (CORRECTION_DRIFT). This is a
// Kalman filter (1960) on the tables' sum that leaves out how their errors go
// together.
// A search value is made of evals that carry corrections themselves, so a constant
// part of the miss would never shrink and an entry would climb to its limit. So
// each entry also gives back CORRECTION_LEAK of its own value with the same share.
// How far to trust a cut, which says the eval was too low, against a node that
// failed low, which says too high, and the other numbers were solved on 87,000
// positions of our own searches with Stockfish 19 as the judge of their worth.
// Nodes of depth 1 and PV nodes do not teach: they were most of the lessons and
// gave next to nothing.
inline void teach_correction(const Position& pos, int error, int noise) {
    constexpr int NEW = variance_of(spread_of(CORRECTION_NEW * 16));
    constexpr int MOST = CORRECTION_TABLE_MAX * 256;
    error = std::clamp(error, -CORRECTION_LESSON_MAX, CORRECTION_LESSON_MAX);
    const std::array<uint64_t, 6> keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    uint32_t* entries[6];
    int values[6], variances[6];
    int total = noise * 16;
    for (int i = 0; i < 6; ++i) {
        entries[i] = &correction_entry(tables[i], stm, keys[i]);
        const uint32_t entry = *entries[i];
        const bool known = uint8_t(entry) == correction_tag(keys[i]) && uint8_t(entry >> 8) != 0;
        values[i] = known ? int32_t(entry) >> 16 : 0;
        variances[i] = known ? variance_of(uint8_t(entry >> 8)) : NEW;
        total += variances[i];
    }
    const int64_t per_variance = 0xFFFFFFFFu / uint32_t(total);   // one division for all six shares
    for (int i = 0; i < 6; ++i) {
        const int64_t share = (variances[i] * per_variance) >> 16;   // of the miss, in 65536ths
        const int step = int((share * (error * 256 - values[i] * CORRECTION_LEAK / 100) + 32768) >> 16);
        const int value = std::clamp(values[i] + step, -MOST, MOST);
        const uint8_t spread = spread_of(variances[i] - int((share * variances[i]) >> 16) + CORRECTION_DRIFT);
        *entries[i] = uint32_t(value) << 16 | uint32_t(spread) << 8 | correction_tag(keys[i]);
    }
}

// Thread-local node counter to avoid atomic overhead on every node
static thread_local uint64_t local_nodes = 0;
static thread_local uint64_t last_reported_nodes = 0;

static constexpr int LMR_PLY = 1024;   // a ply in the units of the reductions
// The logarithms of the depth and of a move's rank, whose product the rank
// reduction starts from (the chessprogramming wiki's late move reductions)
static const std::array<int, 256> log_table = [] {
    std::array<int, 256> t{};
    for (int i = 1; i < 256; ++i)
        t[i] = int(RANK_LOG / 100.0 * std::log(double(i)));
    return t;
}();

// The base 2 logarithm in 64ths, a straight line between the powers of two
constexpr int log2_64(uint32_t x) {
    const int octave = std::bit_width(x) - 1;
    return 64 * octave + int((uint64_t(x) << 6) >> octave) - 64;
}
static_assert(log2_64(1) == 0 && log2_64(2) == 64 && log2_64(3) == 96 && log2_64(4) == 128);

// The block of own-tables: the size of the search that ends at a store, for its hash entry. The usual size at that depth
// learns it. Where no switch reads them nothing is counted
inline int note_effort(uint64_t nodes_before, Depth depth, Bound bound) {
    if (!worker->own.effort) return 0;
    const int effort = effort_of(local_nodes - nodes_before);
    worker->costs.effort[bound == BOUND_LOWER][std::clamp(depth, 0, 63)].hear(effort * 256, 64);
    return effort;
}

// What the search of a move took teaches the usual cost of such searches, and what this move costs beside that. Returns how
// much more than usual it took, in 64ths of a doubling
[[gnu::noinline]] static int learn_cost(RunningMean& usual, int32_t& own, uint64_t spent) {
    const int size = 256 * log2_64(uint32_t(std::clamp<uint64_t>(spent, 1, std::numeric_limits<uint32_t>::max())));
    const int more = usual.hear(size, 256);
    own += (more - own) / 32;
    return more / 256;
}

// How many 16ths of a place in a count of moves a searched one takes by its nodes: one place where it cost the usual, a half
// at the least and three at the most. The usual, in 256ths of a node, follows, so that the mean stays at one place
[[gnu::noinline]] static int places_taken(int64_t& usual, uint64_t spent) {
    if (usual == 0) usual = 256 * int64_t(spent + 1);
    const int taken = int(std::clamp<int64_t>(4096 * int64_t(spent + 1) / usual, 8, 48));
    usual = std::max<int64_t>(256, usual + usual * (taken - 16) / 1024);
    return taken;
}

// The main history entry of a move by piece pc
inline int16_t& main_history(SearchWorker* w, Piece pc, Move m) {
    return w->history[int(color_of_piece(pc))][int(m.from())][int(m.to())];
}

// The reply rows of a stack entry that holds no move or a pass: zeros, read as any others are and never written
alignas(64) static ReplyRows no_replies{};

// Notes the move m by piece pc in the entry of the node about to make it, where the nodes below look for it. Its reply
// rows are found here, once for all their readers. The replies to a move that answered a check, and to one that
// captured or promoted, have rows apart from the others'. Known from Stockfish (VoyagerOne, 2019)
inline void note_move(SearchWorker* w, Stack* ss, bool in_check, Move m, Piece pc) {
    const int kind = (in_check ? 2 : 0) + (m.is_capture() || m.is_promotion() ? 1 : 0);
    ss->current_move = m;
    ss->moved_piece = pc;
    ss->replies = &w->replies[(kind * 12 + int(pc)) * 64 + int(m.to())];
    ss->voices.speaks = false;
}

// What is known of the moves after the one made `back` plies before the node of ss, zeros where there was none. The
// entries before the root's hold no move (SearchWorker::stack_room)
inline ReplyRows& replies_to(const Stack* ss, int back) { return *(ss - back)->replies; }

// Whether an entry is one of no_replies, which nothing teaches
inline bool is_silent(const int16_t* entry) {
    return uintptr_t(entry) - uintptr_t(&no_replies) < sizeof(ReplyRows);
}

// Whether the rows that a node reads of one table are all different ones. A move made again two plies later has the same
// rows, and then one entry may speak twice for a quiet move
inline bool rows_apart(const Stack* ss) {
    const auto differ = [&](int a, int b) -> int { return (ss - a)->replies != (ss - b)->replies; };
    return (differ(1, 3) & differ(2, 4)) != 0;   // no jump between the two
}

// The rows of the histories that the reduction of a node's quiet moves reads, found once for all of them: the main
// history's by the squares a move leaves and enters, and those of the replies to the opponent's last move and of the
// moves after our own last one, by the type of the piece that moves and its destination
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

// Their sum as the order of qsearch's evasions weighs it, the reply tables about twice (Stockfish's shape)
inline int combined_history(const QuietHistory& h) {
    return h.main + h.one_ply * EVASION_ONE_PLY / 100 + h.two_ply * EVASION_TWO_PLY / 100;
}

// Loads ahead what the quiet moves of the side to move can read of six rows: two cache lines, a half of the board each,
// for every type of piece that it has, and of the king's the half that he can enter
inline void prefetch_rows(const Position& pos, Color us, const int16_t* const* rows) {
    const auto load = [&](PieceType pt, int square) {
        for (int i = 0; i < 6; ++i) __builtin_prefetch(rows[i] + int(pt) * 64 + square);
    };
    for (const PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
        if (pos.pieces(us, pt)) load(pt, 0), load(pt, 32);
    const Bitboard steps = king_attacks_bb(pos.king_sq(us)) & ~pos.pieces(us);
    if (steps & 0xFFFFFFFF) load(KING, 0);
    if (steps >> 32) load(KING, 32);
}

// The main history and the reply tables learn a quiet move by piece pc played at the node of ss, each by its own step.
// The moves made four and six plies before it learn too, by their parts of the two-ply step, but not where the node was
// in check. Known from Stockfish: loco-loco (four plies, 2016) and Michael Chaly (six, 2019)
inline void teach_quiet(SearchWorker* w, const Stack* ss, bool in_check, Piece pc, Move m, int main_step,
                        int one_ply_step, int two_ply_step) {
    const int pt = piece_type_of(pc), to = int(m.to());
    history_step(main_history(w, pc, m), main_step);
    if (ReplyRows& r = replies_to(ss, 1); &r != &no_replies) history_step(r.one_ply[pt][to], one_ply_step);
    if (ReplyRows& r = replies_to(ss, 2); &r != &no_replies) history_step(r.two_ply[pt][to], two_ply_step);
    if (in_check) return;
    if (ReplyRows& r = replies_to(ss, 4); &r != &no_replies)
        history_step(r.two_ply[pt][to], two_ply_step * REPLY_FOUR_PLY / REPLY_PARTS);
    if (ReplyRows& r = replies_to(ss, 6); &r != &no_replies)
        history_step(r.two_ply[pt][to], two_ply_step * REPLY_SIX_PLY / REPLY_PARTS);
}

// ---------------------------------------------------------------------------------------------------------------------
// The tables that order and prune the quiet moves
// ---------------------------------------------------------------------------------------------------------------------
// They hold log odds and learn by one rule. A move's entries and what its node says (NodeOdds) add up to the chance that
// it beats alpha. After its search each of them moves by its rate times the outcome less that chance. An error below
// LEAST_ERROR teaches the moves' tables nothing, so where the node expects every move to fail, a failure hardly touches
// the move's record. The change a move makes to the static eval teaches them the same way before the search does. The
// reduction reads the histories above instead: with the log odds in it the engine lost games.
//
// Credits. Tables of several histories that add up and learn from the error of their sum are how processors predict
// branches: Jimenez and Lin's perceptron (2001), Seznec's O-GEHL (2005), Seznec and Michaud's TAGE (2006). A policy
// that learns inside a search from its own chance is known from Go: Rosin (2011), Graf and Platzner (2015), Cazenave
// (2020). PlentyChess, Viridithas and Stormphrax draw a history's step toward the sum of all. The lesson of the static
// eval (Guenther Demetz, 2020), the replies two to four plies back (loco-loco, 2016, and Michael Chaly, 2023) and the
// pawn structure (Michael Chaly, 2023) are Stockfish's. The table by our own king and pieces is ours: a move that worked
// while they stood so will often work again while they stand so

// The chance that goes with log odds in 65536ths of a unit, in 4096ths
static const std::array<int16_t, 1024> chance_table = [] {
    std::array<int16_t, 1024> t{};
    for (int i = 0; i < 1024; ++i) t[i] = int16_t(4096 / (1 + std::exp((511.5 - i) / 64)) + 0.5);
    return t;
}();
inline int chance(int odds) { return chance_table[std::clamp((odds >> 10) + 512, 0, 1023)]; }

// The log odds that a sum of entries stands for, in 65536ths of a unit
inline int odds_of(int sum) { return int(int64_t(sum) * 65536 / ODDS); }

// Finds the entries that speak for the quiet move m by piece pc at the node of ss, whose position has the rows pawn_row
// and own_row, and returns their sum. A move's place in a row is the type of its piece times 64 plus the square it
// enters
[[gnu::always_inline]] inline int find_voices(SearchWorker* w, const Stack* ss, PieceToHistory& pawn_row,
                                              PieceToHistory& own_row, Piece pc, Move m, Voices& v) {
    const int to = int(m.to()), place = int(piece_kind(pc)) * 64 + to, of_piece = int(pc) * 64 + to;
    int sum = 0;
    const auto add = [&](int i, int16_t* e) {
        v.entry[i] = e;
        sum += *e;
    };
    add(0, &w->move_odds[int(piece_color(pc))][0][0] + (m.raw() & 0xFFF));
    add(1, &replies_to(ss, 1).one_ply_odds[0][0] + place);
    add(2, &replies_to(ss, 2).two_ply_odds[0][0] + place);
    add(3, &replies_to(ss, 3).one_ply_odds[0][0] + place);
    add(4, &replies_to(ss, 4).two_ply_odds[0][0] + place);
    add(5, &pawn_row[0][0] + of_piece);
    add(6, &own_row[0][0] + of_piece);
    add(7, ss->ply >= 1 && ss->ply <= w->own.low_plies ? &w->low_ply_odds[ss->ply][0][0] + of_piece
                                                       : &no_replies.two_ply_odds[0][0] + place);
    return sum;
}
// The same apart from the move loop, for the switches that ask it elsewhere: of the move m at the node of ss, whose
// position is pos
[[gnu::noinline]] static int find_voices_here(const Position& pos, const Stack* ss, Move m, Voices& v) {
    return find_voices(worker, ss, worker->pawn_odds[uint32_t(pos.pawn_key()) & (PAWN_ROWS - 1)],
                       worker->own_odds[uint32_t(pos.nonpawn_key(pos.side_to_move())) & (OWN_ROWS - 1)],
                       pos.piece_on(m.from()), m, v);
}

// The plies that so many points of a quiet move's log odds add to the depth it is judged at in a node of that depth: the
// quotient, rounded toward 0, by a multiplier for each depth, since a division takes the processor many times longer. It
// is exact while the points times what the multiplier is too large by stay below 2^32
inline int plies_of_odds(int points, int depth) {
    const int n = std::min(depth, QUIET_ODDS_DEPTH_MAX);   // by a division for the tuning night, whose constants change
    return points / (QUIET_ODDS_PLY + QUIET_ODDS_CURVE * (n - 9) * (n - 8));
}

// The first lessons of an entry weigh more, since it has little to lose. The weights by the lessons it has had, in
// 64ths
static constexpr std::array<int, 16> EARLY_WEIGHT = [] {
    std::array<int, 16> t{};
    const auto part = [](int n) { return 65536 * LESSON_EARLY_FADE / (LESSON_EARLY_FADE + n); };
    for (int n = 0; n < 16; ++n) t[n] = 64 + 64 * LESSON_EARLY * (part(n) - part(15)) / 100 / 65536;
    return t;
}();

// The pace of the lessons, ours. In the night to 2026-12-26 all lessons at three halves of main's pace won 5 Elo against two
// thirds of it, and at three halves against a half for the entries with many lessons alone 2.5. So where does the pace
// matter? Each switch moves it for one part, and where it can it takes from the other part what it gives
static void set_pace(Pace& pace) {
    constexpr int VALUE_UNIT = ODDS / 16;
    const SPSAParams& sp = SPSAParams::get();
    const auto turned = [](int option, int up, int down) {   // 64ths: up where it is on, down where it is turned round
        const int side = own_side(option);
        return side > 0 ? up : side < 0 ? down : 64;
    };
    pace = Pace();
    // PaceFar: the replies three and four plies back, the pawns, our pieces and the low plies faster, main and the last two
    // replies slower, or the other way
    for (int i = 0; i < Voices::COUNT; ++i)
        pace.rate[i] = int(int64_t(LESSON_RATE[i]) * VALUE_UNIT * 1024 / 1000
                           * (i < 3 ? turned(sp.pace_far, 48, 85) : turned(sp.pace_far, 85, 48)) / 64);
    // PaceMature: the entries with the full count of lessons faster, or all others
    const int ripe = turned(sp.pace_mature, 96, 64), young = turned(sp.pace_mature, 64, 96);
    for (int n = 0; n < 16; ++n) pace.early[n] = uint8_t(std::min(EARLY_WEIGHT[n] * (n == 15 ? ripe : young) / 64, 255));
    // PaceSign: an entry that is pushed the same way again lags behind and learns faster, one that is pushed back slower, or
    // the other way (Jacobs, 1988, for neural networks). PaceOld: an entry that no lesson of this search has touched learns
    // the first one faster. Either keeps a mark in the fourth bit of the count, which then goes on every second time
    pace.by_sign = own_side(sp.pace_sign) != 0;
    pace.by_search = !pace.by_sign && own_on(sp.pace_old);
    if (pace.by_sign || pace.by_search) {
        const std::array<int, 16> all = std::to_array<int, 16>({pace.early[0], pace.early[2], pace.early[4], pace.early[6],
            pace.early[8], pace.early[10], pace.early[12], pace.early[15], pace.early[0], pace.early[2], pace.early[4],
            pace.early[6], pace.early[8], pace.early[10], pace.early[12], pace.early[15]});
        const int differs = pace.by_sign ? turned(sp.pace_sign, 48, 85) : 128;
        const int same = pace.by_sign ? turned(sp.pace_sign, 85, 48) : 64;
        for (int n = 0; n < 16; ++n) pace.early[n] = uint8_t(std::min(all[n] * (n < 8 ? differs : same) / 64, 255));
    }
    // PaceSource: the lessons of the search faster and those of the static eval slower, or the other way. PaceFinds: moves
    // that beat alpha teach faster and the others slower, or the other way
    pace.eval = turned(sp.pace_source, 48, 85);
    pace.find = turned(sp.pace_source, 85, 48) * turned(sp.pace_finds, 85, 48) / 64;
    pace.fail = turned(sp.pace_source, 85, 48) * turned(sp.pace_finds, 48, 85) / 64;
    // PaceDeep: a lesson weighs twice as much more for each ply of depth, or no more
    pace.ply = own_side(sp.pace_deep) > 0 ? 2 * LESSON_PLY : own_side(sp.pace_deep) < 0 ? 0 : LESSON_PLY;
    // PaceNode: the small tables of what the node says at twice their pace, or at half of it
    pace.node = LESSON_NODE * turned(sp.pace_node, 128, 32) / 64;
    // PaceSure: the count of an entry's lessons goes on only where the outcome was open, between one in seven and six in
    // seven. What was expected made no entry surer
    pace.by_worth = own_on(sp.pace_sure);
}

// teach_voices at that pace
[[gnu::noinline]] static void teach_at_pace(const Voices& v, int error, int weight, bool from_search) {
    constexpr int VALUE_UNIT = ODDS / 16, LIMIT = VALUE_UNIT * ODDS_LIMIT / 1000;
    const Pace& pace = worker->pace;
    weight = weight * LESSON_PACE / 100;
    weight = std::min(weight * (!from_search ? pace.eval : error > 0 ? pace.find : pace.fail) / 64, 1 << 10);
    const bool marks = pace.by_sign || pace.by_search;
    const int mark = (pace.by_sign ? error > 0 : TT.search_id() & 1) && marks ? 8 : 0, flip = marks ? mark ^ 8 : 0;
    const int most = marks ? 7 : 15, size = std::abs(error);
    const int more = (!pace.by_worth || size * (4096 - size) >= 4096 * 4096 / 8) && !(marks && (local_nodes & 1)) ? 1 : 0;
#if defined(__AVX2__)
    if (v.apart) {
        const __m256i entries = _mm256_cvtepi16_epi32(_mm_setr_epi16(*v.entry[0], *v.entry[1], *v.entry[2], *v.entry[3],
                                                                     *v.entry[4], *v.entry[5], *v.entry[6], *v.entry[7]));
        const __m256i low = _mm256_and_si256(entries, _mm256_set1_epi32(15)), value = _mm256_srai_epi32(entries, 4);
        const __m256i early = _mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(pace.early))),
            _mm256_or_si256(_mm256_xor_si256(low, _mm256_set1_epi32(flip)), _mm256_set1_epi32(int(0x80808000))));
        const __m256i rate = _mm256_mullo_epi32(early, _mm256_load_si256(reinterpret_cast<const __m256i*>(pace.rate)));
        const __m256i push = _mm256_set1_epi32(error * weight), half = _mm256_set1_epi64x(int64_t(1) << 33);
        const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(rate, push), half);
        const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(rate, 32), push), half);
        const __m256i whole = _mm256_srai_epi32(_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA), 2);
        // No step is larger than LIMIT, so no weight carries an entry over it
        const __m256i step = _mm256_max_epi32(_mm256_min_epi32(whole, _mm256_set1_epi32(LIMIT)), _mm256_set1_epi32(-LIMIT));
        const __m256i fade = _mm256_cvttps_epi32(
            _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(value, _mm256_abs_epi32(step))), _mm256_set1_ps(LIMIT)));
        const __m256i full = _mm256_set1_epi32(most);
        const __m256i count = _mm256_min_epi32(_mm256_add_epi32(_mm256_and_si256(low, full), _mm256_set1_epi32(more)), full);
        const __m256i taught = _mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(value, _mm256_sub_epi32(step, fade)), 4),
                                               _mm256_or_si256(count, _mm256_set1_epi32(mark)));
        const __m128i packed = _mm_packs_epi32(_mm256_castsi256_si128(taught), _mm256_extracti128_si256(taught, 1));
        const auto write = [&]<int I>() {
            if (!is_silent(v.entry[I])) *v.entry[I] = int16_t(_mm_extract_epi16(packed, I));
        };
        [&]<int... I>(std::integer_sequence<int, I...>) { (write.template operator()<I>(), ...); }(
            std::make_integer_sequence<int, Voices::COUNT>());
        return;
    }
#endif
    for (int i = 0; i < Voices::COUNT; ++i) {
        if (is_silent(v.entry[i])) continue;
        const int low = *v.entry[i] & 15, value = *v.entry[i] >> 4;
        const int64_t whole = (int64_t(error) * weight * pace.early[low ^ flip] * pace.rate[i] + (int64_t(1) << 33)) >> 34;
        const int step = int(std::clamp<int64_t>(whole, -LIMIT, LIMIT));
        *v.entry[i] = int16_t((value + step - value * std::abs(step) / LIMIT) * 16 + (std::min((low & most) + more, most) | mark));
    }
}

// Every entry of v moves by its table's rate times the error, which is in 4096ths and weighs so many 64ths. An entry
// keeps the count of its lessons, up to 15, in its low four bits, and gives up more of its value the further it is from
// 0, so it stays within ODDS_LIMIT
inline void teach_voices(const Voices& v, int error, int weight, bool from_search) {
    if (worker->own.pace) return teach_at_pace(v, error, weight, from_search);
    constexpr int VALUE_UNIT = ODDS / 16, LIMIT = VALUE_UNIT * ODDS_LIMIT / 1000;
    weight = std::min(weight * LESSON_PACE / 100, 700);   // no switch carries a lesson over what an entry can take
#if defined(__AVX2__)
    // Eight entries at once, where no two of them are the same. The weights by the lessons fit a byte each, the rates by
    // them 24 bits, and a product below 2^24 has the same quotient in floating point once its fraction is cut off
    if (v.apart) {
        static constexpr auto RATE = [](int i) { return int(int64_t(LESSON_RATE[i]) * VALUE_UNIT * 1024 / 1000); };
        static constexpr auto EARLY = [](int n) { return char(EARLY_WEIGHT[n]); };
        static_assert(EARLY_WEIGHT[0] < 256);
        const __m256i entries = _mm256_cvtepi16_epi32(_mm_setr_epi16(*v.entry[0], *v.entry[1], *v.entry[2], *v.entry[3],
                                                                     *v.entry[4], *v.entry[5], *v.entry[6], *v.entry[7]));
        const __m256i all = _mm256_set1_epi32(15), lessons = _mm256_and_si256(entries, all);
        const __m256i value = _mm256_srai_epi32(entries, 4);
        const __m256i early = _mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(_mm_setr_epi8(EARLY(0), EARLY(1), EARLY(2), EARLY(3), EARLY(4), EARLY(5), EARLY(6),
                                                      EARLY(7), EARLY(8), EARLY(9), EARLY(10), EARLY(11), EARLY(12), EARLY(13),
                                                      EARLY(14), EARLY(15))),
            _mm256_or_si256(lessons, _mm256_set1_epi32(int(0x80808000))));
        const __m256i rate = _mm256_mullo_epi32(early, _mm256_setr_epi32(RATE(0), RATE(1), RATE(2), RATE(3), RATE(4),
                                                                         RATE(5), RATE(6), RATE(7)));
        const __m256i push = _mm256_set1_epi32(error * weight), half = _mm256_set1_epi64x(int64_t(1) << 33);
        const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(rate, push), half);
        const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(rate, 32), push), half);
        const __m256i step = _mm256_srai_epi32(_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA), 2);
        const __m256i fade = _mm256_cvttps_epi32(
            _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(value, _mm256_abs_epi32(step))), _mm256_set1_ps(LIMIT)));
        const __m256i lesson = _mm256_add_epi32(_mm256_set1_epi32(1), _mm256_cmpeq_epi32(lessons, all));
        const __m256i taught = _mm256_add_epi32(_mm256_add_epi32(entries, lesson),
                                                _mm256_slli_epi32(_mm256_sub_epi32(step, fade), 4));
        const __m128i packed = _mm_packs_epi32(_mm256_castsi256_si128(taught), _mm256_extracti128_si256(taught, 1));
        const auto write = [&]<int I>() {
            if (!is_silent(v.entry[I])) *v.entry[I] = int16_t(_mm_extract_epi16(packed, I));
        };
        [&]<int... I>(std::integer_sequence<int, I...>) { (write.template operator()<I>(), ...); }(
            std::make_integer_sequence<int, Voices::COUNT>());
        return;
    }
#endif
    for (int i = 0; i < Voices::COUNT; ++i) {
        if (is_silent(v.entry[i])) continue;
        const int lessons = *v.entry[i] & 15, value = *v.entry[i] >> 4;
        const int64_t rate = int64_t(LESSON_RATE[i]) * VALUE_UNIT * 1024 / 1000;
        const int step = int((int64_t(error) * weight * EARLY_WEIGHT[lessons] * rate + (int64_t(1) << 33)) >> 34);
        *v.entry[i] = int16_t((value + step - value * std::abs(step) / LIMIT) * 16 + std::min(lessons + 1, 15));
    }
}
constexpr int LEAST_ERROR = LESSON_LEAST * 4096 / 1000;

// EvalUnit, ours: a change of the static eval against the usual size of such changes lately, by the size that they had over a
// long time. So a quiet position, where every move changes little, teaches as much as a sharp one
[[gnu::noinline]] static int in_usual_size(int change) {
    RunningMean& lately = worker->change_lately;   // both in 2^20ths of a centipawn
    RunningMean& always = worker->change_always;
    const int64_t size = int64_t(std::min(std::abs(change), 300)) << 20;
    lately.hear(size, 1024);
    always.hear(size, 65536);
    return int(change * std::clamp<int64_t>(1024 * always.mean / std::max<int64_t>(lately.mean, 1), 512, 2048) / 1024);
}

// The lesson of the static eval, by the change that the move of v made to it, seen from the side that moved
inline void teach_by_eval(const Voices& v, int change) {
    if (own_on(SPSAParams::get().eval_unit)) change = in_usual_size(change);
    const int error = chance(std::clamp(change + LESSON_EVAL_OFFSET, -1000, 1000) * 65536 / LESSON_EVAL_UNIT)
                    - chance(odds_of(v.sum()));
    if (std::abs(error) >= LEAST_ERROR) teach_voices(v, error, 64 * LESSON_EVAL / 100, false);
}

// TakeEval, ours: the quiet moves learn from the change that they made to the static eval, before any search, and the captures
// did not. The history of a capture learns from its change against the usual one for such a victim. The capture led to pos
[[gnu::noinline]] static void teach_take_by_eval(const Position& pos, Piece taker, Move m, int change) {
    const PieceType victim = m.is_en_passant() ? PAWN : pos.captured_type();
    if (victim == PT_NONE) return;
    const int above = worker->usual_take[int(victim)].hear(int64_t(std::clamp(change, -1000, 1000)) << 8, 1024) / 256;
    history_step(worker->capture_history[int(taker)][int(m.to())][int(victim)], std::clamp(8 * above, -1000, 1000));
}

// What the node says of one move beside the moves' tables: an entry of each of its small tables
struct NodeVoices {
    int32_t* entry[5];
    int sum() const { return *entry[0] + *entry[1] + *entry[2] + *entry[3] + *entry[4]; }
};

// What the small tables of own-tables say of one move: an entry of each that is on, and how far it moves for a whole error,
// thousandths of a unit. Without a switch there is none
struct Facts {
    static constexpr int MOST = 17;   // one for each table that find_facts asks
    int32_t* entry[MOST];
    int rate[MOST];
    int count = 0;
    void add(int32_t& e, int r) {
        entry[count] = &e;
        rate[count++] = r;
    }
    int sum() const {
        int s = 0;
        for (int i = 0; i < count; ++i) s += *entry[i];
        return s;
    }
    // The sum in points, as the voices have it
    int points() const { return int(int64_t(sum()) * ODDS / 65536); }
    void learn(int error) const {
        for (int i = 0; i < count; ++i) *entry[i] += error * 16 * rate[i] / 1000;
    }
};

// The squares from which a piece of each type of color c attacks square s, or guards it
inline void seen_from(const Position& pos, Color c, Square s, Bitboard (&from)[6]) {
    const Bitboard occ = pos.pieces(), across = bishop_attacks_bb(s, occ), along = rook_attacks_bb(s, occ);
    from[PAWN] |= pawn_attacks_bb(~c, s);
    from[KNIGHT] |= knight_attacks_bb(s);
    from[BISHOP] |= across;
    from[ROOK] |= along;
    from[QUEEN] |= across | along;
    from[KING] |= king_attacks_bb(s);
}

// The piece that one of the last two moves brought to a square, as the quiet moves of the side to move see it: what it
// attacks, from where each kind of piece sees it, and from where the pieces of the side to move or of the other that it
// attacks, with the lines to them
struct LastMoved {
    bool stands = false;   // whether there is such a piece
    Square at = SQUARE_NONE;
    Bitboard reach = 0, lines = 0;
    Bitboard sees_it[6] = {}, sees_targets[6] = {};

    LastMoved(const Position& pos, Move last, Color owner) {
        if (last == MOVE_NONE || last == MOVE_NULL || !(pos.pieces(owner) & square_bb(last.to()))) return;
        stands = true;
        at = last.to();
        const Bitboard occ = pos.pieces();
        switch (pos.piece_type_on(at)) {
            case PAWN: reach = pawn_attacks_bb(owner, at); break;
            case KNIGHT: reach = knight_attacks_bb(at); break;
            case BISHOP: reach = bishop_attacks_bb(at, occ); break;
            case ROOK: reach = rook_attacks_bb(at, occ); break;
            case QUEEN: reach = queen_attacks_bb(at, occ); break;
            default: reach = king_attacks_bb(at);
        }
        const Color us = pos.side_to_move();
        seen_from(pos, us, at, sees_it);
        for (Bitboard targets = reach & pos.pieces(~owner); targets;) {
            const Square target = pop_lsb(targets);
            seen_from(pos, us, target, sees_targets);
            lines |= between_bb(at, target);
        }
    }

    // AnswerClass, for the opponent's piece: the move takes aim at it, leaves its attack, guards what it attacks, steps
    // into its line, or none of these
    int answer(PieceType pt, Move m) const {
        const Bitboard to = square_bb(m.to());
        const bool leaves = (reach & square_bb(m.from())) && !(reach & to);
        return sees_it[pt] & to ? 1 : leaves ? 2 : sees_targets[pt] & to ? 3 : lines & to ? 4 : 0;
    }
    // PlanClass, for our own: the same piece goes on, or another one guards it, aims at what it attacks, goes where it
    // attacks, or none of these
    int plan(PieceType pt, Move m) const {
        const Bitboard to = square_bb(m.to());
        return m.from() == at ? 1 : sees_it[pt] & to ? 2 : sees_targets[pt] & to ? 3 : reach & to ? 4 : 0;
    }
};

// ThreatSquare: where the side to move's most valuable piece in danger stands. In check that is the king, else the first
// from the queen down that a lesser piece attacks or that is attacked and has no guard, SQUARE_NONE for none
inline Square piece_in_danger(const Position& pos) {
    const Color us = pos.side_to_move();
    if (pos.is_check()) return pos.king_sq(us);
    const Bitboard ours = pos.pieces(us), minors = pos.pieces(KNIGHT) | pos.pieces(BISHOP);
    Bitboard lesser = pos.pieces(PAWN) | minors | pos.pieces(ROOK);
    for (const PieceType pt : {QUEEN, ROOK, BISHOP, KNIGHT}) {
        if (pt == ROOK) lesser = pos.pieces(PAWN) | minors;
        if (pt == BISHOP) lesser = pos.pieces(PAWN);
        for (Bitboard b = pos.pieces(us, pt); b;) {
            const Square s = pop_lsb(b);
            const Bitboard seen = pos.attackers_to(s);
            if ((seen & ~ours) && ((seen & ~ours & lesser) || !(seen & ours))) return s;
        }
    }
    return SQUARE_NONE;
}

// LineClass: the pieces of the side to move that stand between one of its sliders and an enemy piece, each with the line that
// it has to leave, and the lines on which a slider attacks an enemy piece. Pawns count as no such piece
struct OwnLines {
    struct Line {
        Square piece;   // the piece in between, or the slider itself
        Bitboard squares;
    };
    Line closed[16], open[16];
    int closed_count = 0, open_count = 0;

    void find(const Position& pos) {
        const Color us = pos.side_to_move();
        const Bitboard occ = pos.pieces(), prey = pos.pieces(~us) & ~pos.pieces(PAWN);
        for (Bitboard sliders = pos.pieces(us, BISHOP, ROOK) | pos.pieces(us, QUEEN); sliders;) {
            const Square s = pop_lsb(sliders);
            const PieceType pt = pos.piece_type_on(s);
            const auto sees = [&](Bitboard o) {
                return (pt == ROOK ? 0 : bishop_attacks_bb(s, o)) | (pt == BISHOP ? 0 : rook_attacks_bb(s, o));
            };
            const Bitboard seen = sees(occ);
            for (Bitboard b = seen & prey; b && open_count < 16;) open[open_count++] = {s, between_bb(s, pop_lsb(b))};
            for (Bitboard b = seen & pos.pieces(us); b && closed_count < 16;) {
                const Square between = pop_lsb(b);
                if (const Bitboard behind = sees(occ ^ square_bb(between)) & ~seen & prey)
                    closed[closed_count++] = {between, between_bb(s, lsb(behind))};
            }
        }
    }
    // 1 for a move that opens a line, 2 for one that closes one, 0 for the others
    int kind(Move m) const {
        for (int i = 0; i < closed_count; ++i)
            if (closed[i].piece == m.from() && !(closed[i].squares & square_bb(m.to()))) return 1;
        for (int i = 0; i < open_count; ++i)
            if (open[i].piece != m.from() && (open[i].squares & square_bb(m.to()))) return 2;
        return 0;
    }
};

// GiftKing: the squares that a king on s reaches in two steps
inline Bitboard near_king(Square s) {
    Bitboard near = king_attacks_bb(s);
    for (Bitboard b = near; b;) near |= king_attacks_bb(pop_lsb(b));
    return near;
}

// ReasonGone: what became of the reason why the last move of that piece to that square failed. The opponent's move that refuted
// it is still there, or its piece or what it took has left (2), or it was the eval or a pass (3). 0 where none is known
inline int reason_now(const Position& pos, Piece pc, Move m) {
    const SearchWorker::Reason& why = worker->reasons[int(pc)][int(m.to())];
    if (!why.stands) return 0;
    if (why.by == MOVE_NONE) return 3;
    return pos.piece_on(why.by.from()) == why.piece && pos.piece_on(why.by.to()) == why.target ? 1 : 2;
}

// What a node knows for the small tables, worked out once, at its first quiet move. A pointer is null where a table has
// nothing to say
struct NodeFacts {
    const Position& board;
    LastMoved theirs, ours;
    OwnLines lines;
    int32_t (*threat)[64] = nullptr;    // the part for our piece in danger
    int32_t (*coarse)[16] = nullptr;    // for the opponent's last move
    int32_t (*branch)[64] = nullptr;    // for the root's move
    int32_t (*both)[16] = nullptr;      // for the last move of either side
    int32_t* kin = nullptr;             // for the node's label and its hash move
    int32_t* unplayed = nullptr;        // for the node's label
    int32_t* replied = nullptr;         // for the node's label
    int32_t* once_best = nullptr;       // for the node's label
    int32_t* reach = nullptr;           // for the node's label
    Bitboard lesser[6] = {};            // LesserFor: what pieces less than each type attack, on the other side
    Bitboard leaves = 0;                // and our pieces that stand there
    Move hash_move;
    Move plan = MOVE_NONE;              // the move that we wanted to play two plies before and did not
    Move reply = MOVE_NONE;             // the move that refuted the opponent's last one when it was tried before
    Move former;                        // the best move before the hash move

    NodeFacts(const Position& pos, const Stack* ss, const Stack* root, FactOdds& odds, const SPSAParams& sp, Move tt_move,
              Move former_move, int label)
        : board(pos), theirs(pos, own_on(sp.answer_class) ? (ss - 1)->current_move : MOVE_NONE, ~pos.side_to_move()),
          ours(pos, own_on(sp.plan_class) ? (ss - 2)->current_move : MOVE_NONE, pos.side_to_move()), hash_move(tt_move),
          former(former_move) {
        const Move last = (ss - 1)->current_move;
        if (former != MOVE_NONE) once_best = &odds.former[label];
        if (own_on(sp.reach_for) && !pos.is_check()) reach = odds.reach[label];
        if (own_on(sp.threat_square))
            if (const Square s = piece_in_danger(pos); s != SQUARE_NONE) threat = odds.threat[int(s)];
        if (own_on(sp.coarse_reply) && (ss - 1)->moved_piece != NO_PIECE)
            coarse = odds.coarse[int((ss - 1)->moved_piece) * 16 + block_of(last.to())];
        if (own_on(sp.root_branch)) branch = odds.branch[int(root->current_move.to())];
        if (own_on(sp.both_last) && (ss - 1)->moved_piece != NO_PIECE && (ss - 2)->moved_piece != NO_PIECE)
            both = odds.both[block_of(last.to())][block_of((ss - 2)->current_move.to())];
        if (own_on(sp.kin_class) && tt_move != MOVE_NONE) kin = odds.kin[label][tt_move.is_capture() ? 1 : 0];
        if (own_on(sp.line_class)) lines.find(pos);
        if (own_on(sp.plan_move) && ss->ply >= 2 && (ss - 2)->wanted != (ss - 2)->current_move) {
            plan = (ss - 2)->wanted;
            unplayed = &odds.wanted[label];
        }
        if (own_on(sp.last_reply) && (ss - 1)->moved_piece != NO_PIECE) {
            reply = worker->reasons[int((ss - 1)->moved_piece)][int(last.to())].by;
            replied = &odds.reply[label];
        }
        if (own_on(sp.lesser_for)) {
            const Color us = pos.side_to_move();
            const Bitboard occ = pos.pieces();
            Bitboard by = lesser[KNIGHT] = lesser[BISHOP] = pawn_attacks_bb(~us, pos.pieces(~us, PAWN));
            for (Bitboard b = pos.pieces(~us, KNIGHT); b;) by |= knight_attacks_bb(pop_lsb(b));
            for (Bitboard b = pos.pieces(~us, BISHOP); b;) by |= bishop_attacks_bb(pop_lsb(b), occ);
            lesser[ROOK] = by;
            for (Bitboard b = pos.pieces(~us, ROOK); b;) by |= rook_attacks_bb(pop_lsb(b), occ);
            lesser[QUEEN] = by;
            for (const PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) leaves |= pos.pieces(us, pt) & lesser[pt];
        }
    }

    // The board in sixteen blocks of four squares
    static int block_of(Square s) { return int(s) / 16 * 4 + int(s) % 8 / 2; }
};

// Finds the entries of the small tables that speak for the quiet move m by piece pc, at a node whose eval lies so far above
// alpha
inline Facts find_facts(FactOdds& odds, const NodeFacts& node, Piece pc, Move m, int above) {
    const SPSAParams& sp = SPSAParams::get();
    const int us = int(piece_color(pc));
    const PieceType pt = piece_kind(pc);
    Facts facts;
    // FocusTo and FocusFrom, ours: the big tables need many lessons before they speak. A table with one entry a square
    // learns at once and says where things happen now
    if (own_on(sp.focus_to)) facts.add(odds.to[us][int(m.to())], 125);
    if (own_on(sp.focus_from)) facts.add(odds.from[us][int(m.from())], 125);
    // AnswerClass and PlanClass, ours: what a move has to do with the last one is known at a move's first visit
    if (own_on(sp.answer_class) && node.theirs.stands) facts.add(odds.answer[pt][node.theirs.answer(pt, m)], 30);
    if (own_on(sp.plan_class) && node.ours.stands) facts.add(odds.plan[pt][node.ours.plan(pt, m)], 30);
    // ThreatSquare, ours: which moves answer a threat is learned, where a fixed bonus only knows moving away
    if (node.threat) facts.add(node.threat[int(pc)][int(m.to())], 110);
    // CoarseReply, ours: the replies once more, with both moves told apart by blocks of four squares only. One entry stands
    // for sixteen of the fine table, so it speaks where that one knows nothing yet
    if (node.coarse) facts.add(node.coarse[pt][NodeFacts::block_of(m.to())], 60);
    // RootBranch, ours: all positions below one move of the root share what it changed, and the replies look back four plies
    // at the most, so deep in the tree nothing else tells where the line comes from
    if (node.branch) facts.add(node.branch[int(pc)][int(m.to())], 60);
    // BothLast, ours: a sum of tables cannot say that a move is good only after two moves together. One table by both, with
    // the squares told apart by blocks of four, can
    if (node.both) facts.add(node.both[int(pc)][NodeFacts::block_of(m.to())], 60);
    // KinClass, ours: the hash move has failed when the others come, so a move of the same piece, one to the same square or
    // one to the square that it would leave has a fate of its own
    if (node.kin && m != node.hash_move)
        facts.add(node.kin[m.from() == node.hash_move.from() ? 1 : m.to() == node.hash_move.to() ? 2
                           : m.to() == node.hash_move.from() ? 3 : 0], 30);
    // LineClass, ours: tables by squares see the piece that moves and not the one behind it, whose line it opens
    if (own_on(sp.line_class)) facts.add(odds.line[pt][node.lines.kind(m)], 30);
    // PlanMove, ours: the best move that we knew two plies before is seldom spoilt by one other move of each side. The
    // tables know it as good in general, and here it was good a moment ago
    if (node.unplayed && m == node.plan) facts.add(*node.unplayed, 60);
    // ReasonGone, ours: a move fails for a reason, and the reason is mostly a piece that takes something. Where that piece or
    // its target has left since, the bad word of the tables is out of date
    if (own_on(sp.reason_gone)) facts.add(odds.reason[pt][reason_now(node.board, pc, m)], 30);
    // LastReply: the move that refuted the opponent's last one when it was tried before (the countermove, Uiterwijk, 1992), by a
    // learned chance in place of a fixed bonus
    if (node.replied && m == node.reply) facts.add(*node.replied, 60);
    // FormerBest, ours: a hash entry forgets its best move when another one is better, and that one is the first to ask when
    // the new one fails
    if (node.once_best && m == node.former) facts.add(*node.once_best, 60);
    // ReachFor, ours: a move beats alpha where the eval and what the move changes reach beyond it together, which no sum of
    // tables can say. What the same move changed when it was last made stands for its change
    if (node.reach) {
        const int change = worker->last_change[us][m.raw() & 0xFFF];
        facts.add(node.reach[change == 0 ? 17 : std::clamp((above + change + 425) / 50, 0, 16)], 30);
    }
    // LesserFor, ours, in place of the two fixed amounts of the order: what it is worth to enter or to leave the attack of a
    // lesser piece is learned for each piece, and then the pruning hears of it too
    if (own_on(sp.lesser_for))
        facts.add(odds.lesser[pt][(node.lesser[pt] & square_bb(m.to()) ? 2 : 0) + (node.leaves & square_bb(m.from()) ? 1 : 0)], 30);
    // TheirBest, ours: a square that the opponent's pieces want is often ours to take first
    if (own_on(sp.their_best)) {
        const int works = odds.works[us ^ 1][int(m.to())];
        facts.add(odds.their[pt][works < -150 ? 0 : works < 0 ? 1 : works < 150 ? 2 : works < 500 ? 3 : 4], 30);
    }
    return facts;
}

// The same at the node of ss, whose knowledge is worked out at the first question
[[gnu::noinline]] static Facts facts_here(std::optional<NodeFacts>& node, const Position& pos, const Stack* ss, Move tt_move,
                                          Move former, int label, Move m, int above) {
    if (!node) node.emplace(pos, ss, worker->stack, worker->fact_odds, SPSAParams::get(), tt_move, former, label);
    return find_facts(worker->fact_odds, *node, pos.piece_on(m.from()), m, above);
}

// What the small tables of the captures say of one of them, or of a promotion: whether it loses by exchange and gives check,
// at a node of that label and depth that has searched so many moves, whose eval lies so far above alpha, and where the last
// move went. The first entry is the node's own
[[gnu::noinline]] static Facts find_take(const Position& pos, Move m, bool loses, bool gives_chk, int node_label, int depth,
                                         int searched, int above, Square last_to) {
    TakeOdds& odds = worker->take_odds;
    const Piece taker = pos.piece_on(m.from());
    const int victim = m.is_en_passant() ? int(PAWN) : m.is_capture() ? int(pos.piece_type_on(m.to())) : 5;
    const int reach = node_label >= 3 ? 0 : above + (victim < 5 ? CAPTURE_FUT_VICTIM[victim] : 0);   // in check there is no eval
    Facts facts;
    facts.add(odds.place[node_label][std::min(depth, 16) - 1][std::min(searched, 3)], LESSON_NODE);
    facts.add(odds.trade[loses ? 1 : 0][piece_kind(taker)][victim], LESSON_NODE);
    facts.add(odds.square[int(taker)][int(m.to())], 60);
    facts.add(odds.lacks[node_label][std::clamp((reach + 850) / 100, 0, 16)], LESSON_NODE);
    facts.add(odds.kind[gives_chk ? 1 : 0][m.to() == last_to ? 1 : 0], LESSON_NODE);
    return facts;
}

// What the weights of the voices add to their sum, in points (VoiceWeights)
inline int weighed_part(const Voices& v, const int32_t* weights) {
    int64_t part = 0;
    for (int i = 0; i < Voices::COUNT; ++i) part += int64_t(weights[i] - VoiceWeights::ONE) * *v.entry[i];
    return int(part >> 24);
}
// The same for the weights by the lessons that each entry has had (VoiceSure)
inline int sure_part(const Voices& v) {
    int64_t part = 0;
    for (int i = 0; i < Voices::COUNT; ++i)
        part += int64_t(worker->voice_weights.by_lessons[i][*v.entry[i] & 15] - VoiceWeights::ONE) * *v.entry[i];
    return int(part >> 24);
}
// A weight's step for that error, 0.004 times it and what the voice said, both in whole units
inline void teach_weight(int32_t& weight, int error, int says) {
    weight = int32_t(std::clamp<int64_t>(weight + int64_t(error) * says / 430, VoiceWeights::ONE / 4,
                                         3 * int64_t(VoiceWeights::ONE)));
}

// What speaks for a move beside its voices and the node: the weights of the voices, in points, and the small tables, in
// 65536ths of a unit
struct MoreOdds {
    int points = 0, odds = 0;
};

// The error of the chance that all of them gave a move, in 4096ths, whose outcome is 4096 where it beat alpha and 0 where not
inline int error_of(const Voices& v, const NodeVoices& node, MoreOdds more, int outcome) {
    return outcome - chance(odds_of(v.sum() + more.points) + node.sum() + more.odds);
}

// The small tables and the weights of the voices learn from that error. Returns what they said before
[[gnu::noinline]] static MoreOdds teach_more(const Voices& v, const NodeVoices& node, const Facts& facts, int32_t* weights,
                                             int outcome) {
    const bool sure = worker->own.sure;
    const MoreOdds more{(weights ? weighed_part(v, weights) : 0) + (sure ? sure_part(v) : 0), facts.sum()};
    const int error = error_of(v, node, more, outcome);
    facts.learn(error);
    for (int i = 0; i < Voices::COUNT; ++i) {
        if (weights) teach_weight(weights[i], error, *v.entry[i]);
        if (sure) teach_weight(worker->voice_weights.by_lessons[i][*v.entry[i] & 15], error, *v.entry[i]);
    }
    return more;
}

// The lesson of a search: the outcome of the move of v, searched where so many plies were left. It counts so many percent
// for the voices
inline void teach_by_search(const Voices& v, const NodeVoices& node, MoreOdds more, int outcome, int depth, int percent) {
    const bool beat_alpha = outcome > 2048;
    const int error = error_of(v, node, more, outcome);
    const Pace& pace = worker->pace;
    for (int32_t* entry : node.entry) *entry += error * 16 * pace.node / 1000;
    if (std::abs(error) < LEAST_ERROR) return;
    const int weight = 64 * (100 + pace.ply * std::min(depth - 1, LESSON_PLY_MAX)) / 100;
    teach_voices(v, error, (beat_alpha ? weight * LESSON_SUCCESS / 100 : weight) * percent / 100, true);
}

// EvasionTeach, ours: most checks are met in the captures search, at the ends of the lines, and what a quiet evasion was worth
// there teaches the tables by half a lesson. What the node says of its chance is taken from nodes in check at depth 1 that
// have searched as many moves
[[gnu::noinline]] static void teach_evasion(const Position& pos, const Stack* ss, Move m, bool beat_alpha, int searched) {
    Voices v;
    const int says = find_voices_here(pos, ss, m, v);
    const int error = (beat_alpha ? 4096 : 0) - chance(odds_of(says) + worker->node_odds.place[3][0][std::min(searched, 3)]);
    v.apart = rows_apart(ss);
    if (std::abs(error) >= LEAST_ERROR) teach_voices(v, error, 32, true);
}

inline Value eval_cached(const Position& pos) {
    // Known endgames are taken as they are: no cache, and no correction, whose
    // hashed keys would add position-dependent noise to the mating gradient
    Value known;
    if (known_endgame(pos, known)) return known;

    const Value eval = cached_evaluate(pos, false);
    return Value(eval + std::clamp(get_total_correction(pos), -200, 200));
}

// The eval cache's value without the correction: the TT keeps the
// uncorrected eval, and every read adds the current correction
inline Value eval_cached_raw(const Position& pos) {
    return cached_evaluate(pos, false);
}

// The static eval of a node about to be searched, from its side to move and not in check: its hash entry's, or the eval
// cache's, which keeps a fresh one for the node itself. So the network is asked once
inline Value eval_ahead(const Position& pos) {
    Value known;
    if (known_endgame(pos, known)) return known;
    const TTEntry* const entry = TT.peek(pos.key());
    const Value raw = entry && entry->eval() != VALUE_INFINITE ? entry->eval() : eval_cached_raw(pos);
    return Value(raw + std::clamp(get_total_correction(pos), -200, 200));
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
    const Value base = Value(eval_cached_raw(pos) + std::clamp(get_total_correction(pos), -200, 200));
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
// inverted place, so that of equal scores the earliest wins. With a LENGTH the list has that many entries and the steps
// are written out, without a jump.
template <int LENGTH = 0>
static ScoredMove* best_scored(ScoredMove* it, ScoredMove* end) {
#if defined(__GNUC__) || defined(__clang__)
    static_assert(sizeof(ScoredMove) == 8 && offsetof(ScoredMove, value) == 4, "a score is its move's second half");
    if (const int n = LENGTH ? LENGTH : int(end - it); n >= 8) {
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

// What the scores of a node's quiet moves are made of: the rows of the tables of log odds that a move's place finds, and
// the one that its two squares find, and by the type of the piece that moves the squares that a lesser piece attacks
// and those from which it gives check
struct QuietScores {
    const int16_t* rows[7];
    const int16_t* by_squares;
    Bitboard lesser[6];
    Bitboard checks[6];
    Move hash_move;
};

// Two numbers for each type of piece: 0, and what a move loses that enters a square attacked by a lesser piece
static constexpr std::array<int, 12> LESSER_WORTH = [] {
    std::array<int, 12> t{};
    for (int i = 0; i < 6; ++i) t[2 * i + 1] = ORDER_LESSER[i] * ODDS / 1000;
    return t;
}();

// Gives every quiet move in [it, end) the sum of its log odds, less its worth where it enters a square that a lesser piece
// attacks. The hash move, already searched, gets -1. The moves to a square that gives check are listed in found, whose
// new end is returned. Every node that looks at its quiet moves comes here, so nothing in the loop is a jump, and it is
// a function of its own because the rows find room in the registers only here
template <int ROWS>
[[gnu::noinline]] static ScoredMove** score_quiets(const QuietScores& q, ScoredMove* it, ScoredMove* const end,
                                                   ScoredMove** found) {
    const int16_t* rows[ROWS];
    for (int i = 0; i < ROWS; ++i) rows[i] = q.rows[i];
    const int16_t* const by_squares = q.by_squares;
    for (; it != end; ++it) {
        const unsigned place = it->place, kind = place >> 6;
        int score = by_squares[it->move.raw() & 0xFFF];
        for (int i = 0; i < ROWS; ++i) score += rows[i][place];
        score -= LESSER_WORTH[kind * 2 + (q.lesser[kind] >> (place & 63) & 1)];
        it->value = it->move == q.hash_move ? -1 : score;
        *found = it;
        found += q.checks[kind] >> (place & 63) & 1;
    }
    return found;
}

// The quiet moves that give check, without promotions or castling, built from the enemy king's square instead of
// testing every quiet move: the moves to an empty check square (CheckSquares), and those moves of a blocker for which
// move_gives_check says so.
static ScoredMove* gen_quiet_checks(const Position& pos, ScoredMove* list) {
    const Color us = pos.side_to_move();
    const Bitboard occ = pos.pieces();
    const Bitboard empty = ~occ;
    const CheckSquares cs(pos);
    const Bitboard blockers = cs.blockers;
    const Bitboard to_knight = cs.from[KNIGHT] & empty;
    const Bitboard to_bishop = cs.from[BISHOP] & empty;
    const Bitboard to_rook = cs.from[ROOK] & empty;
    const Bitboard to_pawn = cs.from[PAWN] & empty;
    auto emit = [&](Square from, Bitboard targets, Bitboard checks) {
        const bool blocker = blockers & square_bb(from);
        Bitboard b = blocker ? targets : targets & checks;
        while (b) {
            const Move m(from, pop_lsb(b), MF_QUIET);
            if (!blocker || move_gives_check(pos, m)) (list++)->move = m;
        }
    };
    const int up = us == WHITE ? 8 : -8;
    Bitboard pawns = pos.pieces(us, PAWN);
    while (pawns) {
        const Square from = pop_lsb(pawns);
        const Square to = Square(from + up);
        if ((occ & square_bb(to)) || relative_rank(us, to) == RANK_8) continue;
        const bool blocker = blockers & square_bb(from);
        const Move one(from, to, MF_QUIET);
        if ((to_pawn & square_bb(to)) || (blocker && move_gives_check(pos, one))) (list++)->move = one;
        if (relative_rank(us, from) == RANK_2) {
            const Square to2 = Square(from + 2 * up);
            const Move two(from, to2, MF_DOUBLE_PAWN);
            if (!(occ & square_bb(to2))
                && ((to_pawn & square_bb(to2)) || (blocker && move_gives_check(pos, two))))
                (list++)->move = two;
        }
    }
    Bitboard pieces = pos.pieces(us, KNIGHT);
    while (pieces) { const Square s = pop_lsb(pieces); emit(s, knight_attacks_bb(s) & empty, to_knight); }
    pieces = pos.pieces(us, BISHOP);
    while (pieces) { const Square s = pop_lsb(pieces); emit(s, bishop_attacks_bb(s, occ) & empty, to_bishop); }
    pieces = pos.pieces(us, ROOK);
    while (pieces) { const Square s = pop_lsb(pieces); emit(s, rook_attacks_bb(s, occ) & empty, to_rook); }
    pieces = pos.pieces(us, QUEEN);
    while (pieces) {
        const Square s = pop_lsb(pieces);
        emit(s, queen_attacks_bb(s, occ) & empty, to_bishop | to_rook);
    }
    // The king gives no direct check, but may uncover one
    const Square own_king = pos.king_sq(us);
    if (blockers & square_bb(own_king)) emit(own_king, king_attacks_bb(own_king) & empty, 0);
    return list;
}

// ComingDraw: whether the side to move can repeat a position at once. The opponent has just taken his last move back, and
// taking back ours leads to the position before both. So the node is worth a draw at least, and a search that asks for
// less can end. The rule is known (Marcel van Kervinck's thesis on Rookie, 2004, which finds every such move by a table
// of keys), this form without a table is ours
inline bool can_repeat(const Position& pos, const Stack* ss) {
    const Move ours = (ss - 2)->current_move;
    return ss->ply >= 4 && ours && ours != MOVE_NULL && !ours.is_castling() && pos.returns_by(Move(ours.to(), ours.from()));
}

// Quiescence search
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth) {
    ss->refuter = MOVE_NONE;
    ss->by_hash = false;
    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return evaluate(pos, true);
    }
    if (ss->ply > sel_depth) sel_depth = ss->ply;

    // Captures stop at depth -4. A side in check must not stand pat, so
    // evasions go on to the hard cap at -12, where a side with no legal
    // evasion must score as mated, not by its eval.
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
        return eval_cached(pos);
    }

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    const uint64_t nodes_before = local_nodes;
    ++local_nodes;

    if (pos.is_draw()) {
        Value draw_noise = (local_nodes & 2) - 1;
        const Value draw_value = VALUE_DRAW + draw_noise - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
        // A draw returns its own value (contempt and noise) even at or below
        // alpha, so the bound its parent gets is the draw's, not alpha
        return draw_value;
    }
    if (COMING_DRAW >= 50 && alpha < VALUE_DRAW && can_repeat(pos, ss)) {
        const int ours = int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? 1 : -1;
        alpha = std::max(alpha, Value(VALUE_DRAW + int(local_nodes & 2) - 1 - ours * (params.contempt / 2)));
        if (alpha >= beta) return alpha;
    }

    // TT probe. An entry of depth 0 or more is at least as deep as qsearch.
    bool tt_found = false;
    TTEntry* tte = TT.probe(pos.key(), tt_found);
    // Read the slot once: helper threads may rewrite it at any moment, so
    // fields read at different times could mix two positions. The node uses
    // this copy, checked against the key again, and keeps tte only to store.
    const TTEntry tt_entry = *tte;
    tt_found = tt_found && tt_entry.key32 == uint32_t(pos.key() >> 32);
    Value tt_value = tt_found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    Move tt_move = MOVE_NONE;
    bool in_check = pos.is_check();

    if (tt_found) {
        Move m = tt_entry.move();
        // A colliding entry's move may not fit here. Out of check only a
        // capture or a promotion is taken: a quiet check in the entry is
        // searched in its own stage at qsearch's first ply, and not deeper
        if (m && pos.legal(m)
            && (in_check || m.is_capture() || m.is_promotion())) {
            tt_move = m;
        }
        // Mate-range values need repetition context qsearch cannot verify,
        // so cutoffs are restricted to bounded non-mate scores
        if (tt_entry.depth() >= 0 && std::abs(tt_value) < VALUE_KNOWN_WIN) {
            if (tt_value >= beta && (tt_entry.bound() & BOUND_LOWER)) {
                ss->refuter = tt_move;
                ss->by_hash = true;
                return tt_value;
            }
            if (tt_value <= alpha && (tt_entry.bound() & BOUND_UPPER)) {
                ss->by_hash = true;
                return tt_value;
            }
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
            raw_eval = Value(raw_eval + std::max(-200, std::min(200, get_total_correction(pos))));
        } else {
            // Qsearch reads and fills the cache in the HCE's tactical mode
            raw_eval = cached_evaluate(pos, true);
            tt_eval_store = raw_eval;   // uncorrected
            int correction = get_total_correction(pos);
            correction = std::max(-200, std::min(200, correction));
            raw_eval = Value(raw_eval + correction);
        }

        // Draw-clock damping: a decisive eval counts for less as the
        // 50-move draw approaches. Not in a known endgame: there it scales the
        // whole known-win score, so one ply of leaf depth moves it by more than
        // the mating gradient does, and the search follows leaf depth instead.
        // At clock 0 this is the eval itself, so nothing asks whether it is 0.
        eval = known_eg ? raw_eval : Value(raw_eval * (200 - pos.halfmove_clock()) / 200);

        // The node stands pat on the hash value where its bound says more than
        // the static eval. Known from Stockfish (Lucas Braesch, 2013)
        if (tt_found && std::abs(tt_value) < VALUE_KNOWN_WIN
            && (tt_entry.bound() & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = tt_value;

        // Stand pat returns halfway from beta to the eval (beta itself near
        // known-win scores). The shape is Stockfish's (sf_18)
        if (eval >= beta) {
            if (std::abs(int(eval)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN && KO_STAND_HALF < 50)
                return Value((int(eval) + int(beta)) / 2);
            return beta;
        }
        best_value = eval;
        if (eval > alpha) {
            alpha = eval;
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

    // Captures by MVV-LVA, the TT move first
    const int by_cost = in_check ? 0 : own_side(SPSAParams::get().qs_cost);
    const bool by_sister = own_on(SPSAParams::get().sister_take);   // SisterTake, as in the main search
    const bool by_places = own_on(SPSAParams::get().qs_budget) && !in_check;
    int places_16 = 0;   // the places that the captures searched here have taken, in 16ths (QsBudget)
    if (!in_check) {
        for (ScoredMove* it = moves; it != end; ++it) {
            static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
            if (it->move.is_capture()) {
                PieceType captured = it->move.is_en_passant() ? PAWN : pos.piece_type_on(it->move.to());
                PieceType attacker = pos.piece_type_on(it->move.from());
                it->value = pv[captured] * 10 - pv[attacker];
                if (it->move.is_promotion()) it->value += pv[it->move.promotion_type()];
                // QsCost, ours: the captures search holds more than a third of all nodes, and where one capture is enough the
                // best order goes by chance over cost. So one that takes twice the usual nodes counts two pawns less, or more
                if (by_cost)
                    it->value -= by_cost * 31
                               * (worker->costs.of_leaf[int(pos.piece_on(it->move.from()))][int(it->move.to())] / 256);
            } else {
                // Quiet queen promotion: ordered by its material gain (Q - P),
                // between a pawn capturing a queen and one capturing a rook
                it->value = (pv[QUEEN] - pv[PAWN]) * 10 - pv[PAWN];
            }
            if (it->move == tt_move) it->value += 1000000;
            if (by_sister && it->move == ss->last_take) it->value += 500000;
        }
    } else {
        // Evasions: the TT move, then captures by MVV-LVA, then the rest by
        // history. EvasionOdds, ours: the rest by the log odds that order the
        // quiet moves everywhere else, in place of the three older histories
        static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
        const QuietRows rows(worker, ss, pos.side_to_move());
        const bool by_odds = own_part(&SPSAParams::evasion_odds);
        for (ScoredMove* it = moves; it != end; ++it) {
            const Move m = it->move;
            if (m == tt_move)
                it->value = 4000000;
            else if (m.is_capture()) {
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                it->value = 2000000 + pv[captured] * 10 - pv[pos.piece_type_on(m.from())];
            } else if (m.is_promotion())
                it->value = 1900000;
            else if (by_odds) {
                Voices v;
                it->value = find_voices_here(pos, ss, m, v);
            } else
                it->value = combined_history(quiet_history(rows, pos.piece_type_on(m.from()), m));
        }
    }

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

        if (in_check) {
            // For evasions, legal() check already done by MOVES_LEGAL
        } else if (!pos.legal(it->move, true)) {
            continue;
        }
        TT.prefetch(pos.key_after(it->move));   // loads during the exchange test below

        // Skip captures that fail the SEE threshold (never promotions or
        // evasions). The threshold falls with depth, tolerating worse captures.
        if (!in_check && !it->move.is_promotion()
            && !pos.see_ge(it->move, Value(SPSAParams::get().qs_see_coeff * depth))) {
            continue;
        }

        // Two captures are enough, as in Stockfish (Michael Chaly, 2020), and one
        // whose victim and a margin do not lift the eval to alpha is not tried. The
        // node still claims that sum (the chessprogramming wiki's delta pruning, in
        // Stockfish from the start). A promotion, a check and a recapture are tried
        // all the same
        if (!in_check && !it->move.is_promotion() && best_value > -VALUE_KNOWN_WIN
            && it->move.to() != (ss - 1)->current_move.to()) {
            const PieceType victim = it->move.is_en_passant() ? PAWN : pos.piece_type_on(it->move.to());
            const Value most = Value(eval + 240 + CAPTURE_FUT_VICTIM[victim]);
            // QsBudget, ours: enough is what two captures usually take in nodes. One that was dear counts up to three of
            // them, a cheap one a half
            const bool enough = by_places ? places_16 >= 32 : moves_searched >= 2;
            if ((enough || most <= alpha) && !CheckSquares(pos).gives_check(pos, it->move)) {
                if (!enough) best_value = std::max(best_value, most);
                continue;
            }
        }

        note_move(worker, ss, in_check, it->move, pos.piece_on(it->move.from()));

        if (!pos.do_move(it->move)) {
            continue;   // refused, and the position is unchanged: nothing to undo
        }
        prefetch_eval_cache(pos.key());

        moves_searched++;

        const uint64_t nodes_until = local_nodes;
        Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);

        // A stopped search's value is not used
        if (stop.load(std::memory_order_relaxed)) {
            pos.undo_move(it->move);
            return VALUE_ZERO;
        }

        pos.undo_move(it->move);

        if (by_places)
            places_16 += places_taken(worker->costs.of_leaf_place[std::clamp(-depth, 0, 7)], local_nodes - nodes_until);
        // QsCost learns what it took to refute the capture, against the usual at this ply of the captures search
        if (by_cost && value <= alpha)
            learn_cost(worker->costs.of_leaf_ply[std::clamp(-depth, 0, 7)],
                       worker->costs.of_leaf[int(pos.piece_on(it->move.from()))][int(it->move.to())], local_nodes - nodes_until);

        if (in_check && own_on(SPSAParams::get().evasion_teach) && !it->move.is_capture() && !it->move.is_promotion())
            teach_evasion(pos, ss, it->move, value > alpha, moves_searched - 1);

        if (value >= beta) {
            // A cutoff proves a lower bound and names the move that proved
            // it: keep both, so the next visit cuts on the bound or tries that
            // move first.
            ss->refuter = it->move;
            if (own_on(SPSAParams::get().sister_take) && it->move.is_capture()) ss->last_take = it->move;
            if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
                tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0,
                          it->move, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation(),
                          note_effort(nodes_before, 0, BOUND_LOWER));
            }
            return value;  // fail-soft
        }
        if (value > best_value) {
            best_value = value;
            if (value > alpha) alpha = value;
        }
    }

    // Quiet checks at qsearch's second ply, outside check: after the captures, a
    // quiet move that gives check and loses nothing by exchange is searched (the
    // chessprogramming wiki's checks in quiescence). Its child is in check and
    // searches its evasions. The moves come straight from the enemy king's square,
    // so finding them costs little. The capture list's storage is reused. At the
    // first ply they brought nothing in games
    if (!in_check && depth == -1 && KO_QS_CHECKS < 50 && !stop.load(std::memory_order_relaxed)) {
        end = gen_quiet_checks(pos, moves);
        for (ScoredMove* it = moves; it != end; ++it) {
            const Move m = it->move;
            if (!pos.legal(m, true) || !pos.see_ge(m, VALUE_ZERO))
                continue;
            // QsCheckOdds, ours: a check whose log odds lie below those of the usual check here is left out. So the rule
            // finds its own bar, as a running mean
            if (own_part(&SPSAParams::qs_check_odds)) {
                Voices v;
                const int says = find_voices_here(pos, ss, m, v);
                worker->usual_check += (says * 16 - worker->usual_check) / 256;
                if (says * 16 < worker->usual_check) continue;
            }
            note_move(worker, ss, false, m, pos.piece_on(m.from()));
            if (!pos.do_move(m)) {
                continue;   // refused, and the position is unchanged: nothing to undo
            }
            prefetch_eval_cache(pos.key());
            moves_searched++;
            Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return VALUE_ZERO;
            }
            pos.undo_move(m);
            if (value >= beta) {
                ss->refuter = m;
                if (TT.should_store(tte, tt_found, 0))
                    tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0, m, tt_eval_store,
                              TT.generation(), note_effort(nodes_before, 0, BOUND_LOWER));
                return value;  // fail-soft
            }
            if (value > best_value) {
                best_value = value;
                if (value > alpha) alpha = value;
            }
        }
    }

    if (in_check && moves_searched == 0) {
        return -VALUE_MATE + ss->ply;
    }

    // should_store keeps deeper entries. The cutoffs above stored their own
    // lower bounds, so this value is below beta: an upper bound.
    // TinyOut, ours: an entry is worth the search that it spares. A leaf that tried nothing took one node, and its eval is in
    // the eval cache, so it takes no other entry's place
    if (own_on(SPSAParams::get().tiny_out) && !tt_found && local_nodes - nodes_before == 1) return best_value;
    if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
        tte->save(pos.key(), value_to_tt(best_value, ss->ply), false, BOUND_UPPER, 0,
                  MOVE_NONE, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation(),
                  note_effort(nodes_before, 0, BOUND_UPPER));
    }

    return best_value;
}

// Hindsight depth, the ply that a node gains or loses by what its parent did: a
// parent reduced 3 or more while the opponent is not worsening was likely
// reduced too far, so add a ply. Otherwise a high sum of both plies' evals takes
// one off, whether or not the parent was reduced, but not where it was searched
// deeper than its depth. With StandFor the parent looks at this eval itself, when
// it reduces the move, and nothing is mended here.
inline int hindsight(const Stack* parent, Depth depth, Value eval) {
    if (worker->own.stand_for) return 0;
    // Summed up without a jump, which the processor would guess wrong too often
    const bool deeper = (parent->reduction >= 3) & (eval <= -parent->static_eval);
    const bool shallower = (parent->reduction >= 0) & (depth >= 2) & (eval + parent->static_eval > 195);
    return int(deeper) - int(shallower & !deeper);
}

// Main search function (internal worker)
[[maybe_unused]] static Value search_worker(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cut_node) {
    ss->refuter = MOVE_NONE;
    ss->by_hash = false;
    Value original_alpha = alpha;
    Move best_move_found = MOVE_NONE;

    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return eval_cached(pos);
    }
    if (ss->ply > sel_depth) sel_depth = ss->ply;

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    if (pos.is_draw()) {
        Value draw_noise = (local_nodes & 2) - 1;
        const Value draw_value = VALUE_DRAW + draw_noise - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
        // A draw returns its own value (contempt and noise) even at or below
        // alpha, so the bound its parent gets is the draw's, not alpha
        return draw_value;
    }

    // A horizon node (depth <= 0) is counted by qsearch, which it calls below: count it once
    const uint64_t nodes_before = local_nodes;
    if (depth > 0) {
        ++local_nodes;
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
    if (depth > 0 && COMING_DRAW >= 50 && alpha < VALUE_DRAW && can_repeat(pos, ss)) {
        const int ours = int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? 1 : -1;
        alpha = std::max(alpha, Value(VALUE_DRAW + int(local_nodes & 2) - 1 - ours * (params.contempt / 2)));
    }
    if (alpha >= beta) {
        return alpha;
    }

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    // Quiescence search at depth 0
    if (depth <= 0) {
        return qsearch(pos, ss, alpha, beta, 0);
    }

    // The cutoffs two plies down are counted from this node's entry (the stack has six entries to spare)
    (ss + 2)->cutoff_count = 0;

    // Transposition table lookup. do_move and do_null_move already prefetched
    // this entry when they finished the key. A singular test searches the node
    // without one move and keeps an entry of its own, under a key that holds the
    // move left out. So its result serves the next test of that move, and the best
    // of the other moves comes first there. Stockfish had such an entry up to
    // version 8 (Joona Kiiski, 2009)
    const Move left_out = ss->excluded_move;
    const uint64_t node_key = left_out ? pos.key() ^ uint64_t(left_out.raw()) * 0x9E3779B97F4A7C15ULL : pos.key();
    bool found;
    TTEntry* tte = TT.probe(node_key, found);
    // One read of the slot, as in qsearch: the node uses this copy, checked
    // against the key again, and keeps tte only to store
    const TTEntry tt_entry = *tte;
    found = found && tt_entry.key32 == uint32_t(node_key >> 32);

    // A colliding entry's move may not fit here: check it in full
    Move tt_move = MOVE_NONE;
    if (found) {
        Move m = tt_entry.move();
        if (m && m.from() < SQUARE_NONE && m.to() < SQUARE_NONE && pos.legal(m)) {
            tt_move = m;
        }
    }
    if (!left_out) ss->wanted = tt_move;   // PlanMove
    const Move former = found && own_on(SPSAParams::get().former_best) ? tt_entry.former() : MOVE_NONE;
    Value tt_value = found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    // probe() ages depth() by a ply per search since the store, so stale
    // entries lose cutoff authority and replacement priority together.
    Depth tt_depth = found ? tt_entry.depth() : DEPTH_ZERO;
    // The bound as probed: the cutoff and the singular test read this, not the
    // slot, which the null move or ProbCut may have overwritten since
    const int tt_bound_probed = found ? int(tt_entry.bound()) : 0;
    // How often its move has come back, in 65536ths, against the usual number of such entries (HeldMove). And the same of how
    // often the position has failed low in a row (HeldLow)
    int held_more = 0, low_more = 0;
    if (found && tt_entry.move() && own_side(SPSAParams::get().held_move)) {
        held_more = tt_entry.held() * 65536 - worker->usual_held;
        worker->usual_held += held_more / 256;
    }
    if (tt_bound_probed == BOUND_UPPER && tt_value < beta && own_side(SPSAParams::get().held_low)) {
        low_more = tt_entry.held() * 65536 - worker->usual_low;
        worker->usual_low += low_more / 256;
    }

    // ttPv: this position was a PV node when stored in TT
    bool ttPv = found && tt_entry.is_pv();

    // No hash cutoff near the 50-move draw: a bound proven with more clock left
    // does not transfer
    const bool bounds_hold = pos.halfmove_clock() < 88;
    // Whether the bound would end this node if the entry is deep enough
    const bool bound_cuts = !pv_node && bounds_hold
                         && (tt_bound_probed & (tt_value >= beta ? BOUND_LOWER : BOUND_UPPER));

    // The entry is asked for the depth that the node would really be searched at,
    // after the ply of the hindsight rule and the one that it loses for want of a
    // hash move (both below). Else a node that lost a ply never cut on the entry
    // it had stored itself when it was asked again at the same depth. The two
    // matter to an entry of the node's depth or up to two plies less
    Depth asked = depth;
    if (bound_cuts && !left_out && tt_depth <= depth && tt_depth >= depth - 2) {
        if (ss->ply >= 1 && !pos.is_check() && tt_entry.eval() != VALUE_INFINITE) {
            // The eval as the node will have it, neither corrected nor damped in a known endgame
            Value own_eval;
            if (!known_endgame(pos, own_eval))
                own_eval = Value((tt_entry.eval() + std::clamp(get_total_correction(pos), -200, 200))
                                 * (200 - pos.halfmove_clock()) / 200);
            asked += hindsight(ss - 1, depth, own_eval);
        }
        if (tt_move == MOVE_NONE && asked >= 4 && !ss->re_search) asked--;
    }
    // Who asks decides too, and both parts are ours. From depth 9 on an answer has to be a ply deeper, for a wrong one
    // costs the most there. A singular test, which only asks whether the node has another move, takes one a ply short
    asked += int(depth >= KEEP_DEEP_FROM) + int(depth >= KEEP_DEEP_TWO) - (left_out ? KEEP_SING : 0);

    if (bound_cuts && tt_depth >= asked) {
        // A quiet hash move that cuts here learns as one that cuts in the move loop does, at rates of its own (they
        // are Stockfish's too), the reply tables a seventh as much as the main one. Not in a singular test
        if (tt_value >= beta && tt_move && !tt_move.is_capture() && !tt_move.is_promotion() && !left_out) {
            const int bonus = std::min(HASH_CUT_BONUS * depth, HISTORY_MAX);
            const int reply_bonus = bonus / HASH_CUT_REPLY * REPLY_STEP / 100;
            teach_quiet(worker, ss, pos.is_check(), pos.piece_on(tt_move.from()), tt_move, bonus, reply_bonus,
                        reply_bonus);
        }
        if (tt_value >= beta) ss->refuter = tt_move;
        ss->by_hash = true;
        return tt_value;
    }

    // TwoBounds: the entry's newest bound says nothing on this side of the window, but the one that it replaced may. The
    // window moves with every iteration, so a position is asked from both sides
    const bool two_bounds = own_on(SPSAParams::get().two_bounds) && found && tt_entry.has_other();
    const Value other_value = two_bounds ? tt_entry.other_value() : VALUE_ZERO;
    const Bound other_bound = !two_bounds ? BOUND_NONE : tt_bound_probed == BOUND_LOWER ? BOUND_UPPER : BOUND_LOWER;
    if (two_bounds && !pv_node && bounds_hold && !left_out
        && tt_entry.other_depth() >= depth + int(depth >= KEEP_DEEP_FROM) + int(depth >= KEEP_DEEP_TWO)
        && other_bound == (other_value >= beta ? BOUND_LOWER : BOUND_UPPER)) {
        ss->by_hash = true;
        return other_value;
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
                    tte->save(pos.key(), value_to_tt(value, ss->ply), ttPv, bound,
                              std::min(MAX_PLY - 1, depth + 6), MOVE_NONE, VALUE_INFINITE, TT.generation());
                    return value;
                }
            }
        }
    }

    // Static evaluation. tt_store_eval is the undamped value saved to the TT,
    // while eval is draw-clock damped and drives pruning decisions.
    Value eval = VALUE_ZERO;
    Value tt_store_eval = VALUE_INFINITE;
    // A known endgame (a bare king on one side) is scored as it is: no damping,
    // no correction, and it teaches the correction history nothing
    bool known_eg = false;
    int correction = 0;   // what the correction history adds to the eval (0 in check and in a known endgame)
    if (!pos.is_check()) {
        Value known_value;
        known_eg = known_endgame(pos, known_value);
        // A stored TT eval skips the cache probe and the NNUE call
        // (VALUE_INFINITE: none stored). It is uncorrected, and every read adds
        // the current correction.
        Value base_eval;   // the static eval before damping
        if (known_eg) {
            tt_store_eval = known_value;
            base_eval = known_value;
        } else {
            tt_store_eval = (found && tt_entry.eval() != VALUE_INFINITE) ? tt_entry.eval() : eval_cached_raw(pos);
            correction = std::clamp(get_total_correction(pos), -200, 200);
            base_eval = Value(tt_store_eval + correction);
        }
        // Draw-clock damping: decisive evals count for less as the 50-move
        // draw nears. Caches and the TT keep the undamped value.
        eval = known_eg ? base_eval : Value(base_eval * (200 - pos.halfmove_clock()) / 200);
    }
    // What reverse futility and razoring read: the static eval, or the hash
    // value where its bound says more. So a position that a search found lost is
    // not taken for a good one by its static eval at the next visit. Known from
    // Stockfish (Marco Costalba, 2010)
    Value refined_eval = eval;
    if (!pos.is_check() && (tt_bound_probed & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER))
        && hash_value_stands(pos, tt_entry.value()))
        refined_eval = tt_value;
    // And the other bound where that one says more (TwoBounds)
    if (two_bounds && !pos.is_check() && other_bound == (other_value > refined_eval ? BOUND_LOWER : BOUND_UPPER))
        refined_eval = other_value;
    // A node in check has no static eval: eval stays 0 and nothing here prunes
    // on it. It passes on the one from two plies back, so the tests of the
    // nodes after it compare against an eval, not 0. Stockfish carries the
    // eval through a check the same way. When the root has a static eval (its
    // entry is at ply -1), each test below reaches one ply nearer the root: the
    // root's eval is read from ply 0 (worsening) and 1 (improving, the in-check
    // carry).
    const int root_reach = root_eval_known ? 1 : 0;
    ss->static_eval = pos.is_check() && ss->ply >= 2 - root_reach ? (ss - 2)->static_eval : eval;

    // A node in check is never improving (no eval of its own)
    ss->improving = (ss->ply >= 2 - root_reach && !pos.is_check() && eval > (ss - 2)->static_eval);

    // Opponent worsening: their last move did not help them. A parent in check
    // holds the eval it carried.
    bool opponent_worsening = (ss->ply >= 1 - root_reach && eval > -(ss - 1)->static_eval);

    // The opponent's last move, when it was quiet, learns from the change it made to the static eval, seen from its own
    // side and before any search: every table that spoke for it, and the main history. Neither side in check, and once
    // a visit. The rule is Stockfish's (Guenther Demetz, 2020)
    if (!pos.is_check() && ss->ply >= 1 - root_reach && !ss->excluded_move && !ss->revisit
        && (ss - 1)->forced_ply_count == 0) {
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        const int change = -(int(eval) + int((ss - 1)->static_eval));
        if ((ss - 1)->voices.speaks) teach_by_eval((ss - 1)->voices, change);
        if (own_on(SPSAParams::get().take_eval) && prev_move.is_capture() && !prev_move.is_promotion() && prev_pc != NO_PIECE)
            teach_take_by_eval(pos, prev_pc, prev_move, change);
        if (prev_move != MOVE_NONE && prev_pc != NO_PIECE && !prev_move.is_capture() && !prev_move.is_promotion()) {
            history_step(main_history(worker, prev_pc, prev_move),
                         (EVAL_CHANGE_CP * std::clamp(change, EVAL_CHANGE_MIN, EVAL_CHANGE_MAX) + EVAL_CHANGE_OFFSET)
                         * EVAL_CHANGE_WEIGHT / 1024);
            if (own_on(SPSAParams::get().reach_for))
                worker->last_change[int(piece_color(prev_pc))][prev_move.raw() & 0xFFF] =
                    int16_t(change == 0 ? 1 : std::clamp(change, -2000, 2000));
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

    // Hindsight depth, from ply 1: the rule reads only the parent
    if (!pv_node && ss->ply >= 1 && !pos.is_check()) {
        depth += hindsight(ss - 1, depth, eval);
        // Read once: the null-move and singular verification searches run at
        // this same stack entry and would apply the parent's reduction again
        (ss - 1)->reduction = 0;
    }

    // Internal iterative reduction without a TT move, from depth 4. Not in the
    // zero-window re-search after a reduced fail-high: that child lacks a hash
    // move only because its reduced search failed low and stored none. Nor in a
    // singular test: the node has a hash move, the one left out
    if (!pv_node && tt_move == MOVE_NONE && !left_out && depth >= 4 && !ss->re_search) {
        depth--;
    }

    // Tunable search constants (SPSAParams, params.h). The move lambdas below use them too
    const SPSAParams& sp = SPSAParams::get();
    const bool queens_on = pos.pieces(WHITE, QUEEN) && pos.pieces(BLACK, QUEEN);
    // An ending: 12 men or fewer, kings and pawns counted
    const bool ending = popcount(pos.pieces()) <= 12;

    // Reverse futility pruning. With both queens on the margin is queens_rfp
    // tighter, and in an ending 30 tighter. It never falls below 0, where the
    // options could take it, so a node cuts only with its eval at beta or above.
    {
        const int rev_margin = std::max(0, sp.rev_fut_coeff * depth
                                           + ((ss->improving | opponent_worsening) ? 0 : sp.rfp_not_improving)
                                           + (queens_on ? sp.queens_rfp : 0) + (ending && KO_ENDING < 50 ? -30 : 0));
        // Not in a singular verification: ProbCut and the null move skip it too,
        // since pruning there shortcuts the measurement it exists to make
        if (!pv_node && !pos.is_check() && depth <= 11 && refined_eval - rev_margin >= beta && !ss->excluded_move) {
            // The static eval stays in the hash table where the node had no entry,
            // for its next visit and for the order of the quiet moves above it.
            // Stockfish keeps the eval of every such node (Marco Costalba, 2010)
            if (!found)
                tte->save(pos.key(), tt_store_eval, false, BOUND_NONE, 0, MOVE_NONE, tt_store_eval, TT.generation());
            return refined_eval;
        }
    }

    // Razoring: at low depths, if eval is far below alpha, try qsearch to confirm
    if (!pv_node && !pos.is_check() && depth <= 4) {
        Value razor_margin = sp.razor_base + depth * depth * sp.razor_coeff;
        if (refined_eval + razor_margin < alpha) {
            // qsearch fail-high against the (alpha-1, alpha) window returns
            // exactly alpha, which is an upper bound, not a confirmed fail-low
            Value qsearch_value = qsearch(pos, ss, alpha - 1, alpha, 0);
            if (qsearch_value < alpha) {
                return qsearch_value;  // Confirmed losing, prune
            }
        }
    }

    // Null move pruning, at expected cut nodes alone, as in Stockfish (Shahin M.
    // Shahin, 2024). No second null in a row, and none inside a verification
    // search's ply window. The side to move needs a piece of its own: with only
    // king and pawns, passing is the move zugzwang forbids. piece_count (both
    // sides' pieces) still sizes R and the verification.
    int piece_count = popcount(pos.pieces()) - popcount(pos.pieces(PAWN)) - 2;
    const Color stm = pos.side_to_move();
    int own_pieces = popcount(pos.pieces(stm)) - popcount(pos.pieces(stm, PAWN)) - 1;
    bool null_move_ok = cut_node && !pos.is_check() && depth >= 2 && own_pieces >= 1 &&
                          eval >= beta + (depth <= sp.nmp_shallow_depth ? sp.nmp_shallow_margin : 0) &&
                          !ss->excluded_move &&
                          (ss - 1)->current_move != MOVE_NULL &&
                          ss->ply >= worker->nmp_disabled_ply;

    if (null_move_ok) {
        // The child reads this ply as its (ss-1): MOVE_NULL bans a second null,
        // a pass has no replies to learn or to read and no place among the moves,
        // and no LMR reduction was applied to reach it.
        ss->current_move = MOVE_NULL;
        ss->moved_piece = NO_PIECE;
        ss->replies = &no_replies;
        ss->voices.speaks = false;
        ss->move_count = 0;
        ss->reduction = 0;
        pos.do_null_move();

        int margin = std::max(int(eval) - int(beta), 0);
        int R = sp.nmp_base + depth * 100 / sp.nmp_depth_div + std::min(margin / sp.nmp_eval_div, 3);

        if (piece_count < 4) R -= 1;

        // The child may have no depth left. Then it is a quiescence search, as in
        // Stockfish
        R = std::max(2, std::min(R, int(depth)));
        Value null_value = -search_worker(pos, ss + 1, -beta, -beta + 1, depth - R, false);
        pos.undo_null_move();

        if (null_value >= beta) {
            // Distrust mate and table-win scores from null move
            if (null_value >= VALUE_TB_WIN_IN_MAX_PLY) null_value = beta;

            // Verification: same position, nulls banned for the first
            // 3/4 of the remaining depth. High depth always verifies, and low
            // piece counts verify early (zugzwang-prone endgames).
            if (depth >= 14 || (piece_count < 4 && depth >= 6)) {
                int saved_disable_ply = worker->nmp_disabled_ply;
                worker->nmp_disabled_ply = ss->ply + 3 * (depth - R) / 4;
                ss->revisit = true;
                Value verify = search_worker(pos, ss, beta - 1, beta, depth - R, false);
                ss->revisit = false;
                worker->nmp_disabled_ply = saved_disable_ply;
                if (verify >= beta) {
                    return null_value;
                }
            } else {
                return null_value;
            }
        }
    }

    // ProbCut. Not in excluded nodes: pruning would shortcut the singular
    // verification's measurement. With both queens on the bar is queens_pc
    // higher.
    if (!pv_node && depth >= 4 && !pos.is_check() && ss->ply >= 1 && !ss->excluded_move) {
        Value rbeta = std::min(beta + sp.probcut_margin + (queens_on ? sp.queens_pc : 0), VALUE_INFINITE - 200);
        int rdepth = depth - 5;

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

            if (!pos.legal(m)) continue;

            // The child's (ss-1) must describe this capture, not a stale move. It
            // counts as a first move
            note_move(worker, ss, false, m, pos.piece_on(m.from()));
            ss->move_count = 1;
            ss->reduction = 0;
            if (!pos.do_move(m)) continue;

            // The capture must hold in qsearch first: one whose exchange does not
            // reach ProbCut's beta there is not worth the reduced search
            Value value = -qsearch(pos, ss + 1, -rbeta, -rbeta + 1, 0);
            if (value >= rbeta)
                value = -search_worker(pos, ss + 1, -rbeta, -rbeta + 1, rdepth, !cut_node);

            pos.undo_move(m);

            if (value >= rbeta) {
                ss->refuter = m;
                if (own_on(sp.sister_take)) ss->last_take = m;
                // The bound and the capture stay in the hash table, a ply deeper than
                // the search below the capture. Known from Stockfish (Michael Chaly, 2020)
                if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, found, rdepth + 1))
                    tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, rdepth + 1, m, tt_store_eval,
                              TT.generation(), note_effort(nodes_before, rdepth + 1, BOUND_LOWER));
                return value;
            }
        }
    }

    // A small ProbCut from the hash entry alone: a lower bound far above beta ends the
    // node though the entry is up to four plies short. In check too, where Stockfish
    // had it first (Michael Chaly, 2021, and at every node Shawn Xu, 2024). SmallPcOut takes it out
    const Value far_above = Value(beta + 337);
    if (!pv_node && bounds_hold && !left_out && (tt_bound_probed & BOUND_LOWER) && tt_depth >= depth - 4
        && !own_on(sp.small_pc_out)
        && tt_value >= far_above && std::abs(int(beta)) < VALUE_KNOWN_WIN && std::abs(int(tt_value)) < VALUE_KNOWN_WIN) {
        ss->refuter = tt_move;
        return far_above;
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
    Piece capturesSearched_piece[64];
    PieceType capturesSearched_cap[64];
    int capturesSearched_count = 0;

    // Singular extension: check if TT move is significantly better than alternatives
    int singular_extension = 0;
    if (tt_move != MOVE_NONE && !pv_node && found && tt_depth >= depth - 4 && depth >= 7 &&
        (tt_bound_probed & BOUND_LOWER) && abs(tt_value) < VALUE_KNOWN_WIN
        // No singular test inside a verification search: the inner test's
        // reset of excluded_move would wipe the outer exclusion
        && !ss->excluded_move) {
        // Where the hash value is above beta the bound comes from beta, so the
        // test asks whether another move nearly reaches what the node needs (the
        // fail-high singular moves of Anantharaman, Campbell and Hsu, 1988)
        Value sBeta = Value(std::min(tt_value, beta) - depth * sp._singular_margin / 320);
        ss->excluded_move = tt_move;
        // The verification searches this same node without its hash move, so it keeps the node's own label. It goes a ply
        // less deep than half the depth would ask
        Value singular_value = search_worker(pos, ss, sBeta - 1, sBeta, (depth - SINGULAR_LESS) / 2, cut_node);
        ss->excluded_move = MOVE_NONE;
        if (singular_value < sBeta) {
            singular_extension = 1;
            if (own_part(&SPSAParams::sing_law)) {
                // SingLaw, ours: one law in place of the two margins below. A ply, one more for each doubling of the depth
                // and the rivals' miss together over the depth, and a quarter less for each ply that the hash entry is
                // deeper than seven. A shallow entry says that the position is searched much deeper than ever before, so
                // the line is new, and a deep one was extended the same way an iteration ago
                const int miss = int(sBeta) - int(singular_value), entry = std::min(int(tt_depth), int(depth));
                singular_extension = std::clamp((64 + log2_64(uint32_t(depth + miss - 1)) - log2_64(uint32_t(depth))
                                                 - 16 * (entry - 7)) >> 6, 0, 4);
            } else if (singular_value < sBeta - depth * sp.dext_margin / 16) {
                // Two plies when the rivals fail well below the singular bound
                singular_extension = 2;
                // Three when they fail by more than three plies' worth (depth * 48 / 16)
                if (singular_value < sBeta - depth * 48 / 16)
                    singular_extension = 3;
            }
            // EffortExt, ours: a ply costs the node's search once more, and its hash entry knows how dear that was for its
            // depth. A dear node's singular move gains a ply less, a cheap one's a ply more, or the other way round
            if (const int side = own_side(sp.effort_ext); side && singular_extension > 0) {
                const int more = worker->costs.more(tt_entry);
                singular_extension = std::clamp(singular_extension - side * (more > 64 ? 1 : more < -64 ? -1 : 0), 0, 3);
            }
            // The node's other moves go a ply deeper too, and the TT move's
            // extension drops by one so its depth stays, unless an extension
            // cap clipped it or the forcing-line extension applies. Stockfish
            // raises the node's depth here too.
            if (singular_extension > 0 && KO_SING_NODE < 50) {
                depth++;
                singular_extension--;
            }
        } else if (singular_value >= beta) {
            // Multi-cut: other moves beat beta too
            return singular_value;
        } else if (tt_value >= beta) {
            // Not singular but expected to beat beta: a negative extension
            singular_extension = -2;
        } else if (cut_node) {
            singular_extension = -3;
        }
    }

    // What the rules of the move loop read of the node, once for all its moves. An eval at beta or above counts as
    // improving too, and a node whose hash entry came from a PV node still counts as on the PV
    const bool improving = ss->improving || (!pos.is_check() && eval >= beta);
    const bool on_pv = pv_node || ttPv;
    const bool all_node = !pv_node && !cut_node;
    const int gap_eval = pos.is_check() ? ss->static_eval : eval;   // in check the one carried from two plies back
    const int rank_node_part = RANK_OFFSET - (pv_node ? RANK_PV_NODE : 0) + (on_pv ? RANK_ON_PV : 0);
    const int rank_slope = improving ? 512 : 512 + RANK_NOT_IMPROVING;   // of the logarithms' product, 512ths
    // By how many nodes at the children's ply have cut, three and more alike
    const int cutoffs_part[4] = {0, 0, LMR_CUTOFFS_2 + (all_node ? LMR_CUTOFFS_ALL : 0),
                                 LMR_CUTOFFS_2 + LMR_CUTOFFS_3 + (all_node ? LMR_CUTOFFS_ALL : 0)};
    const int lmr_node_part = LMR_OFFSET - LMR_CORRECTION * std::abs(correction) / 100
                            - (on_pv ? LMR_ON_PV + (pv_node ? LMR_PV_NODE : 0) : 0)
                            + (cut_node ? LMR_CUT + (tt_move == MOVE_NONE && !left_out ? LMR_CUT_NO_HASH : 0) : 0)
                            + (tt_move.is_capture() ? LMR_HASH_CAPTURE : 0);
    const QuietRows rows(worker, ss, stm);
    PieceToHistory& pawn_row = worker->pawn_odds[uint32_t(pos.pawn_key()) & (PAWN_ROWS - 1)];
    PieceToHistory& own_row = worker->own_odds[uint32_t(pos.nonpawn_key(stm)) & (OWN_ROWS - 1)];
    ss->voices.apart = rows_apart(ss);

    // What the node says of the chance of its quiet moves, but for the parts that the move decides (node_voices). A null
    // move has no place, so its child stands apart
    static constexpr uint8_t PARENT_RANK[17] = {8, 0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7};
    NodeOdds& node_odds = worker->node_odds;
    const int node_label = (pv_node ? 2 : cut_node ? 1 : 0) + (pos.is_check() ? 3 : 0);
    const int from_beta = pos.is_check() ? 0 : std::clamp(int(eval) - int(beta), -400, 400);
    int32_t& node_gap = node_odds.gap[node_label][(from_beta + 425) / 50];
    int32_t& node_line = node_odds.line[PARENT_RANK[std::min(int((ss - 1)->move_count), 16)]]
                                       [((ss - 1)->current_move.is_capture() ? 1 : 0) + (ss->improving ? 2 : 0)
                                        + (on_pv ? 4 : 0)];
    int32_t (&node_hash)[2] = node_odds.hash[(tt_move != MOVE_NONE ? 2 : 0)
                                             + (!found ? 0 : 1 + (tt_bound_probed & BOUND_LOWER ? 4 : 0)
                                                             + (tt_bound_probed & BOUND_UPPER ? 8 : 0)
                                                             + (tt_value >= beta ? 16 : 0)
                                                             + (tt_depth >= depth - 3 ? 32 : 0))];

    // Whether a move gives check, the node's check squares worked out at the first question
    std::optional<CheckSquares> check_squares;
    auto gives_check = [&](Move m) -> bool {
        if (!check_squares) check_squares.emplace(pos);
        return check_squares->gives_check(pos, m);
    };

    // The block of own-tables: which kinds of its switches are on, and what the node knows for the small tables, worked out
    // at the first question. What a kind does stands apart from the way of every move, in calls that are made only then
    const SearchWorker::OwnKinds own = worker->own;
    std::optional<NodeFacts> node_facts;
    const int own_label = pv_node ? 2 : cut_node ? 1 : 0;
    int dear_so_far = 0;         // how dear the moves searched here were together, in 64ths of a doubling (HardNode)
    Value best_of[64];           // the best value of the quiet moves from each square so far (PieceGap)
    if (own_side(sp.piece_gap)) std::fill_n(best_of, 64, Value(-VALUE_INFINITE));
    // The weights of the voices at this node: by its label and its depth, 1, 2, 3 and 4, 5 to 7, more (VoiceWeights)
    int32_t* const weights = !own_on(sp.voice_weights) ? nullptr
                           : worker->voice_weights.of[own_label][depth <= 2 ? depth - 1 : depth <= 4 ? 2 : depth <= 7 ? 3 : 4];

    // A move may be pruned once a searched one is not lost, and while the side to move has a piece. With king and pawns
    // alone every move may matter (zugzwang)
    auto may_prune = [&]() -> bool {
        return moves_played > 0 && best_value > -VALUE_TB_WIN_IN_MAX_PLY && own_pieces >= 1;
    };

    // Late move pruning: no quiet move is searched once the node has met this many legal moves. Not in check. A node
    // that has reached the count stays past it, since the moves met and the best value only grow and a raised alpha
    // only lowers the depth. The rule is Stockfish's (Gary Linscott, 2013, and VoyagerOne, 2017). Two things in it are
    // ours. The count is a quarter longer at depths 1 and 2, where its last moves still bring more than they cost, and
    // a quarter shorter below, where hardly one in a hundred of them beats alpha. And it is longer where a dropped move
    // is missed the soonest: at an expected all node, where nobody looks again, at a position that the hash table does
    // not know, and far from the root
    const int late_share = 100 + (all_node ? LATE_COUNT_ALL : 0) + (!found && !left_out ? LATE_COUNT_UNSEEN : 0)
                         - std::clamp((iter_depth - 2 * ss->ply) * (LATE_COUNT_FAR * 5 / 4) / iter_depth, -LATE_COUNT_FAR,
                                      LATE_COUNT_FAR);
    // BudgetCount, ours: the list ends when its tries have cost so many nodes, not after so many moves. A try takes a place
    // for the usual number of nodes at this depth, half a place at the least and three at the most, and a move that is
    // dropped takes one as before
    const bool by_budget = own_on(sp.budget_count);
    int places_16 = 0;   // the places taken so far, in 16ths
    // TableDoubt and TableCount, ours: a search has found the hash move. So where the tables think little of it they are wrong
    // here, and what they say of the other moves is worth less too. How far their word on it lies below the usual, in points,
    // and how much longer the count is for that, or shorter, up to a quarter, in 128ths
    int tables_off = 0, count_more = 0;
    auto quiet_moves_done = [&]() -> bool {
        const int moves_100 = (LATE_COUNT + depth * depth) * (depth <= 2 ? LATE_COUNT_NEAR : LATE_COUNT_DEEP);
        int count = moves_100 * late_share / (improving ? 10000 : 20000);
        if (count_more) count += count * count_more / 128;
        return !pos.is_check() && may_prune() && (by_budget ? places_16 >= 16 * count : moves_met >= count);
    };

    // Set by the first quiet move that is dropped for its log odds or by futility. The order reads the same log odds, so
    // those after it stand hardly better, and the list ends there. Ethereal ends its quiet moves so (Andrew Grant)
    bool list_ends = false;

    // The squares whose pieces may have a pseudo-legal move that is illegal: the king's and those of the pieces that shield
    // him, in check every one. An en passant capture is looked at in any case
    const Bitboard may_be_illegal = pos.is_check() ? BB_ALL : pos.king_blockers() | square_bb(pos.king_sq(stm));

    // The squares that the other side attacks, and those that its sliders do. Every square until the quiet moves' order
    // works them out
    Bitboard attacked = BB_ALL, on_open_lines = BB_ALL;

    // What a quiet move may lose by exchange before it is pruned, by what the node is expected to do. This is ours: at an
    // all node the dropped move may have been the one that beats alpha, and nobody looks again. At a cut node the first
    // moves decide, and the parent checks an answer that fails low
    const int quiet_exchange = all_node ? QUIET_EXCHANGE_ALL : cut_node ? QUIET_EXCHANGE_CUT : QUIET_EXCHANGE_PV;
    // GiftKing, ours: a piece is given up for an attack more often than for anything else, so a move within two squares of
    // the enemy king may lose twice as much, a capture too
    const Bitboard by_king = own_on(sp.gift_king) ? near_king(pos.king_sq(Color(stm ^ 1))) : 0;

    // EffortStore, ours: today a result takes the place of the same position's old one up to seven plies deeper. By what they
    // cost, one that took less than an eighth of the old one's nodes at less depth does not
    const auto old_one_stays = [&](int effort) -> bool {
        return own_on(sp.effort_store) && found && tte->key32 == uint32_t(node_key >> 32) && depth < tte->depth()
            && effort + 6 < tte->effort();
    };

    // The square that the last move entered, for the chances of the captures
    const Square last_to = (ss - 1)->moved_piece != NO_PIECE ? (ss - 1)->current_move.to() : SQUARE_NONE;
    // The places of the quiet moves told apart by how many moves were searched before: the first four apart, then to the
    // 6th, the 9th, the 15th, and all later ones together
    static constexpr uint8_t BAND[16] = {0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7};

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

        // Generated moves are pseudo-legal already, and most need no further look
        if (((may_be_illegal & square_bb(m.from())) || m.is_en_passant()) && !pos.legal(m, true)) return false;
        ++moves_met;
        places_16 += 16;
        TT.prefetch(pos.key_after(m));   // the child's hash entry loads during the pruning tests below

        // What the pruning rules and the reduction read of the move, once for all of them: whether it gives check, its
        // log odds or its history, and in 1024ths of a ply what its rank and the node alone take off its depth
        const Piece mover = pos.piece_on(m.from());
        const bool gives_chk = gives_check(m);
        // Of a quiet move, in points of the tables. Its history is for the reduction alone, but it loads during the tests
        int odds = is_quiet ? find_voices(worker, ss, pawn_row, own_row, mover, m, ss->voices) : 0;
        Facts facts;
        if (own.speaks && is_quiet) odds += [&] [[gnu::noinline]] () -> int {
            if (own.tables) facts = facts_here(node_facts, pos, ss, tt_move, former, own_label, m, int(eval) - int(alpha));
            return facts.points() + (weights ? weighed_part(ss->voices, weights) : 0) + (own.sure ? sure_part(ss->voices) : 0);
        }();
        if (own.doubts && is_quiet && m == tt_move) [&] [[gnu::noinline]] () -> void {
            tables_off = -worker->usual_hash_odds.hear(int64_t(odds) << 8, 1024) / 256;
            // The count grows by a quarter for a unit of the log odds
            count_more = own_side(sp.table_count) * std::clamp(tables_off / 220, -32, 32);
        }();
        const bool loses = own.take_odds && !is_quiet && !pos.see_ge(m, Value(-70));
        if (own.take_odds && !is_quiet)
            facts = find_take(pos, m, loses, gives_chk, node_label, depth, moves_played, int(eval) - int(alpha), last_to);
        const QuietHistory history = is_quiet ? quiet_history(rows, piece_kind(mover), m) : QuietHistory{};
        const int cap_hist = m.is_capture()
                           ? worker->capture_history[int(mover)][int(m.to())][int(captured_pt)] : 0;
        const int log_product = log_table[std::min(depth, 255)] * log_table[std::min(moves_met, 255)];
        const int rank_reduction = log_product * rank_slope / 512 + rank_node_part;

        // Pruning. A move is judged at the depth its rank leaves it, never a promotion. The shape of these rules is
        // Stockfish's, the units are ours: pruning on the reduced depth by VoyagerOne (2016), futility there with the
        // history in it and for captures by Michael Chaly (2020 and 2021), pruning by exchange at every depth after
        // Joona Kiiski (2010) and Stefano80 (2016)
        if (may_prune() && !m.is_promotion()) {
            int left = depth - 1 - rank_reduction / LMR_PLY;
            // A node in check has no eval, and a known win's is no scale for a margin
            const bool eval_tells = !pos.is_check() && std::abs(int(eval)) < VALUE_KNOWN_WIN;
            if (m.is_capture() || gives_chk) {
                // A capture without check goes when the eval, a margin, the piece it takes and its history do not beat
                // alpha together
                if (!gives_chk && left < CAPTURE_FUT_DEPTH && eval_tells
                    && eval + CAPTURE_FUT_BASE + CAPTURE_FUT_PLY * left + CAPTURE_FUT_VICTIM[captured_pt]
                       + CAPTURE_FUT_HIST * cap_hist / 1024 <= alpha)
                    return false;
                // A capture or a quiet check goes when it loses more by exchange than its depth and history allow. Not
                // where it gives up our last piece while we stand worse than a draw, which may lead to stalemate
                const PieceType pt = piece_type_of(mover);
                const bool may_stalemate = alpha < VALUE_DRAW && own_pieces == 1 && pt != PAWN && pt != KING;
                int a_ply = is_quiet ? CHECK_EXCHANGE : all_node ? CAPTURE_EXCHANGE_ALL
                          : cut_node ? CAPTURE_EXCHANGE_CUT : CAPTURE_EXCHANGE;
                if (own.gifts && (by_king & square_bb(m.to()))) a_ply *= 2;   // GiftKing
                if (!may_stalemate && !pos.see_ge(m, Value(-(a_ply * depth + CAPTURE_EXCHANGE_HIST * cap_hist / 1024))))
                    return false;
                // TakeDrop, ours: a capture without check goes when its learned chance is too small for the depth, 1.8 units of
                // the log odds and one more for each ply, the floor that our lab solved for captures
                if (own.take_odds && own_on(sp.take_drop) && !is_quiet && !gives_chk
                    && facts.sum() < -(1800 + 1000 * std::min(depth, 30)) * 65)
                    return false;
            } else {
                // Any other quiet move goes when its log odds are too bad for the depth
                if (odds * 1000 < -(QUIET_ODDS_FLOOR + QUIET_ODDS_FLOOR_PLY * depth) * ODDS) {
                    list_ends = true;
                    return false;
                }
                // They then move the depth it is judged at, most at depths 8 and 9
                left += plies_of_odds(odds * QUIET_ODDS / 100 + QUIET_ODDS_OFFSET, depth);
                // It goes when the eval and a margin stay well below alpha. That sum is the most the move is worth, so the
                // node still claims an upper bound
                if (left < QUIET_FUT_DEPTH && eval_tells) {
                    const int sum = eval + QUIET_FUT_BASE + QUIET_FUT_PLY * left + (eval > alpha ? QUIET_FUT_ABOVE : 0);
                    if (sum + QUIET_FUT_SHORT <= alpha) {
                        best_value = std::max(best_value, Value(sum));
                        list_ends = true;
                        return false;
                    }
                }
                // And when it loses more by exchange than that depth allows. Nothing can take it where the square it enters
                // is not attacked and no slider looks through the one it leaves
                const int plies = std::max(left, 0);
                int gift = quiet_exchange * plies * plies / 10;
                if (own.gifts && (by_king & square_bb(m.to()))) gift *= 2;   // GiftKing
                const bool gives = ((attacked & square_bb(m.to())) | (on_open_lines & square_bb(m.from())))
                                && !pos.see_ge(m, Value(-gift));
                if (own.remembers) worker->gave[int(mover)][int(m.to())] = gives;   // LossMemory
                if (gives) return false;
            }
        }

        // Extensions
        int ext_count = 0;
        if (m == tt_move) {
            ext_count += singular_extension;
        }
        // Only a check whose exchange gains at least 123 is extended: a check
        // whose piece is simply taken, or barely holds, leaves little forcing to
        // look deeper into.
        if (gives_chk && KO_CHECK_EXT < 50 && pos.see_ge(m, Value(123))) {
            ext_count++;
        }
        // At a PV node a recapture on the square the opponent just captured on
        // that loses nothing by exchange is a ply deeper (the chessprogramming
        // wiki's recapture extension)
        if (pv_node && KO_RECAPTURE < 50 && m.is_capture() && (ss - 1)->current_move.is_capture()
            && m.to() == (ss - 1)->current_move.to() && pos.see_ge(m, VALUE_ZERO)) {
            ext_count++;
        }
        // Forcing line extension, when nothing else extends: LMR would reduce a
        // long run of checks as late moves
        if (ss->forced_ply_count >= 3 && KO_FORCING < 50 && ext_count == 0 && depth >= 4) {
            ext_count++;
        }
        // At most three plies a node, so the triple extension survives but a
        // line cannot extend faster than depth shrinks
        if (ext_count > 3) ext_count = 3;
        // No extension once the path is ext_path_cap/4 of the iteration's depth
        const bool past_path_cap = sp.ext_path_cap && 4 * ss->ply >= sp.ext_path_cap * iter_depth;
        if (past_path_cap && ext_count > 0) ext_count = 0;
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
        Depth new_depth = full_depth;
        int r = 0, most = 0;   // the sum, and how many plies past full_depth it may lead (StandFor needs both again)
        if (reduced || (depth >= 2 && !pv_node)) {
            r = rank_reduction + lmr_node_part - LMR_RANK * moves_met;
            // On the PV less again where the hash value beats alpha and where its search was as deep as this one
            if (on_pv)
                r -= (tt_bound_probed != 0 && tt_value > alpha ? LMR_HASH_ABOVE : 0)
                   + (tt_depth >= depth ? LMR_HASH_DEEP + (cut_node ? LMR_HASH_DEEP_CUT : 0) : 0);
            // More where nodes at the child's ply keep cutting, and less for the hash move where they do not
            const int child_cutoffs = (ss + 1)->cutoff_count;
            r += cutoffs_part[std::min(child_cutoffs, 3)];
            if (m == tt_move && child_cutoffs <= 1) r -= LMR_HASH_MOVE;
            if (is_quiet) {
                r -= (LMR_MAIN * history.main + LMR_ONE_PLY * history.one_ply + LMR_TWO_PLY * history.two_ply) / 1024
                   * LMR_HISTORY / 100;
                // How far the eval falls short of alpha
                if (std::abs(int(alpha)) < VALUE_TB_WIN_IN_MAX_PLY)
                    r += LMR_ALPHA_GAP * std::clamp(int(alpha) - gap_eval, LMR_GAP_MIN, LMR_GAP_MAX) / 100;
            } else if (m.is_capture()) {
                r -= LMR_VICTIM[captured_pt] * LMR_VICTIM_WEIGHT / 100
                   + LMR_CAPTURE_HIST * cap_hist / 1024 * LMR_HISTORY / 100;
            }
            if (own.reduces) r += [&] [[gnu::noinline]] () -> int {
                int more = 0;
                // CostLmr, ours: a ply off a dear move saves more nodes for the same risk, so it loses more, a quarter ply
                // where such moves cost twice the usual, or less
                if (const int side = own_side(sp.cost_lmr))
                    more += side * std::clamp(4 * worker->costs.more(is_quiet, mover, m), -512, 512);
                // EffortLmr, ours: a move whose last search took more nodes than its depth usually does was hard to refute
                // and so nearly good enough. It loses a quarter ply less for each doubling, or more
                if (const int side = own_side(sp.effort_lmr))
                    if (const TTEntry* last = TT.peek(pos.key_after(m)); last && last->bound() != BOUND_NONE)
                        more -= side * std::clamp(4 * worker->costs.more(*last), -512, 512);
                // HeldMove, ours: a hash move that several searches of this position have found again has beaten the others
                // as often, so they are reduced more beside it, by 0.16 plies each time, and less beside a new one, or the
                // other way round. The usual number is taken off, so the reductions stay the same in the mean
                if (const int side = own_side(sp.held_move); side && tt_move != MOVE_NONE && m != tt_move)
                    more += side * 160 * held_more / 65536;
                // HardNode, ours: where the moves so far took more nodes to refute than usual the node is on the edge, so
                // the next ones lose a quarter ply less for each doubling, or more. As EffortCut it read +2.3 +- 2.1 in
                // TEST 715
                if (const int side = own_side(sp.hard_node))
                    more -= side * std::clamp(4 * dear_so_far / (moves_played + 1), -384, 384);
                // CutoffsFor, ours: the count of cuts above says how easily the moves so far were refuted, and their nodes
                // say it finer. So its usual word at this depth stands in for it, and three eighths of a ply join it for
                // moves that took half of the usual nodes, or come off it for twice as many
                if (own_on(sp.cutoffs_for)) {
                    const int cuts = cutoffs_part[std::min(child_cutoffs, 3)];
                    RunningMean& usual = worker->usual_cuts[std::min(depth, 15)];
                    usual.hear(int64_t(cuts) << 16, 4096);
                    more += int(usual.mean >> 16) - cuts - std::clamp(6 * dear_so_far / (moves_played + 1), -640, 640);
                }
                // HeldLow, ours: a position that has failed low at several depths in a row will do so once more, so its moves
                // are reduced more by 0.16 plies each time, and less where it did so for the first time, or the other way
                // round. The usual number is taken off
                if (const int side = own_side(sp.held_low)) more += side * 160 * low_more / 65536;
                if (!is_quiet) return more;
                // TableDoubt: half a ply less for each unit of the log odds that the tables were wrong by, or more
                if (const int side = own_side(sp.table_doubt); side && m != tt_move)
                    more -= side * std::clamp(tables_off / 14, -512, 512);
                // PieceGap, ours: the moves of one piece share what leaving its square gives up. So how far the best of them
                // so far fell short of alpha tells of the next one, against the usual gap, half a ply for 250 centipawns
                if (const int side = own_side(sp.piece_gap); side && best_of[int(m.from())] > -VALUE_INFINITE
                    && std::abs(int(alpha)) < VALUE_KNOWN_WIN) {
                    const int gap = std::clamp(int(alpha) - int(best_of[int(m.from())]), 0, 500);
                    worker->usual_gap.hear(gap << 16, 4096);
                    more += side * std::clamp(2 * (gap - int(worker->usual_gap.mean >> 16)), -384, 512);
                }
                // HistOut: the three older histories, which only the reductions still read beside the order of evasions,
                // say nothing more. Their usual word at this depth stands in, so the reductions stay the same in the mean
                if (own_on(sp.hist_out)) {
                    const int told = (LMR_MAIN * history.main + LMR_ONE_PLY * history.one_ply + LMR_TWO_PLY * history.two_ply)
                                   / 1024 * LMR_HISTORY / 100;
                    RunningMean& usual = worker->usual_told[std::min(depth, 15)];
                    usual.hear(int64_t(told) << 16, 4096);
                    more += told - int(usual.mean >> 16);
                }
                // GiftLmr, ours: of the moves whose eval looks good but that lose something by exchange one in twenty beats
                // alpha, of the others every second one. So such a quiet move loses three quarters of a ply more, or less,
                // and the usual sum of it comes off all quiet moves. GiftLabel, ours: more at an expected cut node, which its
                // parent checks, and less at an expected all node, which is believed, or the other way round. The exchange
                // test by that label won 13 between its two ends (SeeLabel, TEST 1055)
                if (sp.gift_lmr | sp.gift_label) {
                    const bool gives = ((attacked & square_bb(m.to())) | (on_open_lines & square_bb(m.from())))
                                    && !pos.see_ge(m, VALUE_ZERO);
                    RunningMean& usual = worker->usual_gift[own_label];
                    usual.hear(gives ? 768 << 16 : 0, 4096);
                    more += (own_side(sp.gift_lmr) + own_side(sp.gift_label) * (cut_node ? 1 : all_node ? -1 : 0))
                          * ((gives ? 768 : 0) - int(usual.mean >> 16));
                }
                return more;
            }();
            if (all_node) r += r * LMR_ALL_NODE / (LMR_ALL_PLY * depth + LMR_ALL_OFFSET);

            if (reduced) {
                // The sum's whole plies shallower, or up to LMR_DEEPER deeper, and a ply deeper again at a PV node.
                // The plies added share the three of the extensions and end at twice the iteration's depth and at the
                // path cap, so no line grows without end
                const bool may_deepen = ss->ply < 2 * iter_depth && !past_path_cap;
                most = may_deepen ? std::clamp(3 - ext_count, 0, LMR_DEEPER) : 0;
                new_depth = std::max(1, full_depth + std::min(-r / LMR_PLY, most)) + (pv_node ? 1 : 0);
            } else {
                // The first move loses up to two plies. In practice a guess at a cut node does and a hash move does not
                if (tt_move == MOVE_NONE && !left_out) r += LMR_FIRST_NO_HASH;
                new_depth -= (r > LMR_FIRST ? 1 : 0) + (r > LMR_FIRST + LMR_FIRST_SECOND && full_depth > 2 ? 1 : 0);
            }
        }

        // The child reads the move, its piece, its place among the moves searched and its reduction (the hindsight
        // rule), which leaves the extensions out and is below 0 for a move searched deeper
        note_move(worker, ss, pos.is_check(), m, mover);
        ss->voices.speaks = is_quiet && !m.is_promotion();
        ss->move_count = moves_played + 1;
        ss->reduction = reduced ? full_depth - new_depth : 0;

        // What the node says of a quiet move, found before the search counts the move
        NodeVoices node_voices{};
        if (is_quiet) {
            const int band = BAND[std::min(moves_played, 15)];
            node_voices = {{&node_odds.place[node_label][std::min(depth, 16) - 1][band], &node_gap, &node_line,
                            &node_hash[m == tt_move ? 1 : 0],
                            &node_odds.mover[piece_type_of(mover)][gives_chk ? 1 : 0]}};
        }

        const uint64_t nodes_until = local_nodes;
        if (!pos.do_move(m)) {
            return false;
        }
        prefetch_eval_cache(pos.key());

        // StandFor, ours, in place of the hindsight rule: where a quiet move leaves us by the static eval of the position it
        // makes, against alpha, half a ply for 100 centipawns and a ply at the most. Above alpha it loses less, below it
        // more, but not at an expected cut node. The search of the move asks for that eval anyway
        if (own.stand_for && reduced && is_quiet && depth >= 4 && !pos.is_check()
            && std::abs(int(alpha)) < VALUE_KNOWN_WIN) {
            const int above = -int(eval_ahead(pos)) - int(alpha) + 20;
            if (above > 0 || !cut_node) {
                r -= 512 * std::clamp(above, -200, 200) / 100;
                new_depth = std::max(1, full_depth + std::min(-r / LMR_PLY, most)) + (pv_node ? 1 : 0);
                ss->reduction = full_depth - new_depth;
            }
        }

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
            // SecondOut: always at the full depth, since no other depth has won anything here (TEST 715)
            if (value > alpha) {
                const int r_depth = own_on(sp.second_out) ? full_depth
                                  : full_depth
                                  + (new_depth < full_depth && value > best_value + RESEARCH_DEEPER ? 1 : 0)
                                  - (value < best_value + RESEARCH_SHALLOWER ? 1 : 0);
                // Not at a depth the reduced search already ran, and not after one
                // that was not shallower than the full depth. The flag keeps the
                // child from its internal iterative reduction
                if (r_depth > new_depth && new_depth < full_depth) {
                    (ss + 1)->re_search = true;
                    value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, r_depth, !cut_node);
                    (ss + 1)->re_search = false;
                }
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
            // PVS: at depth 1, where no move is reduced, the moves after the first get a zero-window scout search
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

        int percent = 100;   // what the lesson weighs for the moves' tables
        int outcome = value > alpha ? 4096 : 0;   // and what it says of the move's chance
        if (own.teaches) [&] [[gnu::noinline]] () -> void {
            const bool beat = value > alpha;
            const uint64_t spent = local_nodes - nodes_until;
            // How dear the move was to refute, in 64ths of a doubling above the usual nodes at its depth. A move that beats
            // alpha is searched again and says nothing of that
            const int dear = !own.costs || pv_node || beat ? 0
                           : learn_cost(worker->costs.of_depth[std::clamp(new_depth, 0, 63)],
                                        worker->costs.of_move[is_quiet][int(mover)][int(m.to())], spent);
            dear_so_far += std::clamp(dear, -192, 192);
            if (by_budget)
                places_16 += places_taken(worker->costs.of_place[std::min(depth, 15)][moves_played == 0 ? 0 : 1], spent) - 16;
            // FocusTake: whether this capture worked, for the square it went to
            if (own_on(sp.focus_take) && m.is_capture()) {
                int& works = worker->take_works[int(stm)][int(m.to())];
                const int more = (beat ? 4096 : 0) - worker->takes_work / 256;
                works += (more - works) / 16;
                worker->takes_work += more;
            }
            // ReasonGone and LastReply: what refuted the move, and which pieces that takes
            if (own_on(sp.reason_gone) || own_on(sp.last_reply)) {
                SearchWorker::Reason& why = worker->reasons[int(mover)][int(m.to())];
                const Move by = (ss + 1)->refuter;
                if (!beat) why = {by, pos.piece_on(by.from()), pos.piece_on(by.to()), true};
                else why.stands = false;
            }
            // The chance of a capture learns from its own error, and so does the one of all that lose by exchange
            if (own.take_odds && !is_quiet) {
                facts.learn((beat ? 4096 : 0) - chance(facts.sum()));
                int32_t& all = worker->take_odds.losers[node_label][std::min(depth, 16) - 1];
                if (loses) all += ((beat ? 4096 : 0) - chance(all)) * 16 * LESSON_NODE / 1000;
            }
            if (!is_quiet) return;
            if (own_side(sp.piece_gap)) best_of[int(m.from())] = std::max(best_of[int(m.from())], value);   // PieceGap
            // TheirBest: the same for the quiet moves
            if (own_on(sp.their_best)) {
                FactOdds& known = worker->fact_odds;
                int& works = known.works[int(stm)][int(m.to())];
                const int more = (beat ? 4096 : 0) - known.usual / 256;
                works += (more - works) / 32;
                known.usual += more;
            }
            // MindChange, ours: where the hash entry said that no move beats alpha, this very position has taught the tables
            // that the move is bad. So a find there teaches double, or half
            if (const int side = own_side(sp.mind_change); side && beat && (tt_bound_probed & BOUND_UPPER) && tt_value <= alpha)
                percent = side > 0 ? 200 : 50;
            // OldNews, ours: where the child's hash entry gave the answer, the tables learned it when that entry was made. So
            // it teaches a quarter now, or double
            if (const int side = own_side(sp.old_news); side && (ss + 1)->by_hash) percent = side > 0 ? percent / 4 : percent * 2;
            // NearMiss, ours: the tables are asked at the next alpha, which is another one, so a value close to this one says
            // little. A move that fell short of it by less than 40 centipawns counts as up to a quarter of a find, and one
            // that beat it by less as that much less than a whole one
            if (own_on(sp.near_miss)) {
                const int soft = std::max(0, 40 - std::abs(int(value) - int(alpha))) * 1024 / 40;
                outcome = beat ? 4096 - soft : soft;
            }
            if (beat) return;
            // BlameLess, ours: a move that the capture of another piece refutes is not to blame, any move that leaves that
            // piece alone had failed. So it learns half, or half as much more
            if (const int side = own_side(sp.blame_less))
                if (const Move by = (ss + 1)->refuter; by.is_capture() && !by.is_en_passant() && by.to() != m.to())
                    percent += side > 0 ? -percent / 2 : percent / 2;
            // HardLesson, ours: a failure that took twice the usual nodes to prove was nearly no failure, so it teaches half,
            // and one that took half of them teaches half as much more, or the other way round
            if (const int side = own_side(sp.hard_lesson))
                percent = percent * (100 - side * std::clamp(dear * 50 / 64, -50, 50)) / 100;
        }();
        if (is_quiet)
            teach_by_search(ss->voices, node_voices,
                            own.speaks ? teach_more(ss->voices, node_voices, facts, weights, outcome) : MoreOdds{},
                            outcome, depth, percent);

        int moves_played_before = moves_played;
        moves_played++;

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
                const int rise = int(value) - int(alpha);
                alpha = value;
                if (!left_out) ss->wanted = m;   // PlanMove
                // Once a move raised alpha without a cutoff, the other moves of a PV node are searched shallower. The
                // rule is Stockfish's (Stephane Nicolet, 2022). RaiseSize, ours: the further alpha rose the less chance is
                // left to them, so they lose a ply for each 40 centipawns of it, three at the most
                if (value < beta && depth >= RAISED_MIN_DEPTH && depth < RAISED_MAX_DEPTH
                    && std::abs(int(value)) < VALUE_TB_WIN_IN_MAX_PLY)
                    depth -= own_on(sp.raise_size) ? std::min((rise + 20) / 40, 3) : RAISED_PLIES;

                if (value >= beta) {
                ss->refuter = m;
                if (own_on(sp.sister_take) && m.is_capture()) ss->last_take = m;
                // One cutoff more at this ply, unless a non-PV node had it from a move extended by two plies or more
                ss->cutoff_count += pv_node || ext_count < 2 ? 1 : 0;

                // The histories learn the move that cut and the moves that failed before it. The bonus rests on a depth
                // one higher where the static eval did not foresee the cutoff, is larger for the hash move and grows
                // with the moves that failed. The penalty is far larger, and falls by a tenth with each failed quiet
                // move. The quiet moves pay only where a quiet move cuts, since a capture that cuts says nothing of
                // which quiet move was right. The reply tables learn about seven times slower than the main one. The
                // shape and the rates are Stockfish's, in these tables' units: the rates apart by Shawn Xu (2024) and
                // KazApps (2025), the falling penalty by Michael Chaly (2025) and the higher depth by Shreeyans Dodda
                // (2026)
                const int learn_depth = depth + (!pos.is_check() && eval <= value ? 1 : 0);
                int bonus = std::clamp(BONUS_PLY * learn_depth - BONUS_OFFSET, 0, BONUS_MAX)
                          + (m == tt_move ? BONUS_HASH_MOVE : 0);
                bonus += bonus * moves_played_before / BONUS_FAILED;
                const int penalty = std::clamp(PENALTY_PLY * learn_depth - PENALTY_OFFSET, 0, PENALTY_MAX);
                if (is_quiet) {
                    const bool in_check = pos.is_check();
                    teach_quiet(worker, ss, in_check, mover, m, bonus * BONUS_MAIN / 100,
                                (bonus * BONUS_ONE_PLY / 100 + BONUS_ONE_PLY_OFFSET) * REPLY_STEP / 100,
                                bonus * BONUS_TWO_PLY / 100 * REPLY_STEP / 100);
                    // The quiet moves before it pay in their order. The last one searched is the cutoff move
                    int malus = -(penalty * PENALTY_MAIN / 100);
                    for (int i = 0; i < quiet_count - 1; ++i) {
                        const Move qm = quiets_searched[i];
                        malus = malus * PENALTY_FADE / 100;
                        teach_quiet(worker, ss, in_check, pos.piece_on(qm.from()), qm, malus,
                                    malus * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100,
                                    malus * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
                    }
                } else if (captured_pt != PT_NONE)
                    history_step(worker->capture_history[int(mover)][int(m.to())][int(captured_pt)],
                                 bonus * BONUS_CAPTURE / 100);

                // Every capture searched is penalized except the cutoff move, when
                // it is the last capture searched (a non-capture promotion is not
                // in the list)
                int cap_malus_end = (!is_quiet && capturesSearched_count > 0 && capturesSearched[capturesSearched_count - 1] == m)
                                  ? capturesSearched_count - 1 : capturesSearched_count;
                const int cap_malus = -(penalty * PENALTY_CAPTURE / 100);
                for (int i = 0; i < cap_malus_end; ++i)
                    history_step(worker->capture_history[int(capturesSearched_piece[i])][int(capturesSearched[i].to())]
                                                        [int(capturesSearched_cap[i])], cap_malus);

                if (!stop.load(std::memory_order_relaxed)
                    && TT.should_store(tte, found, depth + sp.tt_store_slack)) {
                    const int effort = note_effort(nodes_before, depth, BOUND_LOWER);
                    if (!old_one_stays(effort))
                        tte->save(node_key, value_to_tt(value, ss->ply), pv_node, BOUND_LOWER, depth, m, tt_store_eval,
                                  TT.generation(), effort);
                }
                // A cutoff proves the node is worth at least `value`. Above the
                // static eval, that says the eval was too low here, so cut nodes
                // teach the correction history too, not only fail-low ends. What
                // a capture wins says little about the eval, so it teaches little.
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move && !pv_node
                    && !pos.is_check() && value > eval && !known_eg
                    && std::abs(value) < VALUE_KNOWN_WIN && std::abs(eval) < VALUE_KNOWN_WIN
                    && depth >= 2) {
                    teach_correction(pos, value - eval, m.is_capture() ? CORRECTION_NOISE_TAKE : CORRECTION_NOISE_CUT);
                }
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
                return best_value;
            }
        }
    }

    // ========================================
    // PHASE 2: Good captures + promotions (SEE >= -70)
    // Bad captures (SEE < -70) deferred to Phase 4 (after quiets)
    // ========================================
    MoveStorage<64> bad_storage;
    ScoredMove* const bad_captures = bad_storage.data();
    int bad_cap_count = 0;
    int next_loser = 0;        // the first of them that is not searched yet (TakeTurn, QuietTail)
    bool first_pick = true;    // whether no quiet move of the list was picked yet (TakeWorth)
    // The depth that decides how the quiet moves are ordered: a capture that raises alpha does not lower it
    const Depth order_depth = depth;
    {
        MoveStorage<MAX_MOVES> capture_storage;
        ScoredMove* const captures = capture_storage.data();
        ScoredMove* cap_end = generate<MOVES_CAPTURES>(pos, captures);

        // SaveTake, ours: a capture that takes what attacks our most valuable piece in danger wins its victim and saves that
        // piece too, so it comes earlier by half of the piece's worth
        const Square in_danger = own.takes && own_on(sp.save_take) && cap_end != captures && !pos.is_check()
                               ? piece_in_danger(pos) : SQUARE_NONE;
        const Bitboard threats = in_danger == SQUARE_NONE ? 0 : pos.attackers_to(in_danger) & pos.pieces(~stm);

        // Score captures: MVV-LVA + SEE classification
        // Separate good (SEE >= -70) from bad (SEE < -70)
        static constexpr int piece_value[] = {100, 320, 330, 500, 900, 20000, 0};
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched in Phase 1, skip
            } else if (m.is_promotion()) {
                score = 1800000 + m.promotion_type() * 10000;
            } else {
                // EP target square is empty. Treat the victim as a pawn so
                // the 7-entry value/history tables stay in bounds.
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                PieceType attacker = pos.piece_type_on(m.from());
                int mvv_lva = piece_value[captured] * 10 - piece_value[attacker];
                int cap_hist = worker->capture_history[int(pos.piece_on(m.from()))][int(m.to())][int(captured)];
                bool comes_first = pos.see_ge(m, Value(-70));
                int order = mvv_lva + cap_hist, order_last = mvv_lva + cap_hist / 2;
                if (own.take_odds) [&] [[gnu::noinline]] () -> void {
                    const Facts facts = find_take(pos, m, !comes_first, gives_check(m), node_label, depth, moves_played,
                                                  int(eval) - int(alpha), last_to);
                    const int odds = facts.sum();
                    // TakeWorth, ours: a capture comes before the quiet moves where its learned chance reaches the one that
                    // the first quiet move of such a node usually has, whatever it wins or loses by exchange. Turned round
                    // a losing one may gain by that and no other falls back
                    const RunningMean& usual = worker->take_odds.first_quiet[node_label][std::min(depth, 16) - 1];
                    if (const int side = own_side(sp.take_worth); side && usual.seen >= 64)
                        comes_first = odds >= usual.mean || (side < 0 && comes_first);
                    // TakeFor and TakeTurn: the order by the chance, in 4096ths of a unit, without the part that all share
                    const int by_chance = (odds - *facts.entry[0]) / 16;
                    if (own_on(sp.take_for)) order = by_chance;
                    if (own_on(sp.take_for) || own_on(sp.take_turn)) order_last = by_chance;
                }();
                // SisterTake, ours for captures: the one that cut off the last node of this ply comes before all others, lose it
                // or not by exchange, for the two positions share their weak spot. For quiet moves that is the killer (Huberman,
                // 1968)
                if (own_on(sp.sister_take) && m == ss->last_take) {
                    comes_first = true;
                    order += 200000;
                }
                if (comes_first) {
                    score = 1500000 + order;
                } else {
                    // Bad capture: defer to Phase 4 (after quiets)
                    if (bad_cap_count < 64) {
                        bad_captures[bad_cap_count].move = m;
                        bad_captures[bad_cap_count].value = order_last;
                        bad_cap_count++;
                    }
                    score = -2;  // Skip in this phase
                }
                if (own.takes && score != -2) score += [&] [[gnu::noinline]] () -> int {
                    // SaveTake
                    int more = threats & square_bb(m.to()) ? 5 * piece_value[pos.piece_type_on(in_danger)] : 0;
                    // CostTakes, ours: as CostOrder does for the quiet moves, a capture that costs twice the usual comes
                    // later at an expected cut node, by two pawns of its victim's worth, or earlier
                    if (const int side = own_side(sp.cost_takes); side && cut_node)
                        more -= side * 31 * worker->costs.more(false, pos.piece_on(m.from()), m);
                    // FocusTake, ours: where captures work now is learned at once by one entry a square. A square where
                    // one in four more of them works is worth two pawns of the victim
                    if (own_on(sp.focus_take)) more += 2 * worker->take_works[int(stm)][int(m.to())];
                    // TakeMemory, ours: what the last search of this very capture said against today's alpha counts as
                    // so much more or less of its victim, up to three pawns either way
                    if (own_on(sp.take_memory) && order_depth >= 3 && std::abs(int(alpha)) < VALUE_KNOWN_WIN)
                        if (const TTEntry* last = TT.peek(pos.key_after(m)); last && std::abs(last->value()) < VALUE_KNOWN_WIN) {
                            const int above = -int(last->value()) - int(alpha);
                            if (last->bound() & (above > 0 ? BOUND_UPPER : BOUND_LOWER))
                                more += std::clamp(10 * above, -3000, 3000);
                        }
                    return more;
                }();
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
                    return best_value;
                }
            }
        }
    }

    // PHASE 3: Quiet moves (only if no cutoff from good captures, and not once
    // late move pruning's count is reached)
    // ========================================
    if (!quiet_moves_done()) {
        // The rows of the tables that order the quiet moves, beside the one by the move's squares: what is known of the
        // replies one, two, three and four plies back, the side to move's half of the pawn structure's row and of its own
        // pieces', and at plies 1 to 3 the low-ply table's. The first six load while the moves are generated
        const Piece our_pawn = make_piece(stm, PAWN);   // the first of our six pieces
        const bool low_ply = ss->ply >= 1 && ss->ply <= own.low_plies;
        QuietScores scores;
        scores.rows[0] = replies_to(ss, 1).one_ply_odds[0];
        scores.rows[1] = replies_to(ss, 2).two_ply_odds[0];
        scores.rows[2] = replies_to(ss, 3).one_ply_odds[0];
        scores.rows[3] = replies_to(ss, 4).two_ply_odds[0];
        scores.rows[4] = pawn_row[our_pawn];
        scores.rows[5] = own_row[our_pawn];
        scores.rows[6] = low_ply ? worker->low_ply_odds[ss->ply][our_pawn] : nullptr;
        prefetch_rows(pos, stm, scores.rows);

        // Nineteen lists of twenty have at most so many moves. They are looked at in one length, with the lowest score in
        // every entry that holds no move or one already picked, since no processor can guess how long a list is
        constexpr int SHORT_LIST = 48;
        constexpr Value NOTHING_HERE = std::numeric_limits<Value>::min();
        MoveStorage<MAX_MOVES> quiet_storage;
        ScoredMove* const quiets = quiet_storage.data();
        std::fill_n(quiets, SHORT_LIST, ScoredMove{MOVE_NONE, 0, NOTHING_HERE});
        ScoredMove* quiet_end = generate<MOVES_QUIETS>(pos, quiets);

        // A quiet move's score is its log odds, its worth where it leaves a square that a lesser piece attacks, the
        // same taken off where it enters one, and a fixed amount for a direct check that loses little by exchange.
        // Those are known from Stockfish: Michael Chaly (leaving, 2022), rn5f107s2 (entering, 2023) and mstembera
        // (checks, 2022). The squares a lesser piece attacks, by the type of the piece that moves:
        const Color them = Color(stm ^ 1);
        const Bitboard occ = pos.pieces();
        Bitboard knights = 0, bishops = 0, rooks = 0, queens = 0;
        for (Bitboard b = pos.pieces(them, KNIGHT); b;) knights |= knight_attacks_bb(pop_lsb(b));
        for (Bitboard b = pos.pieces(them, BISHOP); b;) bishops |= bishop_attacks_bb(pop_lsb(b), occ);
        for (Bitboard b = pos.pieces(them, ROOK); b;) rooks |= rook_attacks_bb(pop_lsb(b), occ);
        for (Bitboard b = pos.pieces(them, QUEEN); b;) queens |= queen_attacks_bb(pop_lsb(b), occ);
        Bitboard (&lesser)[6] = scores.lesser;
        lesser[PAWN] = lesser[KING] = 0;
        lesser[KNIGHT] = lesser[BISHOP] = pawn_attacks_bb(them, pos.pieces(them, PAWN));
        lesser[ROOK] = lesser[KNIGHT] | knights | bishops;
        lesser[QUEEN] = lesser[ROOK] | rooks;
        attacked = lesser[QUEEN] | queens | king_attacks_bb(pos.king_sq(them));
        on_open_lines = bishops | rooks | queens;
        if (!check_squares) check_squares.emplace(pos);
        scores.by_squares = &worker->move_odds[int(stm)][0][0];
        scores.hash_move = tt_move;
        std::copy_n(check_squares->from, 6, scores.checks);
        ScoredMove* to_check[MAX_MOVES];
        ScoredMove** const to_check_end = low_ply ? score_quiets<7>(scores, quiets, quiet_end, to_check)
                                                  : score_quiets<6>(scores, quiets, quiet_end, to_check);
        const Bitboard leaves = (pos.pieces(stm, KNIGHT, BISHOP) & lesser[KNIGHT]) | (pos.pieces(stm, ROOK) & lesser[ROOK])
                              | (pos.pieces(stm, QUEEN) & lesser[QUEEN]);
        if (leaves)
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if ((leaves & square_bb(it->move.from())) && it->move != tt_move)
                    it->value += LESSER_WORTH[(it->place >> 6) * 2 + 1];
        for (ScoredMove** it = to_check; it != to_check_end; ++it)
            if ((*it)->move != tt_move && pos.see_ge((*it)->move, Value(-ORDER_CHECK_LOSS)))
                (*it)->value += ORDER_CHECK * ODDS / 1000;
        // Whether a move that enters a lesser piece's attack loses nothing for that, with LesserFor and LoserFor
        const bool enters_free = own_on(sp.lesser_for) || own_on(sp.loser_for);
        if (own.orders) [&] [[gnu::noinline]] () -> void {
            // CheckFor, ours: a check comes earlier by what the node's small table has learned of checks by this piece,
            // against its other moves, and not by the fixed amount
            if (own_on(sp.check_for))
                for (ScoredMove** it = to_check; it != to_check_end; ++it)
                    if ((*it)->move != tt_move && pos.see_ge((*it)->move, Value(-ORDER_CHECK_LOSS))) {
                        const int32_t (&learned)[2] = node_odds.mover[(*it)->place >> 6];
                        (*it)->value += int(int64_t(learned[1] - learned[0]) * ODDS / 65536) - ORDER_CHECK * ODDS / 1000;
                    }
            for (ScoredMove* it = quiets; it != quiet_end; ++it) {
                if (it->move == tt_move) continue;
                const int kind = it->place >> 6;
                // LesserFor and LoserFor give back what the move lost by entering a lesser piece's attack, and LesserFor
                // takes back what it won by leaving one
                if (enters_free && (lesser[kind] & square_bb(it->move.to()))) it->value += LESSER_WORTH[kind * 2 + 1];
                if (own_on(sp.lesser_for) && (leaves & square_bb(it->move.from()))) it->value -= LESSER_WORTH[kind * 2 + 1];
                // LossMemory, ours: neighbouring positions share their exchanges. So where the last test of this piece on
                // this square was lost and the square is attacked here too, the move stands as far back as LoserLater would
                // send it, and nothing is asked
                if (own.remembers && (attacked & square_bb(it->move.to()))
                    && worker->gave[int(pos.piece_on(it->move.from()))][int(it->move.to())]) {
                    const int taken = !enters_free && (lesser[kind] & square_bb(it->move.to())) ? ORDER_LESSER[kind] : 0;
                    it->value -= (kind == PAWN ? 1200 : std::max(0, 2500 - taken)) * ODDS / 1000;
                }
                if (own.tables)
                    it->value += facts_here(node_facts, pos, ss, tt_move, former, own_label, it->move, int(eval) - int(alpha)).points();
                // VoiceWeights and VoiceSure: what their weights add to the voices, whose rows stand in the voices' order
                if (!weights && !own.sure) continue;
                int64_t part = 0;
                const auto weigh = [&](int i, int says) {
                    if (weights) part += int64_t(weights[i] - VoiceWeights::ONE) * says;
                    if (own.sure) part += int64_t(worker->voice_weights.by_lessons[i][says & 15] - VoiceWeights::ONE) * says;
                };
                weigh(0, scores.by_squares[it->move.raw() & 0xFFF]);
                for (int i = 0; i < (low_ply ? 7 : 6); ++i) weigh(i + 1, scores.rows[i][it->place]);
                it->value += int(part >> 24);
            }
        }();

        // Eval-change ordering, with the network and from depth 9: a quiet
        // move's change of the raw static eval (the child's, from our side, less
        // the node's) joins its score, clamped to 300 cp, up to 64 moves a node.
        // Only children whose eval stands in their hash entry or in the eval
        // cache take part, since a fresh one costs more than the order gains.
        // key_after misses a new en passant square and lost castling rights, and
        // a child in check keeps no eval, so those children give none.
        const bool asks_children = order_depth >= 9 && KO_HASH_ORDER < 50 && nnue::enabled() && !pos.is_check() && !known_eg
                                && tt_store_eval != VALUE_INFINITE;
        if (asks_children) {
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if (it->move != tt_move && !it->move.is_castling()) {
                    const Key after = pos.key_after(it->move);
                    TT.prefetch(after);
                    prefetch_eval_cache(after);
                }
            int eval_ordered = 0;
            for (ScoredMove* it = quiets; it != quiet_end && eval_ordered < 64; ++it) {
                const Move m = it->move;
                if (m == tt_move || m.is_castling() || !pos.legal(m, true)) continue;
                const Key after = pos.key_after(m);
                const TTEntry* const entry = TT.peek(after);
                Value child = entry ? entry->eval() : Value(VALUE_INFINITE);
                if (child == VALUE_INFINITE) child = peek_eval_cache(after);
                if (child != VALUE_INFINITE) {
                    ++eval_ordered;
                    it->value += ORDER_EVAL_CP * std::clamp(-int(child) - int(tt_store_eval), -300, 300);
                }
            }
        }

        // CostOrder, ours: where one good move is enough, boxes that cost something to open are best opened by their chance
        // over their cost (Weitzman, 1979), which takes the logarithm of the cost off the log odds. The cost is what moves of
        // this piece to this square take, or by half what the very same move took, where its hash entry is known already. Or
        // the other way round, since what is dear to refute is also nearer to a good move
        if (const int side = own_side(sp.cost_order); side && cut_node)
            for (ScoredMove* it = quiets; it != quiet_end; ++it) {
                const Move m = it->move;
                if (m == tt_move) continue;
                const TTEntry* last = asks_children && !m.is_castling() ? TT.peek(pos.key_after(m)) : nullptr;
                const int more = last && last->bound() != BOUND_NONE ? std::clamp(worker->costs.more(*last), -192, 192) / 2
                                                                     : worker->costs.more(true, pos.piece_on(m.from()), m);
                it->value -= side * more * ODDS * 7 / 640;   // a doubling is 0.7 units of the log odds
            }

        // LoserLater, ours: what a move loses by exchange tells much of its fate, but to ask it of every move is dear. So a
        // move is asked when its turn comes, and one that loses something goes back into the list by two and a half units of
        // the log odds in all, a pawn's by 1.2. The mark of an asked move is a bit that no place uses. With LoserFor it does
        // so in place of the fixed amount for entering a lesser piece's attack. Turned round LoserLater acts at expected cut
        // nodes alone, since where every move is expected to fail the losing ones deserve more looks (SeeLabel, TEST 1055)
        constexpr uint16_t ASKED = 1 << 15;
        const bool sends_back = own_on(sp.loser_later) || own_on(sp.loser_for) || (cut_node && own_side(sp.loser_later) < 0);
        const auto goes_back = [&](ScoredMove& sm) -> bool {
            const Bitboard from = square_bb(sm.move.from()), to = square_bb(sm.move.to());
            if ((sm.place & ASKED) || sm.move == tt_move || !((attacked & to) | (on_open_lines & from))) return false;
            const int kind = sm.place >> 6;
            sm.place |= ASKED;
            if (kind == KING || pos.see_ge(sm.move, VALUE_ZERO)) return false;
            const int taken = !enters_free && (lesser[kind] & to) ? ORDER_LESSER[kind] : 0;   // off its score already
            sm.value -= (kind == PAWN ? 1200 : std::max(0, 2500 - taken)) * ODDS / 1000;
            return true;
        };

        // Pick-best through quiets
        const bool is_short = quiet_end - quiets <= SHORT_LIST;
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            if (quiet_moves_done()) break;

            // Pick best remaining
            do std::swap(*it, is_short ? *best_scored<SHORT_LIST>(quiets, quiets + SHORT_LIST) : *best_scored(it, quiet_end));
            while (sends_back && goes_back(*it));
            const Value picked = it->value;
            it->value = NOTHING_HERE;

            // Skip TT move (already searched in Phase 1)
            if (it->move == tt_move) continue;   // not by its -1 mark: a quiet's history can be -1 too

            // TakeTurn, ours: a losing capture is searched when no quiet move left has a better chance than it, and not
            // after all of them. QuietTail, ours: all of them are, by the one chance that losing captures have at such nodes.
            // So the quiet moves with hardly a chance stand behind them
            if (own.by_turns) {
                const bool cut = [&] [[gnu::noinline]] () -> bool {
                    TakeOdds& takes = worker->take_odds;
                    const int kind = it->place >> 6 & 7, near = std::min(depth, 16) - 1;
                    const int quiet_odds = odds_of(picked) + node_odds.place[node_label][near][BAND[std::min(moves_played, 15)]]
                                         + node_gap + node_line + node_hash[0]
                                         + node_odds.mover[kind][scores.checks[kind] >> int(it->move.to()) & 1];
                    if (first_pick) takes.first_quiet[node_label][near].hear(quiet_odds, 1024);
                    first_pick = false;
                    if (!own_on(sp.take_turn) && !own_on(sp.quiet_tail)) return false;
                    for (; next_loser < bad_cap_count; ++next_loser) {
                        std::swap(bad_captures[next_loser], *std::max_element(bad_captures + next_loser, bad_captures + bad_cap_count,
                                  [](const ScoredMove& a, const ScoredMove& b) { return a.value < b.value; }));
                        const int take = own_on(sp.take_turn) ? int(bad_captures[next_loser].value) * 16
                                                              + takes.place[node_label][near][std::min(moves_played, 3)]
                                                              : takes.losers[node_label][near];
                        if (take <= quiet_odds) return false;
                        if (search_move(bad_captures[next_loser].move, false)) return true;
                    }
                    return false;
                }();
                if (cut && !stop.load(std::memory_order_relaxed)) return best_value;
                if (quiet_moves_done()) break;
            }

            if (search_move(it->move, true)) {
                if (!stop.load(std::memory_order_relaxed)) {
                    return best_value;
                }
            }
            if (list_ends) break;
        }
    }

    // ========================================
    // PHASE 4: Bad captures (SEE < -70), deferred from Phase 2
    // Search after quiets: many will be pruned by cutoffs from earlier phases
    // ========================================
    for (int i = next_loser; i < bad_cap_count; ++i) {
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

    // A stopped search's result is incomplete and is not stored. A singular
    // test's result omits the hash move, so it goes into the test's own entry
    // alone and teaches neither the histories nor the correction.
    if (!stop.load(std::memory_order_relaxed)) {
        Bound bound;
        if (best_value >= beta) bound = BOUND_LOWER;
        else if (best_value > original_alpha) bound = BOUND_EXACT;  // PV node improved alpha
        else bound = BOUND_UPPER;
        // Where every move failed low the node says and stores a value drawn toward alpha, the more the shallower it is,
        // since a shallow search knows little of how far its moves fall short. This is ours. Stockfish draws the value of
        // a cutoff toward beta (Michael Chaly, 2024). Not in a singular test, whose extension hangs on that distance
        if (bound == BOUND_UPPER && !left_out && std::abs(int(best_value)) < VALUE_KNOWN_WIN
            && std::abs(int(original_alpha)) < VALUE_KNOWN_WIN)
            best_value = Value((int(best_value) * (depth + LOW_DRAW) + int(original_alpha)) / (depth + LOW_DRAW + 1));
        // A fail-low node has no best move: every move failed, and the one that
        // failed least is noise. It stores none, so the entry keeps the move an
        // earlier search found (TTEntry::save preserves it).
        if (TT.should_store(tte, found, depth + sp.tt_store_slack)) {
            const int effort = note_effort(nodes_before, depth, bound);
            if (!old_one_stays(effort))
                tte->save(node_key, value_to_tt(best_value, ss->ply), pv_node, bound, depth,
                          bound == BOUND_UPPER ? MOVE_NONE : best_move_found, tt_store_eval, TT.generation(), effort);
        }
        if (left_out) return best_value;

        // Where every move failed low, the opponent's move that led here held, and its own side's tables learn it. A
        // capture earns a fixed step. A quiet move earns more with the depth and with how much better it did than
        // expected: it came late among its node's searched moves, or the value here lies well below the static eval of
        // this node or of its own. At shallow depth it takes one of those to earn any. The rule is Stockfish's
        // (VoyagerOne, 2015, Michael Chaly, 2023, and Daniel Monroe, 2025). HeldOut takes it out
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        if (bound == BOUND_UPPER && prev_move != MOVE_NONE && prev_pc != NO_PIECE && !own_on(sp.held_out)) {
            if (prev_move.is_capture()) {
                const PieceType victim = prev_move.is_en_passant() ? PAWN : pos.captured_type();
                if (victim != PT_NONE)
                    history_step(worker->capture_history[int(prev_pc)][int(prev_move.to())][int(victim)], HELD_CAPTURE);
            } else if (!prev_move.is_promotion()) {
                // The parent's own static eval counts unless it was in check, or is a root's that is not known
                const bool parent_eval_known = ss->ply >= 1 - root_reach && (ss - 1)->forced_ply_count == 0;
                int weight = HELD_OFFSET + std::min(HELD_PLY * depth, HELD_PLY_MAX);
                if ((ss - 1)->move_count >= HELD_LATE_RANK) weight += HELD_LATE;
                if (!pos.is_check() && best_value <= eval - HELD_EVAL_GAP) weight += HELD_BELOW_EVAL;
                if (parent_eval_known && best_value <= -(ss - 1)->static_eval - HELD_PARENT_GAP)
                    weight += HELD_BELOW_PARENT;
                const int gain = std::clamp(HELD_BONUS_PLY * depth - HELD_BONUS_OFFSET, 0, HELD_BONUS_MAX)
                               * std::max(0, weight) * HELD_STEP / 100;
                if (gain > 0)
                    teach_quiet(worker, ss - 1, (ss - 1)->forced_ply_count > 0, prev_pc, prev_move,
                                gain * HELD_MAIN / 10000, gain * HELD_ONE_PLY / 10000, gain * HELD_TWO_PLY / 10000);
            }
        }

        // Every move failed low here, so best_value is only an upper bound: it
        // proves the eval too high when below it and nothing when above. The
        // best move is only the least bad, so whether it captures says nothing.
        if (!pv_node && !pos.is_check() && best_value < eval && !known_eg
            && abs(best_value) < VALUE_KNOWN_WIN && abs(eval) < VALUE_KNOWN_WIN
            && moves_played > 0 && depth >= 2) {
            teach_correction(pos, best_value - eval, CORRECTION_NOISE_LOW);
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

        // The nodes at ply 0 read the cutoffs of ply 1, which every other node clears two plies down
        worker->stack[2].cutoff_count = 0;

        // Search all root moves with current bounds
        int root_moves_searched = 0;
        Value running_alpha = alpha;  // PVS window only, NOT the aspiration bound

        for (ScoredMove* it = moves; it != end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;
            if (check_time()) break;

            // The root's stack entry holds the move it searches, as every
            // node's entry holds its move, for the replies' histories
            note_move(worker, &worker->stack[0], pos.is_check(), it->move, pos.piece_on(it->move.from()));
            worker->stack[0].move_count = root_moves_searched + 1;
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
                // Zero-window scout search. A late root move is searched shallower first, by what its rank takes off
                // at any PV node (the move loop's sum), and again in full where it beats alpha. Stockfish reduces at
                // its root too
                const int rank = root_moves_searched + 1;
                const int r = log_table[std::min(depth, 255)] * log_table[std::min(rank, 255)]
                            + RANK_OFFSET - RANK_PV_NODE + RANK_ON_PV
                            + LMR_OFFSET - LMR_ON_PV - LMR_PV_NODE - LMR_RANK * rank;
                const int first_depth = std::min(asp_depth, std::max(1, asp_depth - r / LMR_PLY) + 1);
                value = -search_worker(pos, worker->stack + 1, -running_alpha - 1, -running_alpha,
                                       first_depth, true);
                if (first_depth < asp_depth && value > running_alpha && !stop.load(std::memory_order_relaxed)) {
                    worker->stack[1].re_search = true;
                    value = -search_worker(pos, worker->stack + 1, -running_alpha - 1, -running_alpha,
                                           asp_depth, true);
                    worker->stack[1].re_search = false;
                }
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

// Readies a worker that persists across searches: its tables keep all they know
// but what they learned near the last root.
static void begin_worker_search(SearchWorker* w) {
    std::memset(w->low_ply_odds, 0, sizeof(w->low_ply_odds));
    const SPSAParams& sp = SPSAParams::get();
    SearchWorker::OwnKinds& own = w->own;
    own.tables = (sp.focus_to | sp.focus_from | sp.answer_class | sp.plan_class | sp.threat_square | sp.coarse_reply | sp.root_branch
                  | sp.kin_class | sp.line_class | sp.plan_move | sp.lesser_for | sp.their_best | sp.both_last | sp.reason_gone
                  | sp.last_reply | sp.former_best | sp.reach_for) != 0;
    own.sure = own_on(sp.voice_sure);
    own.speaks = own.tables || own.sure || sp.voice_weights != 0;
    own.costs = (sp.cost_order | sp.cost_lmr | sp.cost_takes | sp.hard_lesson | sp.hard_node | sp.cutoffs_for) != 0;
    own.effort = (sp.effort_keep | sp.effort_lmr | sp.effort_ext | sp.effort_store | sp.cost_order) != 0;
    own.reduces = (sp.cost_lmr | sp.effort_lmr | sp.held_move | sp.hard_node | sp.cutoffs_for | sp.hist_out | sp.gift_lmr
                   | sp.gift_label | sp.piece_gap | sp.held_low | sp.table_doubt) != 0;
    own.doubts = (sp.table_doubt | sp.table_count) != 0;
    own.take_odds = (sp.take_worth | sp.take_turn | sp.take_for | sp.quiet_tail | sp.take_drop) != 0;
    own.gifts = own_on(sp.gift_king);
    own.by_turns = own_on(sp.take_turn) || own_on(sp.quiet_tail) || own_side(sp.take_worth) != 0;
    own.teaches = own.costs || own.take_odds || (sp.focus_take | sp.their_best | sp.mind_change | sp.old_news | sp.blame_less
                                                 | sp.budget_count | sp.piece_gap | sp.reason_gone | sp.last_reply
                                                 | sp.near_miss) != 0;
    own.pace = (sp.pace_far | sp.pace_mature | sp.pace_sign | sp.pace_old | sp.pace_source | sp.pace_finds
                | sp.pace_sure) != 0;
    set_pace(w->pace);
    own.takes = (sp.cost_takes | sp.save_take | sp.focus_take | sp.take_memory) != 0;
    own.remembers = own_on(sp.loss_memory);
    own.orders = own.speaks || own.remembers || (sp.lesser_for | sp.loser_for | sp.check_for) != 0;
    own.stand_for = own_part(&SPSAParams::stand_for);
    own.low_plies = own_part(&SPSAParams::low_ply_out) ? 0 : 3;
}

// The last iteration the search may start: "go depth", else MAX_PLY. "go mate
// N" sets no depth: a selective search's nominal depth does not bound the
// mates it can prove, so it searches until an iteration proves a mate in N
// (mate_proven) or the GUI stops it.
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

    // Initialize stack
    for (int i = -SearchWorker::BEFORE_ROOT; i < MAX_PLY_PLUS_6; ++i) {
        w->stack[i].ply = i - 1;
        w->stack[i].current_move = MOVE_NONE;
        w->stack[i].moved_piece = NO_PIECE;
        w->stack[i].replies = &no_replies;
    }
    set_root_eval(pos_copy, &w->stack[0]);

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

    // Track search start time for time management. While pondering the own
    // clock has not started, and take_ponderhit() starts it.
    search_start = std::chrono::steady_clock::now();
    clock_start = search_start;
    hit_taken = false;
    last_line = {};

    Move best_move = MOVE_NONE;
    Value best_value = -VALUE_INFINITE;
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

    // The search stack: stack[0] is the root's entry at ply -1 (it holds the
    // root move being searched), stack[1] the root moves' children at ply 0
    for (int i = -SearchWorker::BEFORE_ROOT; i < MAX_PLY_PLUS_6; ++i) {
        worker->stack[i].ply = i - 1;
        worker->stack[i].current_move = MOVE_NONE;
        worker->stack[i].moved_piece = NO_PIECE;
        worker->stack[i].replies = &no_replies;
    }
    set_root_eval(pos, &worker->stack[0]);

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
            depth1_done.store(true, std::memory_order_relaxed);
        }

        // Save root position to TT for PV extraction
        if (depth_best_move != MOVE_NONE && !stop.load(std::memory_order_relaxed)) {
            bool root_found;
            TTEntry* root_tte = TT.probe(pos.key(), root_found);
            if (TT.should_store(root_tte, root_found, root_depth))
                root_tte->save(pos.key(), depth_best_value, true, BOUND_EXACT,
                               root_depth, depth_best_move, VALUE_INFINITE, TT.generation(), 63);
        }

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

    // This search's own time (for the next own move's lag sample) is taken
    // when its reply is released: finish_clock(), after hold_reply()

    // Keep main worker alive, so history persists for next search in same game
    worker = nullptr;

    return best_move;
}

// The printed score and the win, draw and loss estimate come from an ordered logit fitted to 179,375 scored moves of
// our own 40+0.4 games (OpenBench test 873, network gen1024w_02q). With u = ln(men / 32), the side to move wins at
// score x with chance 1/(1+exp((a-x)/b)) and loses with 1/(1+exp((a+x)/b)), where a and b are cubics in u. a is
// the score at which the side to move wins half its games, so a score is printed as 100 x / a, and +1.00 means a
// 50% chance to win at any material. Refit when the network changes.
struct WinModel {
    double a, b;
};

static WinModel win_model(const Position& pos) {
    const double u = std::log(std::clamp(popcount(pos.pieces()), 2, 32) / 32.0);
    return {239.5360 + u * (-92.3755 + u * (1.7918 + u * -77.8359)),
            91.5714 + u * (117.4721 + u * (157.3873 + u * 38.2290))};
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
    static thread_local const std::unique_ptr<Position> walk = std::make_unique<Position>();
    Position& pv_pos = *walk;
    pv_pos.set_from(pos);
    int pv_count = 0;
    uint64_t pv_keys[64];
    bool pv_game_over = false;

    if (seed_move != MOVE_NONE) {
        pv_keys[0] = pv_pos.key();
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

        pv_keys[pv_count++] = pv_pos.key();
        if (!pv_game_over) std::format_to(std::back_inserter(line), " {}", m);
        if (!pv_pos.do_move(m)) break;
        if (!pv_game_over) pv_game_over = pv_pos.is_draw();
    }

    line += "\n";

    // Thread-safe output
    uci_safe_output(line);
}

void clear_correction_history() {
    // Tables live per-worker, and every worker persists across searches (the
    // main one and the helpers'), so all of them are cleared between games.
    auto clear = [](SearchWorker* w) {
        std::memset(w->corrections, 0, sizeof(w->corrections));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_search_history() {
    auto clear = [](SearchWorker* w) {
        std::memset(w->history, 0, sizeof(w->history));
        std::memset(w->capture_history, 0, sizeof(w->capture_history));
        std::memset(w->replies.data(), 0, w->replies.size() * sizeof(ReplyRows));
        std::memset(w->pawn_odds.data(), 0, w->pawn_odds.size() * sizeof(PieceToHistory));
        std::memset(w->own_odds.data(), 0, w->own_odds.size() * sizeof(PieceToHistory));
        std::memset(w->move_odds, 0, sizeof(w->move_odds));
        std::memset(w->low_ply_odds, 0, sizeof(w->low_ply_odds));
        w->node_odds = NodeOdds();
        w->usual_check = 0;
        w->change_lately = w->change_always = RunningMean();
        std::memset(w->take_works, 0, sizeof(w->take_works));
        w->takes_work = 1 << 18;
        w->usual_held = w->usual_low = 0;
        std::memset(w->gave, 0, sizeof(w->gave));
        w->usual_gap = RunningMean();
        std::fill_n(w->usual_told, 16, RunningMean());
        std::fill_n(w->usual_gift, 3, RunningMean());
        std::fill_n(w->usual_cuts, 16, RunningMean());
        std::fill_n(&w->reasons[0][0], 12 * 64, SearchWorker::Reason{});
        w->usual_hash_odds = RunningMean();
        std::fill_n(w->usual_take, 6, RunningMean());
        std::memset(w->last_change, 0, sizeof(w->last_change));
        for (Stack& s : w->stack_room) s.last_take = MOVE_NONE;
        w->voice_weights = VoiceWeights();
        w->costs = Costs();
        std::memset(&w->fact_odds, 0, sizeof(w->fact_odds));
        w->take_odds = TakeOdds();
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
