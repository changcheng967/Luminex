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
#include <mutex>
#include <optional>
#include <sstream>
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

// Per-thread search state for lazy SMP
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
// More places to learn in, for the switches of ideas-own
constexpr int KING_ZONES = 12;            // KingZones: the parts of the board that a king is in, three across and four up
constexpr int MATERIAL_ROWS = 6561;       // MaterialOdds: the pieces on the board, none, one or two and more of each kind
constexpr int SQUARES_ROWS = 4 * 4096;    // ReplySquares: the last move by its squares, its side and whether it took
constexpr int TAKE_ROWS = 2048;           // TakeOwn: the placements of our king and pieces told apart for captures
using TypeToHistory = int16_t[6][64];     // a history of one side's moves by the type of the piece and its destination
using TakeToHistory = int16_t[6][64][6];  // the same for captures, by the type of the victim too
constexpr int CORRECTIONS = 9;            // the correction tables: six, and three for CorrMaterial and CorrHalves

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
    int32_t state[7][4] = {};  // NodeState of ideas-own: how restless the hash entry shows the node, and the men on the board

    NodeOdds() {
        for (auto& by_depth : place)
            for (auto& by_count : by_depth)
                for (int32_t& entry : by_count) entry = NODE_START * 65536 / 1000;
    }
};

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
    // The tables of ideas-engines, B, that its switches alone read and write. By the side to move, the pawns and the kings
    // the last quiet move that cut (StructRefute), and the history of the captures whose target is defended (TakeDefended)
    Move refutations[2][1 << 14] = {};
    int16_t defended_captures[12][64][7] = {};
    // By the side to move the log odds of the square that a quiet move leaves and of the one that it enters, in 65536ths of
    // a unit (SquareVoices). And the nodes that a move near the root took in this search, under a key of its own (NodeShare)
    int32_t square_odds[2][2][64] = {};
    struct NodeCount {
        uint32_t check = 0;
        uint32_t nodes = 0;
    };
    static constexpr int NODE_COUNTS = 4096;
    NodeCount node_counts[NODE_COUNTS] = {};
    // Per worker, not shared: these are written after every quiet move. They
    // stand on large pages, since each node reads rows far apart in them.
    LargeArray<ReplyRows> replies;         // 9 MiB
    LargeArray<PieceToHistory> pawn_odds;  // 12 MiB
    LargeArray<PieceToHistory> own_odds;   // 12 MiB
    // The other tables that hold log odds, which start at 0 (teach_voices):
    // by the side to move and the move's squares, at plies 1 to 3 (index 0
    // unused, emptied before every search), and what the node itself says.
    int16_t move_odds[2][64][64] = {};
    int16_t low_ply_odds[6][12][64] = {};   // plies 4 and 5 for LowPlyFive
    NodeOdds node_odds;
    // The tables of ideas-own. The large ones get their room when a search starts with their switch on
    int16_t zone_odds[KING_ZONES * KING_ZONES][12][64] = {};   // KingZones, 216 KiB
    int16_t threat_history[4][2][64][64] = {};                 // ThreatMain, by whether the two squares are attacked
    LargeArray<PieceToHistory> material_odds;                  // MaterialOdds, 10 MiB
    LargeArray<TypeToHistory> reply_squares;                   // ReplySquares, 12 MiB
    LargeArray<TakeToHistory> take_own;                        // TakeOwn, 9 MiB
    LargeArray<TypeToHistory> own_history;                     // OwnHistory, 6 MiB
    // In correction_keys' order, 32 KiB each. Per worker: shared, every thread
    // would write six of their lines a node.
    CorrectionTable corrections[CORRECTIONS];
    // Per worker: shared, every miss write would bounce cache lines across
    // threads, and the TT already shares evals between threads. It keeps its
    // entries from one search to the next (clear_search_history clears it).
    EvalCacheEntry eval_cache[EVAL_CACHE_SIZE] = {};
    // For the switches of ideas-engines: two more tables of corrections, by the last moves (CorrMove and CorrFour), and what
    // the last score of the root adds to the evals of each side (Optimism)
    CorrectionTable move_corrections[2];
    int lean[2] = {0, 0};
    // Ply below which null moves are banned while a null-move verification
    // search is running (0 = no ban)
    int nmp_disabled_ply = 0;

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
    const uint64_t key = pos.table_key();   // key_after, by which a move's child is looked up here, knows the clock too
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

// The network's eval of a position from the cache by its key alone, or VALUE_INFINITE where the cache has none
inline Value peek_eval_cache(uint64_t key) {
    const EvalCacheEntry& e = worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)];
    return e.check == (uint32_t(key >> 32) | 1u) ? Value(e.value) : VALUE_INFINITE;
}

// The pieces on the board without the pawns as a number below MATERIAL_ROWS: none, one or two and more of each kind
inline int material_of(const Position& pos) {
    int index = 0;
    for (const Color c : {WHITE, BLACK})
        for (const PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN})
            index = index * 3 + std::min(popcount(pos.pieces(c, pt)), 2);
    return index;
}

// The parts of a position the correction history looks at: the pawns, White's
// pieces, Black's pieces, the minor pieces, the major pieces, and the kings with
// the pawns. CorrMaterial of ideas-own brings one more by the material, CorrHalves
// two by the pawns on the files a to d and on the files e to h.
struct CorrectionKeys {
    uint64_t key[CORRECTIONS];
    int count;
};
inline CorrectionKeys correction_keys(const Position& pos) {
    const uint64_t kings = (uint64_t(pos.king_sq(WHITE)) * 0x9E3779B97F4A7C15ULL)
                         ^ (uint64_t(pos.king_sq(BLACK)) * 0x58DEDDC021B79D2AULL);
    // CorrQueen: the first table knows the pawns with a queen on the board apart from the same pawns without one, since the
    // eval errs otherwise there. Known from Stockfish (mstembera, 2026)
    const uint64_t queens = own_on(SPSAParams::get().corr_queen) && !pos.pieces(QUEEN) ? 0xC2B2AE3D27D4EB4FULL : 0;
    CorrectionKeys keys;
    keys.key[0] = pos.pawn_key() ^ queens;
    keys.key[1] = pos.nonpawn_key(WHITE);
    keys.key[2] = pos.nonpawn_key(BLACK);
    keys.key[3] = pos.minor_key();
    keys.key[4] = pos.major_key();
    keys.key[5] = pos.pawn_key() ^ kings;
    keys.count = 6;
    const SPSAParams& sp = SPSAParams::get();
    if (own_on(sp.corr_material) || own_on(sp.corr_halves)) {
        // Spreads a number over all 64 bits, by the end of MurmurHash3 (Austin Appleby)
        const auto spread = [](uint64_t x) {
            x = (x ^ x >> 33) * 0xFF51AFD7ED558CCDULL;
            x = (x ^ x >> 33) * 0xC4CEB9FE1A85EC53ULL;
            return x ^ x >> 33;
        };
        const Bitboard white = pos.pieces(WHITE, PAWN), black = pos.pieces(BLACK, PAWN);
        if (own_on(sp.corr_material))
            keys.key[keys.count++] = spread(uint64_t(material_of(pos)) * 81 + popcount(white) * 9 + popcount(black) + 1);
        if (own_on(sp.corr_halves)) {
            constexpr Bitboard LEFT = 0x0F0F0F0F0F0F0F0FULL;
            keys.key[keys.count++] = spread((white & LEFT) ^ spread(black & LEFT));
            keys.key[keys.count++] = spread((white & ~LEFT) ^ spread(black & ~LEFT));
        }
    }
    return keys;
}

inline uint32_t& correction_entry(CorrectionTable& table, Color stm, uint64_t key) {
    return table.data[stm][uint32_t(key) & ((1 << CORRECTION_BITS) - 1)];
}
inline uint8_t correction_tag(uint64_t key) { return uint8_t(key >> CORRECTION_BITS); }

inline int get_total_correction(const Position& pos) {
    const CorrectionKeys keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    int sum = 0;
    for (int i = 0; i < keys.count; ++i) {
        const uint32_t entry = correction_entry(tables[i], stm, keys.key[i]);
        sum += uint8_t(entry) == correction_tag(keys.key[i]) ? int32_t(entry) >> 16 : 0;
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

// How unsure the correction of a position is, as the usual size of its error in centipawns: the root of its six
// entries' variances together. One that does not know the position counts as one never taught
inline int correction_doubt(const Position& pos) {
    const CorrectionKeys keys = correction_keys(pos);
    int total = 0;
    for (int i = 0; i < keys.count; ++i) {
        const uint32_t entry = correction_entry(worker->corrections[i], pos.side_to_move(), keys.key[i]);
        const bool known = uint8_t(entry) == correction_tag(keys.key[i]) && uint8_t(entry >> 8) != 0;
        total += known ? variance_of(uint8_t(entry >> 8)) : CORRECTION_NEW * 16;
    }
    // The rules that read it know six tables, so more of them count as six
    if (keys.count != 6) total = total * 6 / keys.count;
    return int(std::sqrt(float(total) / 16) + .5f);
}

// The doubt in centipawns of a margin: what lies beyond the usual, weighted and bounded as reverse futility does it, for
// the switches of ideas-own that go by it
inline int doubt_points(const Position& pos) {
    return std::clamp((correction_doubt(pos) - DOUBT_USUAL) * DOUBT_WEIGHT, DOUBT_MIN, DOUBT_MAX);
}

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
    const CorrectionKeys keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    uint32_t* entries[CORRECTIONS];
    int values[CORRECTIONS], variances[CORRECTIONS];
    int total = noise * 16;
    for (int i = 0; i < keys.count; ++i) {
        entries[i] = &correction_entry(tables[i], stm, keys.key[i]);
        const uint32_t entry = *entries[i];
        const bool known = uint8_t(entry) == correction_tag(keys.key[i]) && uint8_t(entry >> 8) != 0;
        values[i] = known ? int32_t(entry) >> 16 : 0;
        variances[i] = known ? variance_of(uint8_t(entry >> 8)) : NEW;
        total += variances[i];
    }
    const int64_t per_variance = 0xFFFFFFFFu / uint32_t(total);   // one division for all six shares
    for (int i = 0; i < keys.count; ++i) {
        const int64_t share = (variances[i] * per_variance) >> 16;   // of the miss, in 65536ths
        const int step = int((share * (error * 256 - values[i] * CORRECTION_LEAK / 100) + 32768) >> 16);
        const int value = std::clamp(values[i] + step, -MOST, MOST);
        const uint8_t spread = spread_of(variances[i] - int((share * variances[i]) >> 16) + CORRECTION_DRIFT);
        *entries[i] = uint32_t(value) << 16 | uint32_t(spread) << 8 | correction_tag(keys.key[i]);
    }
}

// CorrMove and CorrFour of ideas-engines: two more tables of corrections, which know the last moves in place of the
// position. The first goes by the piece and the square of the last move, as in Calvin (Dan Kelsey), the second by the moves
// one and four plies back, as in Viridithas (Cosmo Bobak). Stockfish has tables by pairs of moves too. This is the key of
// the node of ss in one of them, or NO_KEY where its switch is off or the line has no such move
constexpr uint64_t NO_KEY = ~uint64_t(0);
inline uint64_t move_correction_key(const Stack* ss, int table) {
    const SPSAParams& sw = SPSAParams::get();
    const auto place = [&](int back) {
        return uint64_t((ss - back)->moved_piece) * 64 + uint64_t((ss - back)->current_move.to());
    };
    if (!own_on(table == 0 ? sw.corr_move : sw.corr_four) || (ss - 1)->moved_piece == NO_PIECE) return NO_KEY;
    if (table == 0) return place(1);
    return (ss - 4)->moved_piece == NO_PIECE ? NO_KEY : (place(1) * 1024 + place(4)) * 0x9E3779B97F4A7C15ULL >> 40;
}

// What all the tables of corrections add to the eval of the node of ss
inline int whole_correction(const Position& pos, const Stack* ss) {
    const SPSAParams& sw = SPSAParams::get();
    int sum = get_total_correction(pos);
    if (own_on(sw.corr_move) || own_on(sw.corr_four))
        for (int i = 0; i < 2; ++i)
            if (const uint64_t key = move_correction_key(ss, i); key != NO_KEY) {
                const uint32_t entry = correction_entry(worker->move_corrections[i], pos.side_to_move(), key);
                if (uint8_t(entry) == correction_tag(key)) sum += (int32_t(entry) >> 16) / 256;
            }
    return std::clamp(sum, -200, 200);
}

// A lesson for all of them. The two tables by the moves take their shares of the miss by the rule of teach_correction, for
// which the variance of the six others together is the square of their doubt. The six take the smaller share that is left to
// them, as if the lesson were noisier by the variance of the two
inline void teach_corrections(const Position& pos, const Stack* ss, int error, int noise) {
    const SPSAParams& sw = SPSAParams::get();
    if (own_on(sw.corr_move) || own_on(sw.corr_four)) {
        const int miss = std::clamp(error, -CORRECTION_LESSON_MAX, CORRECTION_LESSON_MAX), six = correction_doubt(pos);
        uint32_t* entries[2] = {};
        int values[2] = {}, variances[2] = {};
        uint8_t tags[2] = {};
        for (int i = 0; i < 2; ++i)
            if (const uint64_t key = move_correction_key(ss, i); key != NO_KEY) {
                entries[i] = &correction_entry(worker->move_corrections[i], pos.side_to_move(), key);
                tags[i] = correction_tag(key);
                const uint32_t entry = *entries[i];
                const bool known = uint8_t(entry) == tags[i] && uint8_t(entry >> 8) != 0;
                values[i] = known ? int32_t(entry) >> 16 : 0;
                variances[i] = known ? variance_of(uint8_t(entry >> 8)) : variance_of(spread_of(CORRECTION_NEW * 16));
            }
        const int64_t total = int64_t(six * six + noise) * 16 + variances[0] + variances[1];
        for (int i = 0; i < 2; ++i) {
            if (!entries[i]) continue;
            const int64_t share = int64_t(variances[i]) * 65536 / total;
            const int step = int((share * (miss * 256 - values[i] * CORRECTION_LEAK / 100) + 32768) >> 16);
            const int value = std::clamp(values[i] + step, -CORRECTION_TABLE_MAX * 256, CORRECTION_TABLE_MAX * 256);
            const uint8_t spread = spread_of(variances[i] - int(share * variances[i] >> 16) + CORRECTION_DRIFT);
            *entries[i] = uint32_t(value) << 16 | uint32_t(spread) << 8 | tags[i];
        }
        noise += (variances[0] + variances[1]) / 16;
    }
    teach_correction(pos, error, noise);
}

// Optimism of ideas-engines (lean_on_score): what the eval of a position takes from the last score of the root, seen from
// the side to move. Less with fewer men, where a lead decides by itself. No table keeps it
inline int root_lean(const Position& pos) {
    const int lean = worker->lean[int(pos.side_to_move())];
    return lean == 0 ? 0 : lean * popcount(pos.pieces()) / 32;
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

// Small helpers of ideas-engines, B. TakeDefended: the captures whose target the other side defends have a history apart,
// as in Stockfish (mstembera, 2026), Berserk (Jay Honnold) and Stormphrax (Ciekce). A node notes the squares that the other
// side attacks in its stack entry before it takes anything, or none where the switch is off
static Bitboard squares_attacked(const Position& pos, Color side) {
    const Bitboard occ = pos.pieces();
    Bitboard all = pawn_attacks_bb(side, pos.pieces(side, PAWN)) | king_attacks_bb(pos.king_sq(side));
    for (Bitboard b = pos.pieces(side, KNIGHT); b;) all |= knight_attacks_bb(pop_lsb(b));
    for (Bitboard b = pos.pieces(side, BISHOP, QUEEN); b;) all |= bishop_attacks_bb(pop_lsb(b), occ);
    for (Bitboard b = pos.pieces(side, ROOK, QUEEN); b;) all |= rook_attacks_bb(pop_lsb(b), occ);
    return all;
}
inline int16_t (&take_table(SearchWorker* w, const Stack* ss, Move m))[12][64][7] {
    return ss->guarded & square_bb(m.to()) ? w->defended_captures : w->capture_history;
}
// Where StructRefute keeps the last quiet move of the side to move that cut with the pawns and kings as they stand
inline Move& refutation_of(SearchWorker* w, const Position& pos) {
    const uint64_t kings = uint64_t(pos.king_sq(WHITE)) * 64 + uint64_t(pos.king_sq(BLACK));
    return w->refutations[int(pos.side_to_move())][(pos.pawn_key() ^ kings * 0x9E3779B97F4A7C15ULL) >> 50];
}
// NodeShare: the nodes that the move m took at a position near the root in this search, or that all its moves took where m
// is MOVE_NONE. The key of the two together finds them, and the larger tree keeps a slot that two of them want
inline uint64_t node_count_key(const Position& pos, Move m) { return pos.key() ^ uint64_t(m.raw()) * 0x9E3779B97F4A7C15ULL; }
inline uint32_t nodes_of(const SearchWorker* w, uint64_t key) {
    const SearchWorker::NodeCount& slot = w->node_counts[uint32_t(key) & (SearchWorker::NODE_COUNTS - 1)];
    return slot.check == (uint32_t(key >> 32) | 1u) ? slot.nodes : 0;
}
inline void add_nodes(SearchWorker* w, uint64_t key, uint64_t count) {
    SearchWorker::NodeCount& slot = w->node_counts[uint32_t(key) & (SearchWorker::NODE_COUNTS - 1)];
    const uint32_t check = uint32_t(key >> 32) | 1u;
    if (slot.check != check) {
        if (slot.nodes > count) return;
        slot = {check, 0};
    }
    slot.nodes = uint32_t(std::min<uint64_t>(std::numeric_limits<uint32_t>::max(), slot.nodes + count));
}
// The share of a move among them, in 1024ths, 0 while there are few
inline int node_share_of(const SearchWorker* w, const Position& pos, Move m) {
    const uint64_t all = nodes_of(w, node_count_key(pos, MOVE_NONE));
    return all < 256 ? 0 : int(std::min<uint64_t>(nodes_of(w, node_count_key(pos, m)), all) * 1024 / all);
}

// Thread-local node counter to avoid atomic overhead on every node
static thread_local uint64_t local_nodes = 0;
static thread_local uint64_t last_reported_nodes = 0;

static constexpr int LMR_PLY = 1024;   // a ply in the units of the reductions
// The logarithms of the depth and of a move's rank, whose product the rank
// reduction starts from (the chessprogramming wiki's late move reductions)
static std::array<int, 256> log_table = [] {
    std::array<int, 256> t{};
    for (int i = 1; i < 256; ++i)
        t[i] = int(RANK_LOG / 100.0 * std::log(double(i)));
    return t;
}();

// The squares that a side attacks
inline Bitboard attacked_by(const Position& pos, Color side) {
    const Bitboard occ = pos.pieces();
    Bitboard all = pawn_attacks_bb(side, pos.pieces(side, PAWN)) | king_attacks_bb(pos.king_sq(side));
    for (Bitboard b = pos.pieces(side, KNIGHT); b;) all |= knight_attacks_bb(pop_lsb(b));
    for (Bitboard b = pos.pieces(side, BISHOP, QUEEN); b;) all |= bishop_attacks_bb(pop_lsb(b), occ);
    for (Bitboard b = pos.pieces(side, ROOK, QUEEN); b;) all |= rook_attacks_bb(pop_lsb(b), occ);
    return all;
}

// ThreatMain of ideas-own reads the squares that the opponent attacks. A node works them out before it makes a move, or
// teaches one, and they stay in its stack entry for the lessons that its children give to that move
inline void know_attacks(Stack* ss, const Position& pos) {
    if (own_on(SPSAParams::get().threat_main)) ss->attacked = attacked_by(pos, Color(pos.side_to_move() ^ 1));
}

// Whether the opponent attacks the square that a move leaves, and the one that it enters, as a number below 4
inline int attack_kind(Bitboard attacked, int from, int to) { return int(attacked >> from & 1) + 2 * int(attacked >> to & 1); }

// The main history entry of a move by piece pc at the node of ss. ThreatMain: one of four tables, told apart by whether the
// opponent attacks the two squares. Other engines split their main history so, Berserk (Jay Honnold) and Stormphrax
// (Ciekce) among them. Here only the reductions, the evasions and the root read it, not the order of the quiet moves
inline int16_t& main_history(SearchWorker* w, const Stack* ss, Piece pc, Move m) {
    const int us = int(color_of_piece(pc)), from = int(m.from()), to = int(m.to());
    if (own_on(SPSAParams::get().threat_main)) return w->threat_history[attack_kind(ss->attacked, from, to)][us][from][to];
    return w->history[us][from][to];
}

// The capture history of a take of victim by piece pc at the node of ss, in points. TakeOwn, ours: a second table beside it
// is told apart by where our king and pieces stand, as the ninth table of the quiet moves is, and the two count half each
inline int16_t* take_by_own(const Stack* ss, Piece pc, Move m, PieceType victim) {
    return ss->take_row ? ss->take_row + (int(piece_kind(pc)) * 64 + int(m.to())) * 6 + int(victim) : nullptr;
}
inline int capture_points(SearchWorker* w, const Stack* ss, Piece pc, Move m, PieceType victim) {
    const int points = take_table(w, ss, m)[int(pc)][int(m.to())][int(victim)];
    const int16_t* const second = take_by_own(ss, pc, m, victim);
    return second ? (points + *second) / 2 : points;
}
inline void teach_capture(SearchWorker* w, const Stack* ss, Piece pc, Move m, PieceType victim, int step) {
    history_step(take_table(w, ss, m)[int(pc)][int(m.to())][int(victim)], step);
    if (int16_t* const second = take_by_own(ss, pc, m, victim)) history_step(*second, step);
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
    // ReplySquares of ideas-own: the replies to it by the two squares of it, its side and whether it took something
    ss->squares_row = own_on(SPSAParams::get().reply_squares) && !w->reply_squares.empty()
                    ? &w->reply_squares[((kind & 1) * 2 + int(piece_color(pc))) * 4096 + (m.raw() & 0xFFF)][0][0] : nullptr;
    ss->voices.speaks = false;
    ss->record = 0;
    ss->first_guess = false;
}

// The log odds of the quiet replies to the move that led to the node of ss, found by its piece and the square it entered,
// or with ReplySquares by its two squares
inline int16_t* one_ply_row(const Stack* ss) {
    return (ss - 1)->squares_row ? (ss - 1)->squares_row : &(ss - 1)->replies->one_ply_odds[0][0];
}

// What is known of the moves after the one made `back` plies before the node of ss, zeros where there was none. The
// entries before the root's hold no move (SearchWorker::stack_room)
inline ReplyRows& replies_to(const Stack* ss, int back) { return *(ss - back)->replies; }

// Whether an entry is one of no_replies, which nothing teaches
inline bool is_silent(const int16_t* entry) {
    return uintptr_t(entry) - uintptr_t(&no_replies) < sizeof(ReplyRows);
}

// Whether the rows that a node reads of one table are all different ones. A move made again two or four plies later has
// the same rows, and then one entry may speak twice for a quiet move
inline bool rows_apart(const Stack* ss) {
    const auto differ = [&](int a, int b) { return (ss - a)->replies != (ss - b)->replies; };
    return differ(1, 3) & differ(2, 4) & differ(2, 6) & differ(4, 6);
}

// The rows of the histories that the reduction of a node's quiet moves reads, found once for all of them: the main
// history's by the squares a move leaves and enters, and those of the replies to the opponent's last move and of the
// moves after our own last one, by the type of the piece that moves and its destination
struct QuietRows {
    const int16_t (*main[4])[64];   // one table four times, or with ThreatMain of ideas-own four of them (main_history)
    const int16_t (*one_ply)[64];
    const int16_t (*two_ply)[64];
    Bitboard attacked;
    QuietRows(const SearchWorker* w, const Stack* ss, Color us)
        : one_ply(replies_to(ss, 1).one_ply), two_ply(replies_to(ss, 2).two_ply), attacked(ss->attacked) {
        const bool apart = own_on(SPSAParams::get().threat_main);
        for (int kind = 0; kind < 4; ++kind) main[kind] = apart ? w->threat_history[kind][int(us)] : w->history[int(us)];
    }
};
struct QuietHistory {
    int main = 0, one_ply = 0, two_ply = 0;
};
inline QuietHistory quiet_history(const QuietRows& rows, PieceType pt, Move m) {
    const int from = int(m.from()), to = int(m.to());
    return {rows.main[attack_kind(rows.attacked, from, to)][from][to], rows.one_ply[pt][to], rows.two_ply[pt][to]};
}

// Their sum as the order of qsearch's evasions weighs it, the reply tables about twice (Stockfish's shape)
inline int combined_history(const QuietHistory& h) {
    return h.main + h.one_ply * EVASION_ONE_PLY / 100 + h.two_ply * EVASION_TWO_PLY / 100;
}

// Loads ahead what the quiet moves of the side to move can read of so many rows: two cache lines, a half of the board
// each, for every type of piece that it has, and of the king's the half that he can enter
inline void prefetch_rows(const Position& pos, Color us, const int16_t* const* rows, int count) {
    const auto load = [&](PieceType pt, int square) {
        for (int i = 0; i < count; ++i) __builtin_prefetch(rows[i] + int(pt) * 64 + square);
    };
    for (const PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
        if (pos.pieces(us, pt)) load(pt, 0), load(pt, 32);
    const Bitboard steps = king_attacks_bb(pos.king_sq(us)) & ~pos.pieces(us);
    if (steps & 0xFFFFFFFF) load(KING, 0);
    if (steps >> 32) load(KING, 32);
}

// The reply tables' lesson where a switch of ideas-engines, B, changes how they learn. SharedDecay: an entry gives back a
// share of what the rows of the line say together, their mean, and not of its own value. So a row that lags behind the
// others catches up, and one that says more than they do falls. Known from PlentyChess (Yoshie2000), Stormphrax (Ciekce),
// Hobbes (Dan Kelsey) and Tarnished (Anik Patel). ChainReply: a lesson weighs a fifth more where all rows say that the move
// is good, and a fifth less where none does. Known from Stockfish (FauziAkram and Daniel Samek, 2026)
static void teach_replies(const Stack* ss, bool in_check, int pt, int to, int one_ply_step, int two_ply_step) {
    const SPSAParams& sp = SPSAParams::get();
    int16_t* entries[4];
    int steps[4], rows = 0, sum = 0, good = 0;
    const auto add = [&](int back, int step) {
        ReplyRows& r = replies_to(ss, back);
        if (&r == &no_replies) return;
        entries[rows] = back == 1 ? &r.one_ply[pt][to] : &r.two_ply[pt][to];
        steps[rows] = std::clamp(step, -HISTORY_MAX, HISTORY_MAX);
        good += *entries[rows] > 0;
        sum += *entries[rows++];
    };
    add(1, one_ply_step);
    add(2, two_ply_step);
    if (!in_check) {
        add(4, two_ply_step * REPLY_FOUR_PLY / REPLY_PARTS);
        add(6, two_ply_step * REPLY_SIX_PLY / REPLY_PARTS);
    }
    for (int i = 0; i < rows; ++i) {
        const int step = own_on(sp.chain_reply) ? steps[i] * (80 + 40 * good / rows) / 100 : steps[i];
        const int fades = own_on(sp.shared_decay) ? sum / rows : *entries[i];
        *entries[i] = int16_t(std::clamp(*entries[i] + step - fades * std::abs(step) / HISTORY_MAX, -HISTORY_MAX, HISTORY_MAX));
    }
}

// The main history and the reply tables learn a quiet move by piece pc played at the node of ss, each by its own step.
// The moves made four and six plies before it learn too, by their parts of the two-ply step, but not where the node was
// in check. Known from Stockfish: loco-loco (four plies, 2016) and Michael Chaly (six, 2019)
inline void teach_quiet(SearchWorker* w, const Stack* ss, bool in_check, Piece pc, Move m, int main_step,
                        int one_ply_step, int two_ply_step) {
    // Where a switch changes how the reply tables learn, teach_replies does it, and nothing is left for the steps below
    if (own_on(SPSAParams::get().shared_decay) || own_on(SPSAParams::get().chain_reply)) {
        teach_replies(ss, in_check, piece_type_of(pc), int(m.to()), one_ply_step, two_ply_step);
        one_ply_step = two_ply_step = 0;
    }
    const int pt = piece_type_of(pc), to = int(m.to());
    history_step(main_history(w, ss, pc, m), main_step);
    if (ss->own_history_row) history_step(ss->own_history_row[pt * 64 + to], main_step);   // OwnHistory of ideas-own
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
// eval (Guenther Demetz, 2020), the replies two to six plies back (loco-loco, 2016, Michael Chaly, 2019 and 2023) and
// the pawn structure (Michael Chaly, 2023) are Stockfish's. The table by our own king and pieces is ours: a move that
// worked while they stood so will often work again while they stand so

// The chance that goes with log odds in 65536ths of a unit, in 4096ths
static const std::array<int16_t, 1024> chance_table = [] {
    std::array<int16_t, 1024> t{};
    for (int i = 0; i < 1024; ++i) t[i] = int16_t(4096 / (1 + std::exp((511.5 - i) / 64)) + 0.5);
    return t;
}();
inline int chance(int odds) { return chance_table[std::clamp((odds >> 10) + 512, 0, 1023)]; }

// The log odds that a sum of entries stands for, in 65536ths of a unit
inline int odds_of(int sum) { return int(int64_t(sum) * 65536 / ODDS); }

// The two rows that a position finds for its quiet moves: by its pawns, and by the side to move's king and pieces
inline PieceToHistory& pawn_row_of(SearchWorker* w, const Position& pos) {
    return w->pawn_odds[uint32_t(pos.pawn_key()) & (PAWN_ROWS - 1)];
}
// KoOwnForce: no such table, OwnDeep: none below depth 3 (the first half of no_replies stands in for its row), OwnFew: a
// quarter of its rows. FarDeep is noted here too, for everyone who asks the tables asks for this row first
inline PieceToHistory& own_row_of(SearchWorker* w, Stack* ss, const Position& pos, int depth) {
    static_assert(offsetof(ReplyRows, two_ply) == sizeof(int16_t[6][64]));
    const SPSAParams& sp = SPSAParams::get();
    ss->near_only = own_on(sp.far_deep) && depth < 3;
    if (own_on(sp.ko_own_force) || (own_on(sp.own_deep) && depth < 3)) return *reinterpret_cast<PieceToHistory*>(&no_replies);
    const uint32_t rows = own_on(sp.own_few) ? OWN_ROWS / 4 : OWN_ROWS;
    return w->own_odds[uint32_t(pos.nonpawn_key(pos.side_to_move())) & (rows - 1)];
}

// Two more places to learn in (ideas-own, both ours). KingZones: where both kings stand, each in one of twelve parts of the
// board, since what a piece is good for hangs on them. MaterialOdds: the pieces that both sides have left. A node finds
// its rows before it looks at a quiet move, or teaches one
inline void know_places(SearchWorker* w, Stack* ss, const Position& pos) {
    const SPSAParams& sp = SPSAParams::get();
    const auto zone = [&](Color c) {
        static constexpr uint8_t ACROSS[8] = {0, 0, 0, 1, 1, 2, 2, 2}, UP[8] = {0, 1, 2, 2, 3, 3, 3, 3};
        const Square king = relative_square(c, pos.king_sq(c));
        return UP[rank_of(king)] * 3 + ACROSS[file_of(king)];
    };
    ss->zone_row = own_on(sp.king_zones) ? &w->zone_odds[zone(WHITE) * KING_ZONES + zone(BLACK)][0][0] : nullptr;
    ss->material_row = own_on(sp.material_odds) && !w->material_odds.empty() ? &w->material_odds[material_of(pos)][0][0]
                                                                             : nullptr;
    // TakeOwn and OwnHistory: where our king and pieces stand, as own_row_of has it, for the capture history and for the main
    // history of the reductions
    const uint32_t own = uint32_t(pos.nonpawn_key(pos.side_to_move()));
    ss->take_row = own_on(sp.take_own) && !w->take_own.empty() ? &w->take_own[own & (TAKE_ROWS - 1)][0][0][0] : nullptr;
    ss->own_history_row = own_on(sp.own_history) && !w->own_history.empty() ? &w->own_history[own & (OWN_ROWS - 1)][0][0]
                                                                            : nullptr;
}

// Whether the low-ply table speaks at a ply: at plies 1 to 3, or with LowPlyFive of ideas-own to 5, about as far as
// Stockfish's does
inline bool is_low_ply(int ply) { return ply >= 1 && ply <= (own_on(SPSAParams::get().low_ply_five) ? 5 : 3); }

// Finds the entries that speak for the quiet move m by piece pc at the node of ss, whose position has the rows pawn_row
// and own_row, and returns their sum. A move's place in a row is the type of its piece times 64 plus the square it
// enters
inline int find_voices(SearchWorker* w, const Stack* ss, PieceToHistory& pawn_row, PieceToHistory& own_row, Piece pc,
                       Move m, Voices& v) {
    const int to = int(m.to()), place = int(piece_kind(pc)) * 64 + to, of_piece = int(pc) * 64 + to;
    int16_t* const silent = &no_replies.two_ply_odds[0][0] + place;
    int sum = 0;
    const auto add = [&](int i, int16_t* e) {
        v.entry[i] = e;
        sum += *e;
    };
    add(0, &w->move_odds[int(piece_color(pc))][0][0] + (m.raw() & 0xFFF));
    add(1, one_ply_row(ss) + place);
    add(2, &replies_to(ss, 2).two_ply_odds[0][0] + place);
    add(3, ss->near_only ? silent : &replies_to(ss, 3).one_ply_odds[0][0] + place);
    add(4, ss->near_only ? silent : &replies_to(ss, 4).two_ply_odds[0][0] + place);
    add(5, ss->near_only || own_on(SPSAParams::get().small_out) ? silent
                                                                : &replies_to(ss, 6).two_ply_odds[0][0] + place);
    add(6, &pawn_row[0][0] + of_piece);
    add(7, is_low_ply(ss->ply) ? &w->low_ply_odds[ss->ply][0][0] + of_piece : silent);
    add(8, &own_row[0][0] + of_piece);
    v.count = Voices::ALWAYS;
    if (ss->zone_row) add(v.count++, ss->zone_row + of_piece);
    if (ss->material_row) add(v.count++, ss->material_row + of_piece);
    return sum;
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

// Every entry of v moves by its table's rate times the error, which is in 4096ths and weighs so many 64ths. An entry
// keeps the count of its lessons, up to 15, in its low four bits, and gives up more of its value the further it is from
// 0, so it stays within ODDS_LIMIT
inline void teach_voices(const Voices& v, int error, int weight) {
    constexpr int VALUE_UNIT = ODDS / 16, LIMIT = VALUE_UNIT * ODDS_LIMIT / 1000;
    // LessonSlow and LessonLong: the pace of all entries, and of those with the full count of lessons alone, in 64ths
    if (const int pace = own_side(SPSAParams::get().lesson_slow)) weight = pace > 0 ? weight * 2 / 3 : weight * 3 / 2;
    const int taught_often = own_side(SPSAParams::get().lesson_long);
    const int full = taught_often > 0 ? 32 : taught_often < 0 ? 96 : EARLY_WEIGHT[15];
    const auto teach = [&](int i) {
        if (is_silent(v.entry[i])) return;
        const int lessons = *v.entry[i] & 15, value = *v.entry[i] >> 4;
        const int64_t rate = int64_t(LESSON_RATE[i]) * VALUE_UNIT * 1024 / 1000;
        // No step is larger than LIMIT, so no weight that an option gives a lesson carries an entry over it
        const int64_t whole = (int64_t(error) * weight * (lessons == 15 ? full : EARLY_WEIGHT[lessons]) * rate
                               + (int64_t(1) << 33)) >> 34;
        const int step = int(std::clamp<int64_t>(whole, -LIMIT, LIMIT));
        *v.entry[i] = int16_t((value + step - value * std::abs(step) / LIMIT) * 16 + std::min(lessons + 1, 15));
    };
#if defined(__AVX2__)
    // The first eight entries at once, where no two of them are the same, and the others one by one. The weights by
    // the lessons fit a byte each, the rates by them 24 bits, and a product below 2^24 has the same quotient in
    // floating point once its fraction is cut off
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
                                                      EARLY(14), char(full))),
            _mm256_or_si256(lessons, _mm256_set1_epi32(int(0x80808000))));
        const __m256i rate = _mm256_mullo_epi32(early, _mm256_setr_epi32(RATE(0), RATE(1), RATE(2), RATE(3), RATE(4),
                                                                         RATE(5), RATE(6), RATE(7)));
        const __m256i push = _mm256_set1_epi32(error * weight), half = _mm256_set1_epi64x(int64_t(1) << 33);
        const __m256i even = _mm256_add_epi64(_mm256_mul_epi32(rate, push), half);
        const __m256i odd = _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(rate, 32), push), half);
        const __m256i whole = _mm256_srai_epi32(_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA), 2);
        const __m256i step = _mm256_max_epi32(_mm256_min_epi32(whole, _mm256_set1_epi32(LIMIT)), _mm256_set1_epi32(-LIMIT));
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
            std::make_integer_sequence<int, 8>());
        for (int i = 8; i < v.count; ++i) teach(i);
        return;
    }
#endif
    for (int i = 0; i < v.count; ++i) teach(i);
}
constexpr int LEAST_ERROR = LESSON_LEAST * 4096 / 1000;

// The lesson of the static eval, by the change that the move of v made to it, seen from the side that moved. EvalLessonDeep
// of ideas-own: it weighs more the deeper the node that the move led to, or less
inline void teach_by_eval(const Voices& v, int change, int depth) {
    const int error = chance(std::clamp(change + LESSON_EVAL_OFFSET, -1000, 1000) * 65536 / LESSON_EVAL_UNIT)
                    - chance(odds_of(v.sum()));
    const int side = own_side(SPSAParams::get().eval_lesson_deep);
    const int share = 100 + side * std::min(depth, 10) * (side > 0 ? 10 : 6);
    if (std::abs(error) >= LEAST_ERROR) teach_voices(v, error, 64 * LESSON_EVAL / 100 * share / 100);
}

// What the node says of one move beside the moves' tables: an entry of each of its small tables
struct NodeVoices {
    int32_t* entry[5];
    int32_t* sixth;   // NodeState of ideas-own, none where it is off
    int sum() const {
        return *entry[0] + *entry[1] + *entry[2] + *entry[3] + *entry[4] + (sixth ? *sixth : 0);
    }
};

// What the lesson of a search weighs where so many plies were left, in 64ths
inline int lesson_weight(bool beat_alpha, int depth) {
    const int weight = 64 * (100 + LESSON_PLY * std::min(depth - 1, LESSON_PLY_MAX)) / 100;
    return beat_alpha ? weight * LESSON_SUCCESS / 100 : weight;
}

// The lesson of a search: whether the move of v beat alpha, searched where so many plies were left. The moves' tables take
// so many percent of it (other than 100 with a switch of ideas-own alone)
inline void teach_by_search(const Voices& v, const NodeVoices& node, bool beat_alpha, int depth, int percent) {
    const int error = (beat_alpha ? 4096 : 0) - chance(odds_of(v.sum()) + node.sum());
    const int node_step = error * 16 * LESSON_NODE / 1000;
    for (int32_t* entry : node.entry) *entry += node_step;
    if (node.sixth) *node.sixth += node_step;
    if (std::abs(error) >= LEAST_ERROR && percent > 0)
        teach_voices(v, error, lesson_weight(beat_alpha, depth) * percent / 100);
}

// The band of a move by how many were searched before it: the first four apart, then to the 6th, the 9th, the 15th, and
// all later ones together
inline int band_of(int moves_before) {
    static constexpr uint8_t BAND[16] = {0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7};
    return BAND[std::min(moves_before, 15)];
}

// A quiet move that worked where nobody teaches the tables (ideas-own): the lesson of a success, weighed as at that depth,
// in so many percent
inline void teach_success(SearchWorker* w, Stack* ss, const Position& pos, Move m, int depth, int percent) {
    know_places(w, ss, pos);
    Voices v;
    v.apart = rows_apart(ss);
    const int error = 4096 - chance(odds_of(find_voices(w, ss, pawn_row_of(w, pos), own_row_of(w, ss, pos, depth),
                                                        pos.piece_on(m.from()), m, v)));
    if (error >= LEAST_ERROR) teach_voices(v, error, lesson_weight(true, depth) * percent / 100);
}

inline Value eval_cached(const Position& pos) {
    // Known endgames are taken as they are: no cache, and no correction, whose
    // hashed keys would add position-dependent noise to the mating gradient
    Value known;
    if (known_endgame(pos, known)) return known;

    const Value eval = cached_evaluate(pos, false, g_stats.eval_cache_hits_main, g_stats.eval_cache_misses_main);
    return Value(eval + std::clamp(get_total_correction(pos), -200, 200) + root_lean(pos));
}

// The eval cache's value without the correction: the TT keeps the
// uncorrected eval, and every read adds the current correction
inline Value eval_cached_raw(const Position& pos) {
    return cached_evaluate(pos, false, g_stats.eval_cache_hits_main, g_stats.eval_cache_misses_main);
}

// The root's static eval, built as search_worker's prologue builds any node's (the cached evaluation plus the
// clamped correction, then the draw-clock damping, a known endgame as it is), written into the root's entry
static void set_root_eval(const Position& pos, Stack* root) {
    know_attacks(root, pos);
    root_eval_known = !pos.is_check();
    if (!root_eval_known) return;
    Value known;
    if (known_endgame(pos, known)) {
        root->static_eval = known;
        return;
    }
    const Value base = Value(eval_cached_raw(pos) + std::clamp(get_total_correction(pos), -200, 200) + root_lean(pos));
    root->static_eval = pos.halfmove_clock() > 0 ? Value(base * (200 - pos.halfmove_clock()) / 200) : base;
}

// Optimism: before each iteration the evals of the search are made to lean toward the side that the root's last score
// favours, or away from it, by less than 45 centipawns and by half of that at a score of 80. So the side that stands better
// avoids what levels the game out. Known from Stockfish, Reckless, PlentyChess, Stormphrax and Viridithas
static void lean_on_score(const Position& root, Value score) {
    const int side = own_side(SPSAParams::get().optimism), size = std::abs(int(score)), us = int(root.side_to_move());
    const int lean = size < VALUE_KNOWN_WIN ? side * 45 * int(score) / (size + 80) : 0;   // no score yet at first
    if (worker->lean[us] == lean) return;
    worker->lean[us] = lean;
    worker->lean[us ^ 1] = -lean;
    set_root_eval(root, &worker->stack[0]);   // the plies below compare their evals with it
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
    const int16_t* rows[10];
    const int16_t* by_squares;
    Bitboard lesser[6];
    Bitboard checks[6];
    Move hash_move;
};

// Two numbers for each type of piece: 0, and what a move loses that enters a square attacked by a lesser piece
static std::array<int, 12> LESSER_WORTH = [] {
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

// Whether a lesser piece of the other side attacks a piece of the side to move: a pawn any piece, a knight or bishop a rook
// or queen, a rook the queen. Seen from our own pieces, which are fewer to ask (ideas-engines, B: HighEval and RootEval)
static bool attacked_by_lesser(const Position& pos) {
    const Color us = pos.side_to_move(), them = Color(us ^ 1);
    const Bitboard occ = pos.pieces(), pieces = pos.pieces(us) & ~pos.pieces(us, PAWN) & ~pos.pieces(us, KING);
    if (pieces & pawn_attacks_bb(them, pos.pieces(them, PAWN))) return true;
    for (Bitboard b = pos.pieces(us, ROOK, QUEEN); b;) {
        const Square s = pop_lsb(b);
        if ((knight_attacks_bb(s) & pos.pieces(them, KNIGHT)) || (bishop_attacks_bb(s, occ) & pos.pieces(them, BISHOP)))
            return true;
    }
    for (Bitboard b = pos.pieces(us, QUEEN); b;)
        if (rook_attacks_bb(pop_lsb(b), occ) & pos.pieces(them, ROOK)) return true;
    return false;
}

// Whether a square is an outpost for us: on our fourth to sixth rank, held by a pawn of ours, and no pawn of the other side
// can ever attack it (ideas-engines, B: Outpost)
static bool is_outpost(const Position& pos, Color us, Square s) {
    const Color them = Color(us ^ 1);
    const Rank rank = relative_rank(us, s);
    if (rank < RANK_4 || rank > RANK_6 || !(pawn_attacks_bb(them, s) & pos.pieces(us, PAWN))) return false;
    const Bitboard file = file_bb(file_of(s)), beside = shift_e(file) | shift_w(file);
    const Bitboard ahead = us == WHITE ? BB_ALL << (8 * (rank_of(s) + 1)) : BB_ALL >> (8 * (8 - rank_of(s)));
    return !(beside & ahead & pos.pieces(them, PAWN));
}

// A trade of queens that wins less than a pawn and a half (ideas-engines, B: QueenTrade)
static bool even_queen_trade(const Position& pos, Move m) {
    return pos.piece_type_on(m.from()) == QUEEN && pos.piece_type_on(m.to()) == QUEEN && !pos.see_ge(m, Value(150));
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

// A value beyond a bound, drawn toward it, the more the shallower the node, as a cutoff of the move loop draws its own
// toward beta (ideas-own: QsCutHalf, NullDraw, ProbDraw and LowDraw). A sure win or loss stays as it is
inline Value drawn_toward(Value value, Value bound, int depth) {
    if (std::abs(int(value)) >= VALUE_KNOWN_WIN || std::abs(int(bound)) >= VALUE_KNOWN_WIN) return value;
    return Value((int(value) * depth + int(bound)) / (depth + 1));
}

// Quiescence search
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth) {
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
    // SmallOut of ideas-own: this one switch takes out eight small rules together that TEST 1014 found worth nothing, each
    // where it says so. Here the raw eval at the last ply, which other leaves correct
    if (depth < -4 && !pos.is_check()) {
        return own_on(SPSAParams::get().small_out) ? eval_cached(pos) : evaluate(pos, true);
    }

    if (stop.load(std::memory_order_relaxed)) {
        return VALUE_ZERO;
    }

    ++local_nodes;
    g_stats.qs_nodes++;

    if (pos.is_draw()) {
        Value draw_noise = (local_nodes & 2) - 1;
        const Value draw_value = VALUE_DRAW + draw_noise - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? params.contempt / 2 : -params.contempt / 2);
        // A draw returns its own value (contempt and noise) even at or below
        // alpha, so the bound its parent gets is the draw's, not alpha
        return draw_value;
    }

    // TT probe. An entry of depth 0 or more is at least as deep as qsearch.
    bool tt_found = false;
    TTEntry* tte = TT.probe(pos.table_key(), tt_found);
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
        // searched in its own stage at qsearch's first ply, and not deeper.
        // QsHashQuiet: at that ply a quiet move is taken as well if the bound
        // is not an upper one, and goes before the captures. Known from
        // Stormphrax (Ciekce), where other quiet moves may follow it
        const bool takes_quiet = own_on(SPSAParams::get().qs_hash_quiet) && depth == 0 && beta - alpha == 1
                              && (tt_entry.bound() & BOUND_LOWER);
        if (m && pos.legal(m)
            && (in_check || m.is_capture() || m.is_promotion() || takes_quiet)) {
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
    // HashNoCorr, as in the main search
    const bool uncorrected = own_on(SPSAParams::get().hash_no_corr) && tt_found && tt_entry.move() != MOVE_NONE;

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
            raw_eval = Value(raw_eval + (uncorrected ? 0 : whole_correction(pos, ss)) + root_lean(pos));
        } else {
            // Qsearch reads and fills the cache in the HCE's tactical mode
            raw_eval = cached_evaluate(pos, true, g_stats.eval_cache_hits_qs, g_stats.eval_cache_misses_qs);
            tt_eval_store = raw_eval;   // uncorrected
            const int correction = uncorrected ? 0 : whole_correction(pos, ss);
            raw_eval = Value(raw_eval + correction + root_lean(pos));
            corr_sample(correction);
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
            g_stats.qs_stand_pat_cutoffs++;
            // StandStores: a position that the hash table does not know leaves its static eval there without a bound, for its
            // next visit and for the order of the quiet moves above it. Known from Stockfish, where it keeps the eval alone
            // since Linmiao Xu (2026)
            if (!tt_found && own_on(SPSAParams::get().stand_stores))
                tte->save(pos.key(), tt_eval_store, false, BOUND_NONE, 0, MOVE_NONE, tt_eval_store, TT.generation());
            if (std::abs(int(eval)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN)
                return QS_STAND_PAT == 50 ? Value((int(eval) + int(beta)) / 2)   // as main rounds it
                                          : Value(int(beta) + (int(eval) - int(beta)) * QS_STAND_PAT / 100);
            return beta;
        }
        best_value = eval;
        if (eval > alpha) {
            alpha = eval;
        }
    }

    // Delta pruning: if best possible capture can't raise alpha, skip captures.
    // No capture can lift the node above eval + delta, which is the bound it
    // returns. SmallOut takes it out
    if (!in_check && !own_on(SPSAParams::get().small_out)) {
        Value delta = Value(QS_DELTA + int(QUEEN_VALUE));  // Assume best case: can capture a queen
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
    Move quiet_first = MOVE_NONE;   // QsHashQuiet
    if (in_check) {
        end = generate<MOVES_LEGAL>(pos, moves);
    } else {
        end = generate<MOVES_CAPTURES>(pos, moves);
        // The quiet move of QsHashQuiet joins them where the eval is not hopeless, and stands first as the hash move
        if (tt_move != MOVE_NONE && !tt_move.is_capture() && !tt_move.is_promotion() && eval + 240 > alpha)
            quiet_first = (end++)->move = tt_move;
    }

    int moves_searched = 0;

    // Captures by MVV-LVA, the TT move first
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
        // history
        static constexpr int pv[] = {100, 320, 330, 500, 900, 20000, 0};
        know_attacks(ss, pos);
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
        // all the same. RecapNull: after a pass there is nothing to recapture, while today a capture on h4, which is where the
        // sign for a pass points, counts as one
        if (!in_check && !it->move.is_promotion() && it->move != quiet_first && best_value > -VALUE_KNOWN_WIN
            && (it->move.to() != (ss - 1)->current_move.to()
                || (own_on(SPSAParams::get().recap_null) && (ss - 1)->current_move == MOVE_NULL))) {
            const PieceType victim = it->move.is_en_passant() ? PAWN : pos.piece_type_on(it->move.to());
            Value most = Value(eval + QS_TAKE_MARGIN + CAPTURE_FUT_VICTIM[victim]);
            // DoubtQs: less where the correction of the eval is unsure, asked for only where it can decide
            if (const int side = own_side(SPSAParams::get().doubt_qs);
                side && moves_searched < 2 && std::abs(int(most) - int(alpha)) <= DOUBT_MAX)
                most -= side * doubt_points(pos);
            // UnseenQs: less where the position has no hash entry
            most -= own_side(SPSAParams::get().unseen_qs) * (tt_found ? 0 : 30);
            // QsThree: three captures at the first ply, two below
            const int enough = depth == 0 && own_on(SPSAParams::get().qs_three) ? 3 : 2;
            if ((moves_searched >= enough || most <= alpha) && !CheckSquares(pos).gives_check(pos, it->move)) {
                if (moves_searched < enough) best_value = std::max(best_value, most);
                continue;
            }
        }

        note_move(worker, ss, in_check, it->move, pos.piece_on(it->move.from()));

        if (!pos.do_move(it->move)) {
            continue;   // refused, and the position is unchanged: nothing to undo
        }
        prefetch_eval_cache(pos.table_key());

        moves_searched++;

        Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);

        // A stopped search's value is not used
        if (stop.load(std::memory_order_relaxed)) {
            pos.undo_move(it->move);
            return VALUE_ZERO;
        }

        pos.undo_move(it->move);

        if (value >= beta) {
            g_stats.qs_cap_cutoffs++;
            // QsCutHalf: a cutoff says and stores the value halfway to beta, as a stand pat does. Known from Stockfish
            if (own_on(SPSAParams::get().qs_cut_half)) value = drawn_toward(value, beta, 1);
            // A cutoff proves a lower bound and names the move that proved
            // it: keep both, so the next visit cuts on the bound or tries that
            // move first.
            if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, tt_found, 0)) {
                tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0,
                          it->move, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
            } else TT.keep_move(tte, pos.key(), it->move);   // MoveStores
            return value;  // fail-soft
        }
        if (value > best_value) {
            best_value = value;
            if (value > alpha) alpha = value;
        }
    }

    // Quiet checks at qsearch's first two plies, outside check: after the
    // captures, a quiet move that gives check and loses nothing by exchange is
    // searched (the chessprogramming wiki's checks in quiescence). Its child is
    // in check and searches its evasions. The moves come straight from the enemy
    // king's square, so finding them costs little. The capture list's storage
    // is reused. SmallOut takes out those of the first ply. FarNoChecks: none where
    // the line is already three quarters as long as the iteration is deep, for the
    // far ends of the tree are many and hardly reach the root. PassNoChecks: none in
    // answer to a null move, which asks what could be taken
    const bool no_checks = (own_on(SPSAParams::get().far_no_checks) && 4 * ss->ply >= 3 * iter_depth)
                        || (own_on(SPSAParams::get().pass_no_checks) && (ss - 1)->current_move == MOVE_NULL);
    if (!in_check && ((depth == 0 && !own_on(SPSAParams::get().small_out)) || depth == -1) && !no_checks
        && !stop.load(std::memory_order_relaxed)) {
        end = gen_quiet_checks(pos, moves);
        for (ScoredMove* it = moves; it != end; ++it) {
            const Move m = it->move;
            if (m == quiet_first || !pos.legal(m, true) || !pos.see_ge(m, Value(-QS_CHECK_LOSS)))
                continue;
            note_move(worker, ss, false, m, pos.piece_on(m.from()));
            if (!pos.do_move(m)) {
                continue;   // refused, and the position is unchanged: nothing to undo
            }
            prefetch_eval_cache(pos.table_key());
            moves_searched++;
            Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);
            if (stop.load(std::memory_order_relaxed)) {
                pos.undo_move(m);
                return VALUE_ZERO;
            }
            pos.undo_move(m);
            if (value >= beta) {
                // QsCheckTeaches: a quiet check that cuts here teaches the tables of the quiet moves, which hear of such
                // checks in the main search alone. Half a lesson, since those that fail stay unheard
                if (own_on(SPSAParams::get().qs_check_teaches)) teach_success(worker, ss, pos, m, 1, 50);
                if (own_on(SPSAParams::get().qs_cut_half)) value = drawn_toward(value, beta, 1);
                if (TT.should_store(tte, tt_found, 0))
                    tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0, m, tt_eval_store,
                              TT.generation());
                else TT.keep_move(tte, pos.key(), m);   // MoveStores
                return value;  // fail-soft
            }
            if (value > best_value) {
                best_value = value;
                if (value > alpha) alpha = value;
            }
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
        tte->save(pos.key(), value_to_tt(best_value, ss->ply), false, BOUND_UPPER, 0,
                  MOVE_NONE, in_check ? Value(VALUE_INFINITE) : tt_eval_store, TT.generation());
    }

    return best_value;
}

// How restless a position is (ideas-own): how far the value that its last search left in its hash entry lies from the
// static eval there, in centipawns, or -1 where no entry says so. A ply changes much where the two lie far apart
inline int unrest_of(const TTEntry* entry) {
    if (!entry || entry->bound() == BOUND_NONE || entry->eval() == VALUE_INFINITE
        || std::abs(int(entry->value())) >= VALUE_KNOWN_WIN) return -1;
    return std::abs(int(entry->value()) - int(entry->eval()));
}

// How much a capture loses by exchange, as the number of the first of these bounds that it keeps (LoserOrder of ideas-own)
inline int loss_step(const Position& pos, Move m) {
    static constexpr int BOUNDS[] = {100, 200, 330, 500, 750, 1000};
    int step = 0;
    while (step < int(std::size(BOUNDS)) && !pos.see_ge(m, Value(-BOUNDS[step]))) ++step;
    return step;
}

// Whether a side has a piece that a lesser piece of the other side attacks (HangNull of ideas-own). Not in check
inline bool hangs(const Position& pos, Color us) {
    const Color them = Color(us ^ 1);
    const Bitboard big = pos.pieces(us, ROOK, QUEEN), queens = pos.pieces(us, QUEEN);
    if (pawn_attacks_bb(them, pos.pieces(them, PAWN)) & (pos.pieces(us, KNIGHT, BISHOP) | big)) return true;
    if (!big) return false;
    Bitboard minors = 0, rooks = 0;
    for (Bitboard b = pos.pieces(them, KNIGHT); b;) minors |= knight_attacks_bb(pop_lsb(b));
    for (Bitboard b = pos.pieces(them, BISHOP); b;) minors |= bishop_attacks_bb(pop_lsb(b), pos.pieces());
    if (minors & big) return true;
    if (queens)
        for (Bitboard b = pos.pieces(them, ROOK); b;) rooks |= rook_attacks_bb(pop_lsb(b), pos.pieces());
    return rooks & queens;
}

// Hindsight depth, the ply that a node gains or loses by what its parent did: a
// parent reduced 3 or more while the opponent is not worsening was likely
// reduced too far, so add a ply. Otherwise a high sum of both plies' evals takes
// one off, whether or not the parent was reduced, but not where it was searched
// deeper than its depth.
inline int hindsight(const Stack* parent, Depth depth, Value eval) {
    // Summed up without a jump, which the processor would guess wrong too often
    const bool deeper = (parent->reduction >= 3) & (eval <= -parent->static_eval);
    const bool shallower = (parent->reduction >= 0) & (depth >= 2) & (eval + parent->static_eval > HINDSIGHT_SUM);
    return int(deeper) - int(shallower & !deeper);
}

// Whether a lesser piece of the other side attacks a knight, a bishop, a rook or the queen of the side to move (RfpThreat of
// ideas-engines). Looked up from the cheapest attacker on, so most positions are answered by the pawns
inline bool under_lesser_attack(const Position& pos) {
    const Color us = pos.side_to_move(), them = Color(us ^ 1);
    const Bitboard queens = pos.pieces(us, QUEEN), heavy = queens | pos.pieces(us, ROOK), occ = pos.pieces();
    if (pawn_attacks_bb(them, pos.pieces(them, PAWN)) & (heavy | pos.pieces(us, KNIGHT, BISHOP))) return true;
    if (!heavy) return false;
    for (Bitboard b = pos.pieces(them, KNIGHT); b;)
        if (knight_attacks_bb(pop_lsb(b)) & heavy) return true;
    for (Bitboard b = pos.pieces(them, BISHOP); b;)
        if (bishop_attacks_bb(pop_lsb(b), occ) & heavy) return true;
    if (queens)
        for (Bitboard b = pos.pieces(them, ROOK); b;)
            if (rook_attacks_bb(pop_lsb(b), occ) & queens) return true;
    return false;
}

// Teaches the tables that the move m has failed at the node of ss in a search of that depth, the histories as one that was
// tried before the move that cut and the log odds as one that did not beat alpha (McutMalus of ideas-engines)
inline void charge_move(SearchWorker* w, const Position& pos, Stack* ss, Move m, int depth) {
    const Piece mover = pos.piece_on(m.from());
    const int penalty = std::clamp(PENALTY_PLY * depth - PENALTY_OFFSET, 0, PENALTY_MAX);
    if (m.is_capture()) {
        const PieceType victim = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
        teach_capture(w, ss, mover, m, victim, -(penalty * PENALTY_CAPTURE / 100));
    } else if (!m.is_promotion()) {
        const int step = -(penalty * PENALTY_MAIN / 100);
        teach_quiet(w, ss, pos.is_check(), mover, m, step, step * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100,
                    step * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
        Voices v;
        v.apart = rows_apart(ss);
        const int error = -chance(odds_of(find_voices(w, ss, pawn_row_of(w, pos), own_row_of(w, ss, pos, depth), mover, m, v)));
        if (error <= -LEAST_ERROR) teach_voices(v, error, lesson_weight(false, depth));
    }
}

// Main search function (internal worker)
[[maybe_unused]] static Value search_worker(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cut_node) {
    Value original_alpha = alpha;
    Move best_move_found = MOVE_NONE;
    const SPSAParams& sw = SPSAParams::get();   // the switches of ideas-engines, the first of them asked before sp stands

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

    // Quiescence search at depth 0
    if (depth <= 0) {
        return qsearch(pos, ss, alpha, beta, 0);
    }

    // The cutoffs two plies down and the null moves that cut one ply down are counted from this node's entry (the stack
    // has six entries to spare)
    (ss + 2)->cutoff_count = 0;
    (ss + 1)->null_cuts = 0;
    (ss + 1)->null_fails = (ss + 1)->rfp_cuts = 0;
    ss->best_gain = Stack::NO_GAIN;

    // Transposition table lookup. do_move and do_null_move already prefetched
    // this entry when they finished the key. A singular test searches the node
    // without one move and keeps an entry of its own, under a key that holds the
    // move left out. So its result serves the next test of that move, and the best
    // of the other moves comes first there. Stockfish had such an entry up to
    // version 8 (Joona Kiiski, 2009)
    const Move left_out = ss->excluded_move;
    const uint64_t node_key = left_out ? pos.table_key() ^ uint64_t(left_out.raw()) * 0x9E3779B97F4A7C15ULL : pos.table_key();
    bool found;
    g_stats.tt_probes++;
    TTEntry* tte = TT.probe(node_key, found);
    // One read of the slot, as in qsearch: the node uses this copy, checked
    // against the key again, and keeps tte only to store
    const TTEntry tt_entry = *tte;
    found = found && tt_entry.key32 == uint32_t(node_key >> 32);
    if (found) g_stats.tt_hits++;

    // A colliding entry's move may not fit here: check it in full
    Move tt_move = MOVE_NONE;
    if (found) {
        Move m = tt_entry.move();
        if (m && m.from() < SQUARE_NONE && m.to() < SQUARE_NONE && pos.legal(m)) {
            tt_move = m;
        }
    }
    Value tt_value = found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    // probe() ages depth() by a ply per search since the store, so stale
    // entries lose cutoff authority and replacement priority together.
    Depth tt_depth = found ? tt_entry.depth() : DEPTH_ZERO;
    // The bound as probed: the cutoff and the singular test read this, not the
    // slot, which the null move or ProbCut may have overwritten since
    const int tt_bound_probed = found ? int(tt_entry.bound()) : 0;
    // The hash table does not know the position (ideas-own). A singular test has no entry of its own at first, but its
    // position was searched all the same
    const bool unseen = !found && !left_out;
    // And how restless the node is by its own entry, in centipawns beyond the usual, 0 where no entry says so (ideas-own)
    const int node_unrest = found && !left_out ? unrest_of(&tt_entry) : -1;
    const int restless = node_unrest < 0 ? 0 : std::clamp(node_unrest - LMR_UNREST_USUAL, -40, 160);

    // ttPv: this position was a PV node when stored in TT
    bool ttPv = found && tt_entry.is_pv();

    // HashNoCorr: the eval gets no correction where the hash entry has a move, since a search of the position itself has
    // said more by then than the tables know of others like it. Known from Calvin (Dan Kelsey)
    const bool uncorrected = own_on(sw.hash_no_corr) && (tt_move != MOVE_NONE || left_out);

    // No hash cutoff near the 50-move draw: a bound proven with more clock left
    // does not transfer
    const bool bounds_hold = pos.halfmove_clock() < 88;
    // Whether the bound would end this node if the entry is deep enough
    const bool bound_cuts = !pv_node && bounds_hold
                         && (tt_bound_probed & (tt_value >= beta ? BOUND_LOWER : BOUND_UPPER));

    // Tunable search constants (SPSAParams, luminex.h). The move lambdas below use them too
    const SPSAParams& sp = SPSAParams::get();

    // The plies that a node of depth d loses for want of a hash move (below). IirFrom: from depth 3 on, or from depth 5, in
    // place of 4. IirTwo: two of them at an expected cut node from depth 8 on, where the first move should have been known
    const auto plies_unguided = [&](Depth d) -> int {
        if (pv_node || tt_move != MOVE_NONE || left_out || ss->re_search || d < 4 - own_side(sp.iir_from)) return 0;
        if (own_on(sp.iir_not_all) && !cut_node) return 0;
        return own_on(sp.iir_two) && cut_node && d >= 8 ? 2 : 1;
    };

    // The entry is asked for the depth that the node would really be searched at,
    // after the ply of the hindsight rule and the one that it loses for want of a
    // hash move (both below). Else a node that lost a ply never cut on the entry
    // it had stored itself when it was asked again at the same depth. The two
    // matter to an entry of the node's depth or up to two plies less
    Depth asked = depth;
    if (bound_cuts && !left_out && tt_depth <= depth && tt_depth >= depth - (own_on(sp.iir_two) ? 3 : 2)) {
        if (ss->ply >= 1 && !pos.is_check() && tt_entry.eval() != VALUE_INFINITE) {
            // The eval as the node will have it, neither corrected nor damped in a known endgame
            Value own_eval;
            if (!known_endgame(pos, own_eval))
                own_eval = Value((tt_entry.eval() + (uncorrected ? 0 : whole_correction(pos, ss)) + root_lean(pos))
                                 * (200 - pos.halfmove_clock()) / 200);
            asked += hindsight(ss - 1, depth, own_eval);
            // AskGain: and after the ply that a record gain of the static eval gives back (below too), and always after the
            // one that RecordLoss takes off
            if (const Stack* const parent = ss - 1;
                (own_on(sp.ask_gain) || own_on(sp.record_loss)) && parent->reduction >= 1 && !parent->excluded_move
                && parent->forced_ply_count == 0 && parent->best_gain != Stack::NO_GAIN) {
                const int gain = -(int(own_eval) + int(parent->static_eval));
                if (own_on(sp.ask_gain) && gain > parent->best_gain) asked++;
                if (own_on(sp.record_loss) && gain < parent->best_gain - 200 && depth >= 2) asked--;
            }
        }
        asked -= plies_unguided(asked);
    }
    // Who asks decides how deep the answer has to be (KeepSing, KeepNull, KeepProb, KeepLook, KeepSecond, KeepDeep, KeepFar,
    // ours): a question that only helps another search may take one that is a ply short, or none but one a ply deeper. Whether
    // this is the first search of a reduced move is noted here, since the hindsight rule reads the reduction once
    const bool after_pass = (ss - 1)->current_move == MOVE_NULL, in_look = !after_pass && (ss - 1)->reduction >= 1;
    if (bound_cuts) {
        asked -= own_side(sp.keep_sing) * int(bool(left_out)) + own_side(sp.keep_null) * int(after_pass)
               + own_side(sp.keep_prob) * int(ss->by_probcut) + own_side(sp.keep_look) * int(in_look)
               + own_side(sp.keep_second) * int(ss->re_search) + own_side(sp.keep_deep) * int(depth >= 9)
               + own_side(sp.keep_far) * int(std::abs(int(tt_value) - int(beta)) >= 150);
    }

    // HashBand: a lower bound that beats beta by 65 or less has to be a ply deeper to end the node, since a deeper search
    // turns such a verdict the soonest. The band is Caissa's (Michal Witanowski), in our units
    const bool in_band = own_on(sw.hash_band) && !left_out && tt_value >= beta && tt_value <= beta + 65;
    // HashLabel: up to depth 4 a bound does not end a node that is expected to do the opposite, for near the leaves the
    // search itself costs little and may tell why. Known from Stockfish, and from Reckless and Astra to depth 5
    const bool off_label = own_on(sw.hash_label) && !left_out && depth <= 4 && cut_node != (tt_value >= beta);

    if (bound_cuts && tt_depth >= asked + int(in_band) && !off_label) {
        // HashCutMalus: the quiet move that led here, if it was among the first three that its node searched, pays in the
        // reply tables of the reductions as one that failed before a cutoff at this depth. A cutoff by the hash table says
        // as much against it as one by a search. Known from Stockfish, Obsidian (Gabriele Lombardo), Alexandria and Astra
        const Move led_here = (ss - 1)->current_move;
        if (own_on(sw.hash_cut_malus) && tt_value >= beta && !left_out && !ss->revisit && (ss - 1)->moved_piece != NO_PIECE
            && (ss - 1)->move_count <= 3 && !led_here.is_capture() && !led_here.is_promotion()) {
            const int step = -(std::clamp(PENALTY_PLY * depth - PENALTY_OFFSET, 0, PENALTY_MAX) * PENALTY_MAIN / 100);
            teach_quiet(worker, ss - 1, (ss - 1)->forced_ply_count > 0, (ss - 1)->moved_piece, led_here, 0,
                        step * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100, step * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
        }
        g_stats.tt_cutoffs++;
        // A quiet hash move that cuts here learns as one that cuts in the move loop does, at rates of its own (they
        // are Stockfish's too), the reply tables a seventh as much as the main one. The tables that order the quiet
        // moves hear of it as of a search that beat alpha, since a move that is not searched any more tells them
        // nothing else (Lucas Braesch in Stockfish, 2013). Not in a singular test
        if (tt_value >= beta && tt_move && !tt_move.is_capture() && !tt_move.is_promotion() && !left_out) {
            know_attacks(ss, pos);
            know_places(worker, ss, pos);
            const Piece mover = pos.piece_on(tt_move.from());
            // HashCutEarly: it teaches only after one of the first three moves of the parent, for behind the later ones a
            // cutoff is what everyone expects. Known from Reckless (Arseniy Surkov)
            const bool expected = own_on(sw.hash_cut_early) && (ss - 1)->move_count >= 4;
            const int bonus = expected ? 0 : std::min(HASH_CUT_BONUS * depth, HISTORY_MAX);
            const int reply_bonus = bonus / HASH_CUT_REPLY * REPLY_STEP / 100;
            teach_quiet(worker, ss, pos.is_check(), mover, tt_move, bonus, reply_bonus, reply_bonus);
            if (!own_on(sw.ko_hash_teaches) && !(own_on(sw.hash_teach_deep) && depth < 3)) {
                Voices v;
                v.apart = rows_apart(ss);
                const int error = 4096 - chance(odds_of(find_voices(worker, ss, pawn_row_of(worker, pos),
                                                                    own_row_of(worker, ss, pos, depth), mover, tt_move, v)));
                if (error >= LEAST_ERROR && !expected) teach_voices(v, error, lesson_weight(true, depth));
            }
        }
        return tt_value;
    }

    // TT hit but not deep enough for cutoff
    if (found && tt_depth < depth) {
        g_stats.tt_hit_but_shallow++;
    }

    // MisfitPly: an entry as deep as the node that cannot end it, since its bound tells nothing for this window, marks a
    // position that searches have not settled. Up to depth 6 such a node goes a ply deeper, or a ply less deep. Known from
    // Calvin (Dan Kelsey). Not beyond twice the iteration's depth in plies, so no line grows without end
    if (const int side = own_side(sw.misfit_ply);
        side != 0 && !pv_node && !left_out && bounds_hold && tt_bound_probed != 0 && !bound_cuts && tt_depth >= depth
        && depth <= 6 && depth + side >= 1 && (cut_node || tt_value <= alpha) && ss->ply < 2 * iter_depth)
        depth += side;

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
    int unsaid = 0;       // and what it would have added where HashNoCorr leaves it out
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
            correction = whole_correction(pos, ss);
            if (uncorrected) unsaid = std::exchange(correction, 0);
            base_eval = Value(tt_store_eval + correction + root_lean(pos));
        }
        // Draw-clock damping: decisive evals count for less as the 50-move
        // draw nears. Caches and the TT keep the undamped value.
        eval = known_eg ? base_eval : Value(base_eval * (200 - pos.halfmove_clock()) / 200);
    }
    // The eval as the tables of corrections see it, which learn from what they missed, whether they were heard or not
    const Value told_eval = Value(eval + unsaid * (200 - pos.halfmove_clock()) / 200);
    // EvalStores: a position that the hash table does not know leaves its static eval there at once, since a node that ends
    // by the null move or by razoring would leave nothing. Known from Stockfish, Obsidian (Gabriele Lombardo), Berserk (Jay
    // Honnold) and many others
    if (own_on(sw.eval_stores) && !found && !left_out && !pos.is_check())
        tte->save(pos.key(), tt_store_eval, false, BOUND_NONE, 0, MOVE_NONE, tt_store_eval, TT.generation());
    // What reverse futility and razoring read: the static eval, or the hash
    // value where its bound says more. So a position that a search found lost is
    // not taken for a good one by its static eval at the next visit. Known from
    // Stockfish (Marco Costalba, 2010)
    Value refined_eval = eval;
    if (!pos.is_check() && (tt_bound_probed & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER))
        && hash_value_stands(pos, tt_entry.value()))
        refined_eval = tt_value;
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
    // a visit. The rule is Stockfish's (Guenther Demetz, 2020). EvalTeachLow: from depth 6 on only at a position without a
    // hash entry, since a search says more there than the eval, as in Reckless (Arseniy Surkov)
    if (!pos.is_check() && ss->ply >= 1 - root_reach && !ss->excluded_move && !ss->revisit
        && (ss - 1)->forced_ply_count == 0
        && !(own_on(SPSAParams::get().eval_teach_low) && depth >= 6 && found)) {
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        const int change = -(int(eval) + int((ss - 1)->static_eval));
        if ((ss - 1)->voices.speaks) teach_by_eval((ss - 1)->voices, change, depth);
        if (prev_move != MOVE_NONE && prev_pc != NO_PIECE && !prev_move.is_capture() && !prev_move.is_promotion())
            history_step(main_history(worker, ss - 1, prev_pc, prev_move),
                         (EVAL_CHANGE_CP * std::clamp(change, EVAL_CHANGE_MIN, EVAL_CHANGE_MAX) + EVAL_CHANGE_OFFSET)
                         * EVAL_CHANGE_WEIGHT / 1024);
    }

    // Forcing line tracking: a run of checks extends as a whole (below), which
    // single check extensions miss.
    ss->forced_ply_count = 0;

    if (pos.is_check()) {
        // Counted over the checked side's nodes: the parent is the checking
        // side's, rarely in check itself
        ss->forced_ply_count = ss->ply >= 2 ? (ss - 2)->forced_ply_count + 1 : 1;
    }

    // The plies that the parent took off the move that led here, kept for ParentGap since the rule below takes them away
    const int parent_reduction = (ss - 1)->reduction;

    // Hindsight depth, from ply 1: the rule reads only the parent
    if (!pv_node && ss->ply >= 1 && !pos.is_check()) {
        // A reduced move that changes the static eval more in its side's favour than every reduced move before it gets
        // a ply back (AnvilFx in Stockfish, 2026). The first one sets the mark, and those of a singular test set none
        const int gain = -(int(eval) + int((ss - 1)->static_eval));
        if ((ss - 1)->reduction >= 1 && gain > (ss - 1)->best_gain && !(ss - 1)->excluded_move
            && (ss - 1)->forced_ply_count == 0) {
            if ((ss - 1)->best_gain != Stack::NO_GAIN && !own_on(sp.ko_record_gain)) depth++;
            (ss - 1)->best_gain = gain;
        } else if (own_on(sp.record_loss) && depth >= 2 && (ss - 1)->reduction >= 1 && !(ss - 1)->excluded_move
                   && (ss - 1)->forced_ply_count == 0 && (ss - 1)->best_gain != Stack::NO_GAIN
                   && gain < (ss - 1)->best_gain - 200)
            // RecordLoss: and one that leaves its side far worse than the best of them so far loses a ply
            depth--;
        // HindOnce: not in a singular test or in a null move's verification, which run at this same stack entry for a node
        // that may have lost its ply already. The reset below spares them the ply given back, not the one taken off
        if (!(own_on(sp.hind_once) && (left_out || ss->revisit))) depth += hindsight(ss - 1, depth, eval);
        // Read once: the null-move and singular verification searches run at
        // this same stack entry and would apply the parent's reduction again
        (ss - 1)->reduction = 0;
    }

    // Internal iterative reduction without a TT move, from depth 4. Not in the
    // zero-window re-search after a reduced fail-high: that child lacks a hash
    // move only because its reduced search failed low and stored none. Nor in a
    // singular test: the node has a hash move, the one left out
    if (const int plies = plies_unguided(depth)) {
        depth -= plies;
        g_stats.iir_reductions++;
    }

    const bool queens_on = pos.pieces(WHITE, QUEEN) && pos.pieces(BLACK, QUEEN);
    // RfpCurve: the margin of reverse futility bends with the depth and stands as today at depth 4, up to 12 smaller before
    // it and 96 larger at depth 8, or the other way round. Stormphrax (Ciekce) has a part by the square of the depth.
    // RfpGain: it is smaller by an eighth of what the eval has gained over two plies, up to 25, and larger by what it has
    // lost, or the other way round. Known from Reckless (Arseniy Surkov). RfpRaised: a quarter of the correction is added to
    // it, so an eval that owes its height to the correction is trusted less, or more. Known from Triumviratus (Francesco
    // Torsello)
    const int gained = !pos.is_check() && ss->ply >= 2 - root_reach ? int(eval) - int((ss - 2)->static_eval) : 0;
    const int rfp_bend = own_side(sw.rfp_curve) * 3 * depth * (depth - 4)
                       - own_side(sw.rfp_gain) * std::clamp(gained / 8, -25, 25)
                       + own_side(sw.rfp_raised) * (refined_eval == eval ? correction / 4 : 0);
    // An ending: 12 men or fewer, kings and pawns counted
    const bool ending = popcount(pos.pieces()) <= 12;
    // How unsure the correction of the eval is (doubt_points), worked out at the first question. For ideas-own alone
    constexpr int NOT_ASKED = -1000;
    int doubt_known = NOT_ASKED;
    const auto doubt = [&]() -> int {
        if (doubt_known == NOT_ASKED) doubt_known = pos.is_check() || known_eg ? 0 : doubt_points(pos);
        return doubt_known;
    };

    // Reverse futility pruning. With both queens on the margin is queens_rfp
    // tighter, and in an ending 30 tighter. A position without a hash entry has
    // not said yet that its eval is not enough, so there it is tighter by the
    // depth (Michael Chaly in Stockfish, 2023). Two parts are ours: it is tighter
    // at the last ply where the node is expected to cut, and the more so the less
    // sure the correction of the eval is. It never falls below 0, so a node cuts
    // only with its eval at beta or above. Not in a singular verification: ProbCut
    // and the null move skip it too, since pruning there shortcuts the measurement
    // it exists to make. QuietNoRfp: none where the hash move is quiet, since then a
    // move is known that the eval does not show (known from Stockfish)
    const bool quiet_hash = tt_move && !tt_move.is_capture() && !tt_move.is_promotion();
    if (!pv_node && !pos.is_check() && depth <= 11 && !ss->excluded_move && !(own_on(sp.quiet_no_rfp) && quiet_hash)) {
        // BareEntry: an entry that this rule has left with nothing but the static eval (below) counts as none. Else a node
        // that it cut at its first visit has a wider margin at the next one, though no search has said anything since
        const bool only_eval = own_on(sp.bare_entry) && tt_bound_probed == 0;
        int rev_margin = sp.rev_fut_coeff * depth
                       + ((ss->improving | opponent_worsening) ? 0 : sp.rfp_not_improving) + rfp_bend
                       + (queens_on ? sp.queens_rfp : 0) + (ending ? -REVERSE_FUT_ENDING : 0)
                       - ((found && !only_eval) || own_on(sp.ko_rfp_unseen) ? 0 : RFP_UNSEEN * depth)
                       - (depth == 1 && cut_node && !own_on(sp.ko_rfp_last_cut) ? RFP_LAST_CUT : 0)
                       // RfpCutTwo: the same at the last ply but one
                       - (depth == 2 && cut_node && own_on(sp.rfp_cut_two) ? RFP_LAST_CUT : 0);
        // UnrestRfp: wider where the node's last search moved its eval far. RfpBeside: tighter for each node that this very
        // rule has cut beside this one, under the same parent
        rev_margin += own_side(sp.unrest_rfp) * restless / 4 - own_side(sp.rfp_beside) * 6 * std::min(ss->rfp_cuts, 5);
        // RfpLate: tighter the later the opponent's move stood among his own, since a late move is seldom his best. RfpTake:
        // wider right after he took something
        const int his_place = std::min((ss - 1)->move_count, 12);
        rev_margin += own_side(sp.rfp_late) * (his_place > 0 ? 6 - 2 * his_place : 0)
                    + own_side(sp.rfp_take) * ((ss - 1)->current_move.is_capture() ? 20 : 0);
        // TrialRfp: tighter right after a pass, whose answer only asks whether the pass holds, or wider
        rev_margin -= own_side(sp.trial_rfp) * ((ss - 1)->current_move == MOVE_NULL ? 20 : 0);
        const auto cuts = [&](int margin) { return refined_eval - std::max(0, margin) >= beta; };
        // The doubt is asked for only where it can decide, and it says nothing where the hash value stands for the eval
        if (refined_eval == eval && !known_eg && cuts(rev_margin - DOUBT_MAX) && !own_on(sp.ko_doubt_rfp))
            rev_margin -= std::clamp((correction_doubt(pos) - DOUBT_USUAL) * DOUBT_WEIGHT, DOUBT_MIN, DOUBT_MAX);
        // RfpRecord: the margin is wider the better the record of the move that led here is, by up to 60, or tighter, since a
        // move that often works may have done something that the eval does not show. Known from Integral
        if (const int side = own_side(sw.rfp_record); side != 0 && (ss - 1)->moved_piece != NO_PIECE && cuts(rev_margin - 60)) {
            const Move led_here = (ss - 1)->current_move;
            const Piece mover = (ss - 1)->moved_piece;
            const PieceType victim = led_here.is_en_passant() ? PAWN : pos.captured_type();
            int record = 0;
            if (!led_here.is_capture()) {
                const QuietRows rows(worker, ss - 1, piece_color(mover));
                const QuietHistory quiet = quiet_history(rows, piece_kind(mover), led_here);
                record = quiet.main + quiet.one_ply + quiet.two_ply;
            } else if (victim != PT_NONE)
                record = capture_points(worker, ss - 1, mover, led_here, victim);
            rev_margin += side * std::clamp(record / 400, -60, 60);
        }
        // RfpThreat: the margin is 50 wider where a lesser piece attacks one of ours, or 50 tighter, looked at only where that
        // can decide. Halogen (Kieren Pearson) widens it so, Caissa and Viridithas give up a part for improving there
        if (const int side = own_side(sw.rfp_threat);
            side != 0 && cuts(rev_margin + std::min(0, side * 50)) && under_lesser_attack(pos))
            rev_margin += side * 50;
        // RfpHashMove: the eval does not speak for a node whose hash move is quiet and has a poor record in the histories.
        // Known from Berserk (Jay Honnold). Stockfish, Viridithas and Alexandria let no node with a quiet hash move go so
        const auto poor_hash_move = [&]() -> bool {
            if (!own_on(sw.rfp_hash_move) || !tt_move || tt_move.is_capture() || tt_move.is_promotion()) return false;
            know_attacks(ss, pos);
            know_places(worker, ss, pos);
            const QuietRows rows(worker, ss, pos.side_to_move());
            const QuietHistory record = quiet_history(rows, pos.piece_type_on(tt_move.from()), tt_move);
            return record.main + record.one_ply + record.two_ply < 8000;
        };
        if (cuts(rev_margin) && !poor_hash_move()) {
            g_stats.rev_futility_prunes++;
            ss->rfp_cuts++;   // RfpBeside
            // The static eval stays in the hash table where the node had no entry,
            // for its next visit and for the order of the quiet moves above it.
            // Stockfish keeps the eval of every such node (Marco Costalba, 2010)
            if (!found)
                tte->save(pos.key(), tt_store_eval, false, BOUND_NONE, 0, MOVE_NONE, tt_store_eval, TT.generation());
            return refined_eval;
        }
    }

    // RfpInCheck: a node in check has no static eval, but the lower bound of its hash entry may stand for it here, however
    // shallow it is, with a margin of 40 more. Known from PlentyChess (Yoshie2000)
    if (own_on(sw.rfp_in_check) && pos.is_check() && !pv_node && !left_out && depth <= 11 && bounds_hold
        && (tt_bound_probed & BOUND_LOWER) && std::abs(int(tt_value)) < VALUE_KNOWN_WIN
        && tt_value - sp.rev_fut_coeff * depth - 40 >= beta)
        return tt_value;

    // RazorReach: razoring goes on from depth 4 to depth 7, its margin in a straight line of 320 a ply, or it ends at depth 2
    // already (below). Viridithas (Cosmo Bobak) and Stockfish razor in a straight line at every depth
    if (own_on(sw.razor_reach) && !pv_node && !pos.is_check() && depth >= 5 && depth <= 7 && !ss->excluded_move
        && std::abs(int(alpha)) < VALUE_KNOWN_WIN
        && refined_eval + sp.razor_base + 16 * sp.razor_coeff + 320 * (depth - 4) < alpha) {
        const Value below = qsearch(pos, ss, alpha - 1, alpha, 0);
        if (below < alpha) {
            g_stats.razoring_prunes++;
            return below;
        }
    }

    // Razoring: at low depths, if eval is far below alpha, try qsearch to confirm
    if (!pv_node && !pos.is_check() && depth <= (own_side(sw.razor_reach) < 0 ? 2 : 4)) {
        Value razor_margin = sp.razor_base + depth * depth * sp.razor_coeff;
        // UnsureRazor: a position that the search knows little of is asked sooner, for the captures search answers there
        if (const int side = own_side(sp.unsure_razor)) razor_margin -= side * (2 * doubt() + (unseen ? 40 : 0));
        if (refined_eval + razor_margin < alpha) {
            // RazorSure: the captures search answers for the node whatever it says, and not only where it agrees. Known from
            // Stockfish, Reckless, Astra (Semih Oezalp) and Hobbes (Dan Kelsey)
            if (own_on(sw.razor_sure) && !left_out) return qsearch(pos, ss, alpha, beta, 0);
            // qsearch fail-high against the (alpha-1, alpha) window returns
            // exactly alpha, which is an upper bound, not a confirmed fail-low
            Value qsearch_value = qsearch(pos, ss, alpha - 1, alpha, 0);
            if (qsearch_value < alpha) {
                g_stats.razoring_prunes++;
                return qsearch_value;  // Confirmed losing, prune
            }
            // RazorTrim: the captures bring the node back to alpha, but it is still a poor one, so at depths 2 and 3 it goes
            // on a ply less deep. Known from Halogen (Kieren Pearson)
            if (own_on(sw.razor_trim) && (depth == 2 || depth == 3)) depth--;
        }
    }

    // A small ProbCut from the hash entry alone: a lower bound far above beta ends the
    // node though the entry is up to four plies short. In check too, where Stockfish
    // had it first (Michael Chaly, 2021, and at every node Shawn Xu, 2024). It stands
    // after the null move and ProbCut, where it is asked for below. SmallFirst: here,
    // before the two, which cost a search
    // SmallPcSlope: how far above rises by 22 a ply of depth up to depth 14 and is as today at depth 8, or falls so. In Hobbes
    // (Dan Kelsey) it rises with the depth. SmallPcGap: it rises by 60 for each ply that the entry is short and is as today
    // at two, or falls so. Known from Triumviratus (Francesco Torsello) and Cinder (Bruno Dutra)
    const Value far_above = Value(beta + HASH_FAR_ABOVE + own_side(sw.small_pc_slope) * 22 * (std::min(depth, 14) - 8)
                                  + own_side(sw.small_pc_gap) * 60 * (std::clamp(depth - tt_depth, 0, 4) - 2));
    const bool small_probcut = !pv_node && bounds_hold && !left_out && (tt_bound_probed & BOUND_LOWER)
                            && tt_depth >= depth - 4 && tt_value >= far_above && std::abs(int(beta)) < VALUE_KNOWN_WIN
                            && std::abs(int(tt_value)) < VALUE_KNOWN_WIN;
    if (small_probcut && own_on(sp.small_first)) return far_above;

    // From here on the node may make a move that its child teaches (ThreatMain), and read the rows of ideas-own
    know_attacks(ss, pos);
    know_places(worker, ss, pos);

    // Null move pruning, at expected cut nodes alone, as in Stockfish (Shahin M.
    // Shahin, 2024). No second null in a row, and none inside a verification
    // search's ply window. The side to move needs a piece of its own: with only
    // king and pawns, passing is the move zugzwang forbids. piece_count (both
    // sides' pieces) still sizes R and the verification. Null moves that have cut
    // beside this node, under the same parent, lower its bar, as in Stockfish (2026).
    int piece_count = popcount(pos.pieces()) - popcount(pos.pieces(PAWN)) - 2;
    // NullSlope: the bar falls by 10 a ply from 40 more at depth 2 to 40 less at depth 10, or rises so. Stormphrax (Ciekce),
    // Stockfish and Reckless lower theirs with the depth. NullReplies: it is 20 lower where fewer than two of the nodes a ply
    // below have cut lately, since the opponent finds no answers there, or 20 higher. Known from Caissa (Michal Witanowski)
    // and Reckless. NullPv: it is 70 higher where the hash entry came from the PV, as in Reckless (Arseniy Surkov), or 70
    // lower. NullMen: it is 3 higher for each man less than twenty on the board, up to 30, and lower for each one more, or the
    // other way round, since a pass proves less the fewer pieces there are to answer with. Triumviratus (Francesco Torsello)
    // tells its bar apart by four bands of men. They may take it below beta
    const int null_lean = own_side(sw.null_slope) * std::clamp((6 - depth) * 10, -40, 40)
                        - own_side(sw.null_replies) * ((ss + 1)->cutoff_count < 2 ? 20 : 0)
                        + own_side(sw.null_pv) * (ttPv ? 70 : 0)
                        + own_side(sw.null_men) * std::clamp((20 - popcount(pos.pieces())) * 3, -30, 30);
    const Color stm = pos.side_to_move();
    int own_pieces = popcount(pos.pieces(stm)) - popcount(pos.pieces(stm, PAWN)) - 1;
    int null_bar = std::max(0, (depth <= sp.nmp_shallow_depth ? sp.nmp_shallow_margin : 0)
                               - (own_on(sw.ko_null_cuts) ? 0 : NULL_CUT_BAR * ss->null_cuts));
    // DoubtNull and UnseenNull: the bar is lower where the eval is unsure and where the position was never searched, since a
    // pass asks the search and not the eval. It may fall below beta
    if (const int side = own_side(sp.doubt_null)) null_bar -= side * doubt();
    null_bar -= own_side(sp.unseen_null) * (unseen ? 25 : 0);
    // NullFails: higher for each null move that did not cut beside this node, since the opponent has a threat there.
    // UnrestNull: higher where the node's last search moved its eval far, for such a node hides something, and the pass is
    // answered by the captures search alone up to depth 12 or so, where its reduction takes the whole depth
    null_bar += own_side(sp.null_fails) * 20 * std::min(ss->null_fails, 4) + own_side(sp.unrest_null) * restless / 3;
    // HangNull: higher where a lesser piece attacks one of ours, which a pass would leave there
    if (const int side = own_side(sp.hang_null); side && cut_node && !pos.is_check() && hangs(pos, stm)) null_bar += side * 30;
    bool null_move_ok = cut_node && !pos.is_check() && depth >= 2 && own_pieces >= 1 &&
                          eval >= beta + null_bar + null_lean &&
                          !ss->excluded_move &&
                          (ss - 1)->current_move != MOVE_NULL &&
                          ss->ply >= worker->nmp_disabled_ply;
    // NullHashGate: no pass where the hash entry says that the node stays below beta. Known from Stormphrax, Halogen,
    // Viridithas, Hobbes and Tarnished. NullNoSing: none where the singular test below will run, for its multi-cut ends the
    // node as well and with a better proof. Known from Reckless (Arseniy Surkov)
    if ((own_on(sw.null_hash_gate) && (tt_bound_probed & BOUND_UPPER) && tt_value < beta)
        || (own_on(sw.null_no_sing) && tt_move && depth >= 5 && tt_depth >= depth - 4 && (tt_bound_probed & BOUND_LOWER)
            && std::abs(int(tt_value)) < VALUE_KNOWN_WIN))
        null_move_ok = false;

    if (null_move_ok) {
        // The child reads this ply as its (ss-1): MOVE_NULL bans a second null,
        // a pass has no replies to learn or to read and no place among the moves,
        // and no LMR reduction was applied to reach it.
        ss->current_move = MOVE_NULL;
        ss->moved_piece = NO_PIECE;
        ss->replies = &no_replies;
        ss->squares_row = nullptr;
        ss->voices.speaks = false;
        ss->move_count = 0;
        ss->record = 0;
        ss->first_guess = false;
        ss->reduction = 0;
        pos.do_null_move();

        int margin = std::max(int(eval) - int(beta), 0);
        int R = sp.nmp_base + depth * 100 / sp.nmp_depth_div + std::min(margin / sp.nmp_eval_div, 3);

        if (piece_count < 4) R -= 1;

        // The child may have no depth left. Then it is a quiescence search, as in
        // Stockfish
        R = std::max(2, std::min(R, int(depth)));
        // Two switches let a pass from depth 4 on go a ply deeper. They come after the cap, for up to depth 12 it leaves the
        // pass nothing but the captures search, and there a ply more or less of the reduction would change nothing, but this
        // makes a search of it. NullBlind: where the hash table knows no bound of the position, or where it knows one, which
        // is the side that Alexandria (Zuppa, CJ and others) takes. NullBetter: where the side to move does not stand better
        // than two plies before, as in Caissa (Michal Witanowski) and Reckless, or where it does
        const int blind = own_side(sw.null_blind), better = own_side(sw.null_better);
        if (depth >= 4)
            R = std::max(1, R - int(blind != 0 && (tt_bound_probed == 0) == (blind > 0))
                              - int(better != 0 && ss->improving == (better < 0)));
        Value null_value = -search_worker(pos, ss + 1, -beta, -beta + 1, depth - R, false);
        pos.undo_null_move();

        if (null_value >= beta && own_on(sw.null_shallow) && depth >= 10) {
            // NullShallow: from depth 10 on the pass proves nothing by itself. The node goes on with all its other rules and
            // its moves, five plies less deep, and nothing is searched twice. Known from Caissa (Michal Witanowski)
            depth -= 5;
        } else if (null_value >= beta) {
            // Distrust mate and table-win scores from null move
            if (null_value >= VALUE_TB_WIN_IN_MAX_PLY) null_value = beta;
            // NullDraw: the value of a pass is drawn toward beta, as a cutoff of the move loop draws its own
            if (own_on(sp.null_draw)) null_value = drawn_toward(null_value, beta, depth);

            // Verification: same position, nulls banned for the first
            // 3/4 of the remaining depth. High depth always verifies, and low
            // piece counts verify early (zugzwang-prone endgames).
            if (depth >= 14 || (piece_count < 4 && depth >= 6)) {
                // VerifyReal: with few pieces at least a third of the depth. The reduction leaves nothing of it up to depth
                // 10, and then the verification is a captures search that stands pat on the very eval it is to check
                const Depth verify_depth = own_on(sp.verify_real) && piece_count < 4 ? std::max(depth - R, depth / 3)
                                                                                     : depth - R;
                int saved_disable_ply = worker->nmp_disabled_ply;
                worker->nmp_disabled_ply = ss->ply + 3 * verify_depth / 4;
                ss->revisit = true;
                Value verify = search_worker(pos, ss, beta - 1, beta, verify_depth, false);
                ss->revisit = false;
                worker->nmp_disabled_ply = saved_disable_ply;
                if (verify >= beta) {
                    g_stats.null_move_prunes++;
                    ss->null_cuts++;
                    return null_value;
                }
            } else {
                g_stats.null_move_prunes++;
                ss->null_cuts++;
                return null_value;
            }
        }
        ss->null_fails++;   // NullFails
    }

    // TakeDefended: what the capture history below asks of the board
    ss->guarded = own_on(sp.take_defended) ? squares_attacked(pos, Color(stm ^ 1)) : 0;

    // ProbCut. Not in excluded nodes: pruning would shortcut the singular
    // verification's measurement. With both queens on the bar is queens_pc
    // higher. PcFrom: from depth 3 on, as in Stockfish, Viridithas and Astra, or from depth 5, as in Obsidian and Caissa.
    // QuietNoPc: none where the hash move is quiet, for then no capture was
    // the best move so far (Shahin M. Shahin in Reckless, 2025)
    if (!pv_node && depth >= 4 - own_side(sw.pc_from) && !pos.is_check() && ss->ply >= 1 && !ss->excluded_move
        && !(own_on(sp.quiet_no_pc) && quiet_hash)) {
        Value rbeta = std::min(beta + sp.probcut_margin + (queens_on ? sp.queens_pc : 0), VALUE_INFINITE - 200);
        // DoubtProb and UnseenProb: the bar is lower where the eval is unsure and where the position was never searched
        if (const int side = own_side(sp.doubt_prob)) rbeta -= side * doubt();
        rbeta -= own_side(sp.unseen_prob) * (unseen ? 30 : 0);
        // ProbSecond: the search below the capture goes a ply deeper, or a ply less deep
        int rdepth = depth - 5 + own_side(sp.prob_second);

        // Dynamic SEE threshold: capture must gain enough to reach rbeta from eval
        Value see_threshold = Value(std::max(int(rbeta - eval), 0));
        // PcSlope: the bar rises by 12 a ply up to depth 14 and is as today at depth 7, or falls so. In Cinder (Bruno Dutra)
        // and Triumviratus it rises with the depth
        if (const int side = own_side(sw.pc_slope)) {
            rbeta += side * 12 * (std::min(depth, 14) - 7);
            see_threshold = Value(std::max(int(rbeta - eval), 0));
        }
        // PcSeeShare: ten sixteenths of that are enough, since the captures search below tells the rest. Known from Obsidian
        // (Gabriele Lombardo)
        if (own_on(sw.pc_see_share)) see_threshold = Value(see_threshold * 10 / 16);
        // PcEvalDepth: the search below the capture is a ply less deep for each 210 that the eval stands above beta, up to
        // three, and a ply deeper where it stands 210 below, or the other way round. Known from Stockfish (Jost Triller,
        // 2025)
        rdepth = std::max(-1, rdepth - own_side(sw.pc_eval_depth) * std::clamp((int(eval) - int(beta)) / 210, -1, 3));
        // PcHashGate: no capture is tried where a hash entry as deep as ProbCut's own answer has a value below its bar. Known
        // from Stormphrax, Integral, Berserk (Jay Honnold) and Obsidian. PcCutOnly: none but at expected cut nodes, for a
        // node that shall fail low has no such capture. Known from Viridithas (Cosmo Bobak) and Reckless. PcAboveBeta: none
        // where the static eval lies below beta and no hash value reaches the bar, as in Reckless (Arseniy Surkov)
        const bool hopeless = (own_on(sw.pc_hash_gate) && tt_bound_probed != 0 && tt_depth > rdepth && tt_value < rbeta)
                           || (own_on(sw.pc_cut_only) && !cut_node)
                           || (own_on(sw.pc_above_beta) && eval < beta && !(tt_bound_probed != 0 && tt_value >= rbeta));

        MoveStorage<MAX_MOVES> probcut_storage;
        ScoredMove* const probcut_moves = probcut_storage.data();
        ScoredMove* probcut_end = hopeless ? probcut_moves : generate<MOVES_CAPTURES>(pos, probcut_moves);
        // PcHashFirst: the capture of the hash entry goes before the others, which come as they are generated. Known from
        // Obsidian (Gabriele Lombardo)
        if (own_on(sw.pc_hash_first) && tt_move != MOVE_NONE)
            for (ScoredMove* it = probcut_moves; it != probcut_end; ++it)
                if (it->move == tt_move) { std::rotate(probcut_moves, it, it + 1); break; }

        // ProbOrder: the captures by their victim and their record, in place of the order they are generated in. Stockfish
        // and most engines order them too
        const auto victim_of = [&](Move m) { return m.is_en_passant() ? PAWN : pos.piece_type_on(m.to()); };
        const bool by_worth = own_on(sp.prob_order);
        if (by_worth)
            for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
                const Move m = it->move;
                it->value = (m.is_promotion() ? 9000 : 0)
                          + (m.is_capture() ? LMR_VICTIM[victim_of(m)] * 10
                                              + capture_points(worker, ss, pos.piece_on(m.from()), m, victim_of(m)) : 0);
            }

        for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;
            if (by_worth)
                std::swap(*it, *std::max_element(it, probcut_end, [](const ScoredMove& a, const ScoredMove& b) {
                    return a.value < b.value;
                }));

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
            if (value >= rbeta) {
                (ss + 1)->by_probcut = true;
                value = -search_worker(pos, ss + 1, -rbeta, -rbeta + 1, rdepth, !cut_node);
                (ss + 1)->by_probcut = false;
            }

            pos.undo_move(m);

            if (value >= rbeta) {
                g_stats.probcut_prunes++;
                // ProbDraw: the value is drawn toward beta, as a cutoff of the move loop draws its own
                if (own_on(sp.prob_draw)) value = drawn_toward(value, beta, depth);
                // ProbTeaches: the capture earns in its history what one that cuts in the move loop earns
                if (own_on(sp.prob_teaches) && m.is_capture() && !stop.load(std::memory_order_relaxed))
                    teach_capture(worker, ss, pos.piece_on(m.from()), m, victim_of(m),
                                  std::clamp(BONUS_PLY * depth - BONUS_OFFSET, 0, BONUS_MAX) * BONUS_CAPTURE / 100);
                // The bound and the capture stay in the hash table, a ply deeper than
                // the search below the capture. Known from Stockfish (Michael Chaly, 2020)
                const Depth proven = std::max(rdepth + 1, 0);
                if (!stop.load(std::memory_order_relaxed) && TT.should_store(tte, found, proven))
                    tte->save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, proven, m, tt_store_eval,
                              TT.generation());
                else TT.keep_move(tte, pos.key(), m);   // MoveStores
                return value;
            }
        }
    }

    // The small ProbCut in its usual place
    if (small_probcut) return far_above;

    // ================================================================
    // Staged move generation: the TT move, then captures and promotions,
    // then quiets, each phase generated only if no cutoff came before.
    // ================================================================

    Value best_value = -VALUE_INFINITE;   // it also takes the bounds that quiet moves pruned by futility claim
    int moves_played = 0;
    int moves_met = 0;   // the legal moves met, pruned ones too: a move's rank
    int places = 0;      // how many of them took a place in the late move count
    int takes_met = 0;   // how many of them were captures or promotions (QuietRank)

    // Track quiet moves for history gravity (penalizing non-cutoff moves)
    Move quiets_searched[64];
    int quiet_count = 0;

    // Track captures for capture history malus (penalizing fail-low captures)
    Move capturesSearched[64];
    Piece capturesSearched_piece[64];
    PieceType capturesSearched_cap[64];
    int capturesSearched_count = 0;
    // For the switches of ideas-engines, B: how often each move of the two lists was searched (TriedCount), how many moves
    // raised alpha without a cutoff (RaiseLmr), whether the captures put back for their exchange have begun (LoserLmr), and
    // whether futility lets a move pass that it has dropped (FutSee)
    uint8_t quiet_tries[64], capturesSearched_tries[64];
    int raises = 0;
    bool losers_turn = false, spares_futility = false;

    // Internal iterative deepening: a PV node without a TT move finds one. SmallOut takes it out
    if (pv_node && tt_move == MOVE_NONE && depth >= 4 && !own_on(sp.small_out)) {
        ss->revisit = true;
        search_worker(pos, ss, alpha, beta, depth - 2, false);
        ss->revisit = false;
        TTEntry* iid_tte = TT.probe(pos.table_key(), found);
        if (found) {
            Move iid_move = iid_tte->move();
            if (iid_move && iid_move.from() < SQUARE_NONE && iid_move.to() < SQUARE_NONE && pos.legal(iid_move)) {
                tt_move = iid_move;
            }
        }
    }

    // Singular extension: check if TT move is significantly better than alternatives
    int singular_extension = 0;
    // Don't extend shuffling moves. (ss - 4) is the root's entry at ply 3,
    // which holds the root move. SmallOut takes it out
    bool is_shuffling = false;
    if (ss->ply >= 3 && !tt_move.is_capture() && !own_on(sp.small_out) &&
        (ss - 2)->moved_piece != NO_PIECE && (ss - 4)->moved_piece != NO_PIECE) {
        is_shuffling = tt_move.from() == (ss - 2)->current_move.to() &&
                       (ss - 2)->current_move.from() == (ss - 4)->current_move.to();
    }
    // SingFrom: the test from depth 4 on, or from depth 6. SingSlack: its entry may be five plies short, or three
    if (tt_move != MOVE_NONE && !pv_node && found && tt_depth >= depth - 4 - own_side(sp.sing_slack) &&
        depth >= (own_on(sp.ko_sing_lower) ? 7 : 5) - own_side(sp.sing_from) &&
        (tt_bound_probed & BOUND_LOWER) && abs(tt_value) < VALUE_KNOWN_WIN && !is_shuffling
        // No singular test inside a verification search: the inner test's
        // reset of excluded_move would wipe the outer exclusion
        // SingPlyCap: and none further from the root than the iteration's depth in plies. Integral, Berserk (Jay Honnold)
        // and Obsidian (Gabriele Lombardo) end theirs at twice that, where it would hardly act here, since no extension
        // goes beyond two and a half times
        && !ss->excluded_move && !(own_on(sw.sing_ply_cap) && ss->ply > iter_depth)) {
        // Where the hash value is above beta the bound comes from beta, so the
        // test asks whether another move nearly reaches what the node needs (the
        // fail-high singular moves of Anantharaman, Campbell and Hsu, 1988)
        int margin = depth * sp._singular_margin / 320;
        // UnrestSing and DoubtSing: the margin is larger where values move much, by the node's last search or by the doubt of
        // its correction, so that a hash move has to stand out of the noise. SingLowWide: larger at low depth, where the
        // test is shallow and the margin by the depth next to nothing
        margin += own_side(sp.unrest_sing) * restless / 20 + own_side(sp.sing_low_wide) * std::max(0, 10 - depth) * 3 / 4;
        if (const int side = own_side(sp.doubt_sing)) margin += side * doubt() / 8;
        Value sBeta = Value(std::min(tt_value, beta) - std::max(margin, 1));
        ss->excluded_move = tt_move;
        // SingHistory: the margin leans on the record of the hash move in the histories of the reductions, larger for a good
        // one, so that a move known to work has to stand out by more, or smaller. Up to twice the margin and never less than
        // 1. Known from Integral
        if (const int side = own_side(sw.sing_history)) {
            const Piece mover = pos.piece_on(tt_move.from());
            const PieceType victim = tt_move.is_en_passant() ? PAWN : pos.piece_type_on(tt_move.to());
            const QuietHistory quiet = quiet_history(QuietRows(worker, ss, stm), piece_type_of(mover), tt_move);
            const int record = tt_move.is_capture() ? capture_points(worker, ss, mover, tt_move, victim)
                                                    : quiet.main + quiet.one_ply + quiet.two_ply;
            const int most = depth * sp._singular_margin / 320 - 1;
            sBeta -= side * std::clamp(record / 1024, -most, most);
        }
        // The verification searches this same node without its hash move, so it keeps the node's own label. A
        // flipped label ran most verifications, which happen at expected cut nodes, as all nodes with less reduction.
        // SingHalf: the test goes a ply deeper, or a ply less deep
        Value singular_value = search_worker(pos, ss, sBeta - 1, sBeta, std::max(1, (depth - 1) / 2 + own_side(sp.sing_half)),
                                             cut_node);
        ss->excluded_move = MOVE_NONE;
        if (singular_value < sBeta) {
            singular_extension = 1;
            // Two plies when the rivals fail well below the singular bound
            // DoubleGate: not at a node whose entry came from the PV, and the third ply for a quiet hash move alone. Known
            // from Obsidian (Gabriele Lombardo) and Integral, whose test runs at PV nodes too
            // DoubleCorr: both margins are smaller by an eighth of the correction of the eval, whose size tells how badly the
            // eval knows the position, or larger. Known from Stockfish (Viren6, 2025), Reckless, Stormphrax and Coda
            // DoubleQuiet: they are smaller by half a centipawn a ply for a quiet hash move, which is the only move for a
            // reason that the others lack, and larger for a capture, or the other way
            const int unsure = own_side(sw.double_corr) * std::abs(correction) / 8
                             + own_side(sp.double_quiet) * (tt_move.is_capture() || tt_move.is_promotion() ? -depth : depth) / 2;
            if (singular_value < sBeta - depth * sp.dext_margin / 16 + unsure && !(own_on(sw.double_gate) && ttPv)) {
                singular_extension = 2;
                // Three when they fail by more than three plies' worth (depth * 48 / 16)
                if (singular_value < sBeta - depth * SINGULAR_THREE / 16 + unsure
                    && !(own_on(sw.double_gate) && (tt_move.is_capture() || tt_move.is_promotion())))
                    singular_extension = 3;
            }
            // SingOnce: one ply alone below depth 7, where the test is a search of depth 2
            if (own_on(sp.sing_once) && depth < 7) singular_extension = 1;
            // The node's other moves go a ply deeper too, and the TT move's
            // extension drops by one so its depth stays, unless an extension
            // cap clipped it or the forcing-line extension applies. Stockfish
            // raises the node's depth here too.
            depth++;
            singular_extension--;
        } else if (singular_value >= beta + (own_on(sp.look_mcut) && in_look ? 20 : 0)) {
            // Multi-cut: other moves beat beta too. LookMcut: by 20 in the first search of a reduced move, whose failure
            // nobody looks at again
            // McutMalus: the hash move pays for it in the tables as one that failed before a cutoff in a search as deep as
            // the test, so it stands further back in positions like this one. Stockfish charges a multi-cut to a count of
            // how often hash moves are right (Syine Mineta, 2025), not to the move
            if (own_on(sw.mcut_malus)) charge_move(worker, pos, ss, tt_move, (depth - 1) / 2);
            // McutDraw: the node says a value drawn toward beta, the more the shallower the test was, as a cutoff of the
            // move loop does. Known from Hobbes (Dan Kelsey), Reckless and Stormphrax
            if (own_on(sw.mcut_draw) && std::abs(int(singular_value)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN)
                return Value((int(singular_value) * ((depth - 1) / 2) + int(beta)) / ((depth - 1) / 2 + 1));
            return singular_value;
        } else if (own_on(sw.rival_clears) && singular_value > tt_value) {
            // RivalClears: a rival came out better than the hash value itself, so the hash move is the first no longer. It
            // comes where its own record puts it, may be pruned there and is reduced as any other. Known from Reckless
            // (Arseniy Surkov)
            tt_move = MOVE_NONE;
        } else if (tt_value >= beta) {
            // Not singular but expected to beat beta: a negative extension. RivalsShallow: the rivals have come close to
            // beta too, so the node will hold and all of it goes a ply less deep, the hash move as deep as without this
            singular_extension = -2;
            if (own_on(sp.rivals_shallow)) depth--, singular_extension++;
        } else if (cut_node) {
            singular_extension = -3;
        }
        // NegSwap: three plies where the hash value beats beta and two at the other cut nodes, as in Obsidian, Stormphrax,
        // PlentyChess and Integral
        if (own_on(sw.neg_swap) && singular_extension <= -2) singular_extension = -5 - singular_extension;
        // NegBoth: three plies in both cases, as in Reckless (Arseniy Surkov)
        if (own_on(sw.neg_both) && singular_extension == -2) singular_extension = -3;
    } else if ((own_on(sw.low_ext) || own_on(sw.low_ext_two) || own_on(sw.shallow_ext)) && !pv_node && !left_out
               && !pos.is_check() && tt_move != MOVE_NONE && (tt_bound_probed & BOUND_LOWER) && !is_shuffling
               && std::abs(int(tt_value)) < VALUE_KNOWN_WIN && eval <= alpha - 20) {
        // LowExt: at the depths that the singular test does not reach, a hash move that a search has found good goes a ply
        // deeper where the static eval lies 20 or more below alpha, for then this move alone holds the node. ShallowExt: the
        // same from there to depth 7, where the hash entry is too shallow for the test. LowExtTwo: two plies at the low
        // depths for a quiet move whose entry is no more than three plies short, where the eval lies 35 or more below alpha.
        // Known from Stormphrax (Ciekce), Hobbes (Dan Kelsey) and Reckless (Arseniy Surkov)
        if (depth < 5 ? own_on(sw.low_ext) : own_on(sw.shallow_ext) && depth <= 7 && tt_depth < depth - 4)
            singular_extension = 1;
        if (own_on(sw.low_ext_two) && depth < 5 && eval <= alpha - 35 && tt_depth >= depth - 3 && !tt_move.is_capture()
            && !tt_move.is_promotion())
            singular_extension = 2;
    }

    // NegLabel: where the singular test took plies off the hash move the node counts as an expected cut node from here on,
    // since other moves came close to beta as well. Known from Stormphrax (Ciekce)
    if (singular_extension < 0 && own_on(sp.neg_label)) cut_node = true;

    // What the rules of the move loop read of the node, once for all its moves. An eval at beta or above counts as
    // improving too, and a node whose hash entry came from a PV node still counts as on the PV
    const bool improving = ss->improving || (!pos.is_check() && eval >= beta);
    const bool on_pv = pv_node || ttPv;
    const bool all_node = !pv_node && !cut_node;
    const int gap_eval = pos.is_check() ? ss->static_eval : eval;   // in check the one carried from two plies back
    const int rank_node_part = RANK_OFFSET - (pv_node ? RANK_PV_NODE : 0) + (on_pv ? RANK_ON_PV : 0);
    const int rank_slope = improving ? 512 : 512 + RANK_NOT_IMPROVING;   // of the logarithms' product, 512ths
    // What ideas-engines, B, adds to the reduction of all the node's moves, both parts from Clover (Luca Metehau). A ply where
    // no lesser piece attacks one of ours and the eval stands far above beta (HighEval) or, at a node of the root's side, far
    // above the root's (RootEval). And where the node does not improve a steeper slope of the logarithms' product if its
    // eval has fallen by more than a pawn in two plies (Worsening)
    int calm_part = 0, worse_slope = 0;
    if ((own_side(sp.high_eval) || own_side(sp.root_eval)) && !pos.is_check() && !known_eg) {
        const bool high = refined_eval > beta + 230;
        const bool above_root = root_eval_known && ss->ply % 2 == 1 && eval > worker->stack[0].static_eval + 150;
        if ((high || above_root) && !attacked_by_lesser(pos))
            calm_part = ((high ? own_side(sp.high_eval) : 0) + (above_root ? own_side(sp.root_eval) : 0)) * LMR_PLY;
    }
    if (own_side(sp.worsening) && !improving && !pos.is_check() && ss->ply >= 2 - root_reach
        && eval < (ss - 2)->static_eval - 105)
        worse_slope = own_side(sp.worsening) * RANK_NOT_IMPROVING * 3 / 4;
    // By how many nodes at the children's ply have cut, three and more alike
    const int cutoffs_part[4] = {0, 0, LMR_CUTOFFS_2 + (all_node ? LMR_CUTOFFS_ALL : 0),
                                 LMR_CUTOFFS_2 + LMR_CUTOFFS_3 + (all_node ? LMR_CUTOFFS_ALL : 0)};
    // What ideas-own adds for all moves of the node. UnrestLmr: less where the node's last search moved its eval far.
    // UnseenLmr: more at a position never searched. DoubtLmr: more where the correction of the eval is unsure. WorseLmr:
    // less where the opponent's last move has not helped him, more where it has. PhaseLmr: more with many men on the board,
    // less with few. InCheckLmr: less in check
    int own_lmr_part = own_side(sp.unseen_lmr) * (unseen ? 200 : 0) - own_side(sp.unrest_lmr) * restless * 2
                     + own_side(sp.phase_lmr) * std::clamp((popcount(pos.pieces()) - 20) * 10, -120, 120)
                     + (pos.is_check() ? own_side(sp.in_check_lmr) * -200
                                       : own_side(sp.worse_lmr) * (opponent_worsening ? -100 : 100));
    if (const int side = own_side(sp.doubt_lmr)) own_lmr_part += side * doubt() * 4;
    const int lmr_node_part = LMR_OFFSET - LMR_CORRECTION * std::abs(correction) / 100
                            - (on_pv ? LMR_ON_PV + (pv_node ? LMR_PV_NODE : 0) : 0)
                            + (cut_node ? LMR_CUT + (tt_move == MOVE_NONE && !left_out ? LMR_CUT_NO_HASH : 0) : 0)
                            + (tt_move.is_capture() ? LMR_HASH_CAPTURE : 0) + own_lmr_part;
    // Our own last move, two plies back, for the switches of ideas-own that know a piece moving again. The replies to the
    // root's moves have none
    const Move own_last = (ss - 2)->current_move;
    const bool has_own_last = own_last != MOVE_NONE && own_last != MOVE_NULL;
    const QuietRows rows(worker, ss, stm);
    PieceToHistory& pawn_row = pawn_row_of(worker, pos);
    PieceToHistory& own_row = own_row_of(worker, ss, pos, depth);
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

    // NodeState: how far the node's last search ended from its static eval, in six steps and one for a node that no entry
    // tells of, and the men on the board
    const int rest_step = node_unrest < 0 ? 0 : node_unrest < 20 ? 1 : node_unrest < 45 ? 2 : node_unrest < 80 ? 3
                        : node_unrest < 130 ? 4 : node_unrest < 220 ? 5 : 6;
    int32_t& node_state = node_odds.state[rest_step][(popcount(pos.pieces()) - 1) / 8];

    // Whether a move gives check, the node's check squares worked out at the first question
    std::optional<CheckSquares> check_squares;
    auto gives_check = [&](Move m) -> bool {
        if (!check_squares) check_squares.emplace(pos);
        return check_squares->gives_check(pos, m);
    };

    // SquareVoices: two more tables of the log odds, one by the square that a quiet move leaves and one by the square that it
    // enters, which learn as slowly as the node's own small tables do. The points that they add to a move's log odds, 0
    // where the switch is off. Known from Hobbes (Dan Kelsey, 2026)
    int32_t (&square_odds)[2][64] = worker->square_odds[int(stm)];
    const auto squares_say = [&](Move m) -> int {
        return own_on(sp.square_voices) ? int(int64_t(square_odds[0][m.from()] + square_odds[1][m.to()]) * ODDS / 65536) : 0;
    };

    // A move may be pruned once a searched one is not lost, and while the side to move has a piece. With king and pawns
    // alone every move may matter (zugzwang)
    auto may_prune = [&]() -> bool {
        return moves_played > 0 && best_value > -VALUE_TB_WIN_IN_MAX_PLY && own_pieces >= 1;
    };

    // Late move pruning: no quiet move is searched once the node has met this many legal moves. Not in check. A node
    // that has reached the count stays past it, since the moves met and the best value only grow and a raised alpha
    // only lowers the depth. The rule is Stockfish's (Gary Linscott, 2013, and VoyagerOne, 2017). Two things in it are
    // ours. The count is a quarter longer at depths 1 and 2, where its last moves still bring more than they cost, and
    // a quarter shorter below, where hardly one in a hundred of them beats alpha. And a quiet move that the exchange
    // test drops takes no place in it, for it had no try
    //
    // What ideas-own makes of that number, in percent of it. CountAll and CountCut ask what the node is expected to do: at
    // an all node a move that is dropped may have been the one that beats alpha, and nobody looks again, while at a cut
    // node the first moves decide. CountUnseen goes by the hash entry, CountGap by how far the eval stands above alpha,
    // CountPhase by the men on the board, and CountWorse by whether the opponent's last move has helped him. UnrestCount makes
    // it longer where the node's last search moved its eval far, DoubtCount shorter where the correction is unsure. CountHash:
    // longer where the hash move is quiet and shorter where it takes something, for then the node hangs on captures.
    // CountRoot: longer near the root and shorter at the far end of the line. CountPv: longer on the PV. CountNear: longer
    // while the best move so far falls short of alpha by little, shorter while all have fallen far short
    int count_share = 100 + own_side(sp.count_all) * (all_node ? 25 : 0) - own_side(sp.count_cut) * (cut_node ? 25 : 0)
                    - own_side(sp.count_unseen) * (unseen ? 25 : 0)
                    + own_side(sp.count_gap) * std::clamp((gap_eval - int(alpha)) / 4, -25, 25)
                    + own_side(sp.count_phase) * std::clamp((20 - popcount(pos.pieces())) * 2, -25, 25)
                    + own_side(sp.count_worse) * (opponent_worsening ? 15 : -15) + own_side(sp.unrest_count) * restless / 5
                    + own_side(sp.count_hash) * (tt_move == MOVE_NONE ? 0 : tt_move.is_capture() ? -20 : 15)
                    + own_side(sp.count_root) * std::clamp((iter_depth - 2 * ss->ply) * 25 / iter_depth, -20, 20)
                    + own_side(sp.count_pv) * (on_pv ? 25 : 0);
    if (const int side = own_side(sp.doubt_count)) count_share -= side * doubt() / 2;
    const int side_near = own_side(sp.count_near);
    auto quiet_moves_done = [&]() -> bool {
        const int percent = own_on(sp.ko_count_tilt) ? 100 : depth <= 2 ? LATE_COUNT_NEAR : LATE_COUNT_DEEP;
        // All of them together make it no shorter than two fifths and not twice as long
        const int share = std::clamp(count_share + side_near * (best_value > alpha - 30 ? 20 : -10), 40, 180);
        return !pos.is_check() && may_prune()
            && places >= (LATE_COUNT + depth * depth) * percent * share / (improving ? 10000 : 20000);
    };

    // Set by the first quiet move that is dropped for its log odds or by futility. The order reads the same log odds, so
    // those after it stand hardly better, and the list ends there. Ethereal ends its quiet moves so (Andrew Grant).
    // EndsSecond: the second one ends it, since the order reads more than the odds and one drop may be a chance
    bool list_ends = false;
    int quiets_dropped = 0;
    const int last_drop = own_on(sp.ends_second) ? 2 : 1;

    // LabelLesson: what a lesson of this node weighs for the moves' tables, in percent. At a cut node the move that beats
    // alpha is what the search looks for, at an all node every move is expected to fail
    const int label_share = 100 + own_side(sp.label_lesson) * (cut_node ? 30 : all_node ? -30 : 0);

    // The squares whose pieces may have a pseudo-legal move that is illegal: the king's and those of the pieces that shield
    // him, in check every one. An en passant capture is looked at in any case
    const Bitboard may_be_illegal = pos.is_check() ? BB_ALL : pos.king_blockers() | square_bb(pos.king_sq(stm));

    // The squares that the other side attacks, and those that its sliders do. Every square until the quiet moves' order
    // works them out
    Bitboard attacked = BB_ALL, on_open_lines = BB_ALL;
    Bitboard escaping = 0;   // our pieces that a lesser one attacks, from the same place on (EscapeLmr)

    // What ideas-own makes of two margins of the quiet moves at this node, in centipawns and in percent. FutLabel and
    // SeeLabel: futility and the exchange test are laxer at expected all nodes, where nobody looks again at what they drop,
    // and stricter at cut nodes. UnseenFut: a smaller futility margin at a position never searched. DoubtFut: a smaller one
    // where the correction of the eval is unsure
    int own_fut_part = own_side(sp.fut_label) * (all_node ? 25 : cut_node ? -25 : 0)
                     - own_side(sp.unseen_fut) * (unseen ? 30 : 0);
    if (const int side = own_side(sp.doubt_fut)) own_fut_part -= side * doubt();
    const int own_see_share = 100 + own_side(sp.see_label) * (all_node ? 50 : cut_node ? -40 : 0);
    const bool hash_was_to_cut = cut_node && tt_move != MOVE_NONE && (tt_bound_probed & BOUND_LOWER);   // HashFell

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
        ++places;
        const Key after = pos.key_after(m);
        TT.prefetch(after);   // the child's hash entry loads during the pruning tests below

        // What the pruning rules and the reduction read of the move, once for all of them: whether it gives check, its
        // log odds or its history, and in 1024ths of a ply what its rank and the node alone take off its depth
        const Piece mover = pos.piece_on(m.from());
        const bool gives_chk = gives_check(m);
        // CheckNoPlace: a quiet check is no late move, whatever its rank, so it takes no place in the late move count
        if (is_quiet && gives_chk && own_on(sp.check_no_place)) --places;
        // Of a quiet move, in points of the tables. Its history is for the reduction alone, but it loads during the tests
        const int odds = is_quiet ? find_voices(worker, ss, pawn_row, own_row, mover, m, ss->voices) + squares_say(m) : 0;
        const QuietHistory history = is_quiet ? quiet_history(rows, piece_kind(mover), m) : QuietHistory{};
        // OwnHistory, ours: half of the main history comes from a table told apart by where our king and pieces stand
        const int main_points = is_quiet && ss->own_history_row
                              ? (history.main + ss->own_history_row[int(piece_kind(mover)) * 64 + int(m.to())]) / 2
                              : history.main;
        const int cap_hist = m.is_capture()
                           ? capture_points(worker, ss, mover, m, captured_pt) : 0;
        // QuietRank: in the rank of a quiet move the captures before it count half, since they say little of it
        takes_met += is_quiet ? 0 : 1;
        const int rank = is_quiet && own_on(sp.quiet_rank) ? moves_met - takes_met / 2 : moves_met;
        const int log_product = log_table[std::min(depth, 255)] * log_table[std::min(rank, 255)];
        const int rank_reduction = log_product * rank_slope / 512 + rank_node_part;
        bool loses_nothing = false;   // whether the exchange test of the pruning has found that (LandsBad)

        // Pruning. A move is judged at the depth its rank leaves it, never a promotion. The shape of these rules is
        // Stockfish's, the units are ours: pruning on the reduced depth by VoyagerOne (2016), futility there with the
        // history in it and for captures by Michael Chaly (2020 and 2021), pruning by exchange at every depth after
        // Joona Kiiski (2010) and Stefano80 (2016)
        if (may_prune() && !m.is_promotion()) {
            // LookPrune: a quarter ply less in the first search of a reduced move, whose good answer is looked at again and whose
            // bad one is not, or a quarter ply more
            int left = depth - 1 - (rank_reduction + own_side(sp.look_prune) * (in_look ? LMR_PLY / 4 : 0)) / LMR_PLY;
            // PvJudge: at a PV node as at a ply deeper, so less is skipped, or as at a ply less deep. PlentyChess (Yoshie2000)
            // has wider margins there, and Viridithas (Cosmo Bobak) skips nothing by these rules
            if (pv_node) left += own_side(sp.pv_judge);
            // A node in check has no eval, and a known win's is no scale for a margin. FirstQuiet: the first quiet move of a
            // node is not judged by it either, as in Obsidian (Gabriele Lombardo)
            const bool eval_tells = !pos.is_check() && std::abs(int(eval)) < VALUE_KNOWN_WIN
                                 && !(is_quiet && quiet_count == 0 && own_on(sp.first_quiet)) && !spares_futility;
            if (m.is_capture() || gives_chk) {
                // A capture without check goes when the eval, a margin, the piece it takes and its history do not beat
                // alpha together. FutRecapture: the margin is wider on the square of the last move, as in Stockfish
                // (Nonlinear2, 2025)
                const Move last_move = (ss - 1)->current_move;
                const int recapture = own_on(sp.fut_recapture) && last_move != MOVE_NONE && last_move != MOVE_NULL
                                   && m.to() == last_move.to() ? 190 : 0;
                if (!gives_chk && left < CAPTURE_FUT_DEPTH && eval_tells
                    && eval + CAPTURE_FUT_BASE + CAPTURE_FUT_PLY * left + CAPTURE_FUT_VICTIM[captured_pt]
                       + CAPTURE_FUT_HIST * cap_hist / 1024 + recapture <= alpha) {
                    g_stats.futility_prunes++;
                    if (own_on(sp.drop_no_place)) --places;   // DropNoPlace: it had no try, as a quiet move dropped below
                    return false;
                }
                // What two switches add to the loss that the test below allows. TakeSeeSquare: it grows with the square of the
                // depth, level with today's at depth 4, as in Viridithas (Cosmo Bobak), Alexandria (Zuppa, CJ and others) and
                // PlentyChess (Yoshie2000). SeeHistoryTake: the history counts twice, which is nearer to Tarnished (Anik
                // Patel) and Calvin (Dan Kelsey), or not at all
                const int more = (own_on(sp.take_see_square) ? CAPTURE_EXCHANGE * depth * (depth - 4) / 4 : 0)
                               + own_side(sp.see_history_take) * CAPTURE_EXCHANGE_HIST * cap_hist / 1024;
                // A capture or a quiet check goes when it loses more by exchange than its depth and history allow. Not
                // where it gives up our last piece while we stand worse than a draw, which may lead to stalemate
                const PieceType pt = piece_type_of(mover);
                const bool may_stalemate = alpha < VALUE_DRAW && own_pieces == 1 && pt != PAWN && pt != KING;
                // CheckSee: a quiet check may lose half as much, or half as much again
                const int per_ply = CAPTURE_EXCHANGE - (is_quiet ? own_side(sp.check_see) * CAPTURE_EXCHANGE / 2 : 0);
                if (!may_stalemate
                    && !pos.see_ge(m, Value(-(per_ply * depth + CAPTURE_EXCHANGE_HIST * cap_hist / 1024 + more)))) {
                    g_stats.futility_prunes++;
                    if (m.is_capture() && own_on(sp.drop_no_place)) --places;
                    return false;
                }
            } else {
                // Any other quiet move goes when its log odds are too bad for the depth
                if (odds * 1000 < -(QUIET_ODDS_FLOOR + QUIET_ODDS_FLOOR_PLY * depth) * ODDS) {
                    g_stats.history_prunes++;
                    list_ends = ++quiets_dropped >= last_drop;
                    return false;
                }
                // They then move the depth it is judged at, most at depths 8 and 9
                left += plies_of_odds(odds * QUIET_ODDS / 100 + QUIET_ODDS_OFFSET, depth);
                // It goes when the eval and a margin stay well below alpha. That sum is the most the move is worth, so the
                // node still claims an upper bound
                if (left < QUIET_FUT_DEPTH && eval_tells) {
                    int sum = eval + QUIET_FUT_BASE + QUIET_FUT_PLY * left + (eval > alpha ? QUIET_FUT_ABOVE : 0)
                            + own_fut_part;
                    // ChildNewFut: a smaller margin for a move to a position that the hash table does not know, or a wider
                    // one. UnrestFut: a wider one for a move whose last search ended far from its static eval. The hash
                    // table is asked only where that can decide
                    if (const int side = own_side(sp.child_new_fut);
                        side && std::abs(sum + QUIET_FUT_SHORT - int(alpha)) <= 25 && !TT.peek(after)) sum -= side * 25;
                    const auto spared = [&]() -> bool {
                        const int more = std::clamp(unrest_of(TT.peek(after)) - LMR_UNREST_USUAL / 2, 0, 150);
                        return sum + QUIET_FUT_SHORT + more > alpha;
                    };
                    if (sum + QUIET_FUT_SHORT <= alpha && !(own_on(sp.unrest_fut) && spared())) {
                        g_stats.futility_prunes++;
                        best_value = std::max(best_value, Value(sum));
                        list_ends = ++quiets_dropped >= last_drop;
                        return false;
                    }
                }
                // What two switches add to the loss that the exchange test below allows, which stays at 0 or more. QuietSeeLine:
                // it grows in a straight line, level with today's at depth 4, as in Viridithas (Cosmo Bobak) and Alexandria
                // (Zuppa, CJ and others). SeeHistoryQuiet: it is larger the better the move's odds are, by half a pawn at most,
                // or smaller. Reckless (Arseniy Surkov), Tarnished (Anik Patel) and Calvin have their histories there
                const int straight = std::max(left, 0);
                int more = own_on(sp.quiet_see_line) ? QUIET_EXCHANGE * straight * (4 - straight) : 0;
                if (const int side = own_side(sp.see_history_quiet)) {
                    const int lean = (odds * QUIET_ODDS / 100 + QUIET_ODDS_OFFSET) * 20 / ODDS;
                    more = std::max(more + side * std::clamp(lean, -50, 50), -QUIET_EXCHANGE * straight * straight);
                }
                loses_nothing = straight == 0 && more == 0;   // if it passes that test (LandsBad)
                // And when it loses more by exchange than that depth allows. Nothing can take it where the square it enters
                // is not attacked and no slider looks through the one it leaves
                const int plies = std::max(left, 0);
                if (((attacked & square_bb(m.to())) | (on_open_lines & square_bb(m.from())))
                    && !pos.see_ge(m, Value(std::min(0, -QUIET_EXCHANGE * plies * plies * own_see_share / 100 - more)))) {
                    g_stats.futility_prunes++;
                    if (!own_on(sp.ko_see_no_place)) --places;
                    return false;
                }
            }
        }

        // Extensions
        int ext_count = 0;
        if (m == tt_move) {
            ext_count += singular_extension;
            if (singular_extension > 0) g_stats.singular_extensions++;
        }
        // Only a check whose exchange gains at least 123 is extended: a check
        // whose piece is simply taken, or barely holds, leaves little forcing to
        // look deeper into.
        if (gives_chk && pos.see_ge(m, Value(CHECK_EXT_GAIN))) {
            ext_count++;
            g_stats.check_extensions++;
        }
        // At a PV node a recapture on the square the opponent just captured on
        // that loses nothing by exchange is a ply deeper (the chessprogramming
        // wiki's recapture extension)
        if (pv_node && m.is_capture() && (ss - 1)->current_move.is_capture()
            && m.to() == (ss - 1)->current_move.to() && pos.see_ge(m, VALUE_ZERO)) {
            ext_count++;
            g_stats.recapture_extensions++;
        }
        // Forcing line extension, when nothing else extends: LMR would reduce a
        // long run of checks as late moves
        if (ss->forced_ply_count >= 3 && ext_count == 0 && depth >= 4) {
            ext_count++;
        }
        // At most three plies a node, so the triple extension survives but a
        // line cannot extend faster than depth shrinks
        if (ext_count > 3) ext_count = 3;
        // No extension once the path is ext_path_cap/4 of the iteration's depth
        const bool past_path_cap = sp.ext_path_cap && 4 * ss->ply >= sp.ext_path_cap * iter_depth;
        if (past_path_cap && ext_count > 0) ext_count = 0;
        // A PV node's hash move keeps a ply where its entry had two or more (Michael Chaly in Stockfish, 2024)
        const bool keeps_ply = pv_node && m == tt_move && depth - 1 + ext_count == 0 && tt_depth >= 2
                             && !own_on(sp.ko_pv_hash_ply);
        // Every full-depth search keeps the extension
        const int full_depth = depth - 1 + ext_count + (keeps_ply ? 1 : 0);

        // The depth of the move's first search. From depth 2 every move after the first is reduced, checks, captures
        // and promotions too, by one sum in 1024ths of a ply, and the first move of a non-PV node reads it as well. The
        // shape is Stockfish's, its terms that read an eval, a correction, a history or a piece are in our units: more
        // at cut nodes by Marco Costalba (2013) and there without a hash move by candirufish (2023), less on the PV by
        // MJZ1977 (2019), the hash move and the history of captures by VoyagerOne (2017 and 2016), the child's cutoffs
        // by candirufish (2022), a move searched deeper by Michael Chaly (2021), the correction by Shawn Xu (2024), the
        // scale at all nodes by Stefan Geschwentner (2025), alpha less the eval by Adarsh Das (2026) and the bound by
        // the root's depth by Joost VandeVondele (2026). The chessprogramming wiki describes the product of logarithms
        // PvLater: at a PV node the second move is not reduced either, as in Clover (Luca Metehau) and Hobbes (Dan Kelsey)
        const bool reduced = depth >= 2 && moves_played > (pv_node && own_on(sp.pv_later) ? 1 : 0);
        Depth new_depth = full_depth;
        if (reduced || (depth >= 2 && !pv_node)) {
            int r = rank_reduction + lmr_node_part - LMR_RANK * rank;
            // On the PV less again where the hash value beats alpha and where its search was as deep as this one
            if (on_pv)
                r -= (tt_bound_probed != 0 && tt_value > alpha ? LMR_HASH_ABOVE : 0)
                   + (tt_depth >= depth ? LMR_HASH_DEEP + (cut_node ? LMR_HASH_DEEP_CUT : 0) : 0);

            // The switches of ideas-engines, B. LmrHashDeep: half a ply less off the PV too where the hash entry is as deep
            // as the node, as in Berserk (Jay Honnold)
            const bool deep_entry = tt_depth >= depth;
            if (deep_entry && !on_pv) r -= own_side(sp.lmr_hash_deep) * 512;
            // RaiseLmr: a third of a ply more for each move that has raised alpha before this one, as in Viridithas (Cosmo
            // Bobak) and Stormphrax (Ciekce)
            r += own_side(sp.raise_lmr) * 341 * raises;
            // CutQuiet: at an expected cut node half a ply more for a quiet move, and nothing more for a capture, as in
            // Berserk (Jay Honnold). Then pairs of facts, half a ply more where both hold. Hobbes weighs all the pairs of
            // nine such facts (Dan Kelsey, 2026). PairCutWorse, PairCutTake and PairCheckCut: a cut node that is not
            // improving, a capture there, a check there. PairPvDeep: an entry from the PV that is as deep as the node
            if (cut_node)
                r += ((is_quiet ? own_side(sp.cut_quiet) : 0) + (improving ? 0 : own_side(sp.pair_cut_worse))
                      + (m.is_capture() ? own_side(sp.pair_cut_take) : 0) + (gives_chk ? own_side(sp.pair_check_cut) : 0)) * 512;
            if (deep_entry && ttPv) r += own_side(sp.pair_pv_deep) * 512;
            r += calm_part + log_product * worse_slope / 512;   // HighEval, RootEval and Worsening (above)
            if (is_quiet) {
                const Bitboard to = square_bb(m.to());
                const PieceType kind = piece_kind(mover);
                // LandsBad: a ply more where the piece is lost by exchange on its new square, as in Hobbes (Dan Kelsey, 2025).
                // The exchange test of the pruning may have said already that it is not
                if (own_side(sp.lands_bad) && !loses_nothing && (attacked & to) && !pos.see_ge(m, VALUE_ZERO))
                    r += own_side(sp.lands_bad) * LMR_PLY;
                // ContestSquare: half a ply more on a square that both sides attack. A piece attacks the square it goes to
                // itself, and a pawn needs another one beside it. The other way round is the rule of Zoomies (Angelo Wolff),
                // which looks deeper there. Not before the quiet moves' order has found what the other side attacks
                if (own_side(sp.contest_square) && attacked != BB_ALL && (attacked & to)
                    && (kind != PAWN || (pawn_attacks_bb(Color(stm ^ 1), m.to()) & pos.pieces(stm, PAWN))))
                    r += own_side(sp.contest_square) * 512;
                // Outpost: a ply less for a knight or bishop that lands on one, as in Zoomies. Triumviratus has it in its order
                if (own_side(sp.outpost) && (kind == KNIGHT || kind == BISHOP) && is_outpost(pos, stm, m.to()))
                    r -= own_side(sp.outpost) * LMR_PLY;
            }
            // QueenTrade: a ply more for a trade of queens that wins nothing, as in Zoomies
            if (own_on(sp.queen_trade) && captured_pt == QUEEN && m != tt_move && even_queen_trade(pos, m)) r += LMR_PLY;
            // LoserLmr: three quarters of a ply more for a capture that was put back for its exchange. Hobbes (Dan Kelsey),
            // Clover (Luca Metehau), Caissa (Michal Witanowski) and PlentyChess (Yoshie2000) have such a part
            if (losers_turn && m.is_capture()) r += own_side(sp.loser_lmr) * 768;
            // DitherLmr: noise of a sixteenth of a ply either way, so that equal moves do not all round alike, as in Reckless
            // (Arseniy Surkov)
            if (own_on(sp.dither_lmr)) r += int(local_nodes % 128) - 64;

            // More where nodes at the child's ply keep cutting, and less for the hash move where they do not
            const int child_cutoffs = (ss + 1)->cutoff_count;
            r += cutoffs_part[std::min(child_cutoffs, 3)];
            if (m == tt_move && child_cutoffs <= 1) r -= LMR_HASH_MOVE;
            // HashFell: more for the moves after a hash move that was to cut here and did not, since the node looks like an
            // all node now
            if (m != tt_move && hash_was_to_cut) r += own_side(sp.hash_fell) * 250;
            if (is_quiet) {
                r -= (LMR_MAIN * main_points + LMR_ONE_PLY * history.one_ply + LMR_TWO_PLY * history.two_ply) / 1024
                   * LMR_HISTORY / 100;
                // AfterTake: more for a quiet move right after the opponent took something, which asks for an answer.
                // EscapeLmr: less for a piece that leaves the attack of a lesser one
                r += own_side(sp.after_take) * ((ss - 1)->current_move.is_capture() ? 200 : 0)
                   - own_side(sp.escape_lmr) * (escaping & square_bb(m.from()) ? 200 : 0);
                // How far the eval falls short of alpha
                if (std::abs(int(alpha)) < VALUE_TB_WIN_IN_MAX_PLY)
                    r += LMR_ALPHA_GAP * std::clamp(int(alpha) - gap_eval, LMR_GAP_MIN, LMR_GAP_MAX) / 100;
                // TwiceLmr: more for the piece that we have just moved, moving again. BackLmr: more where it goes back to
                // the square it came from
                if (has_own_last && m.from() == own_last.to())
                    r += own_side(sp.twice_lmr) * 200 + own_side(sp.back_lmr) * (m.to() == own_last.from() ? 300 : 0);
            } else if (m.is_capture()) {
                r -= LMR_VICTIM[captured_pt] * LMR_VICTIM_WEIGHT / 100
                   + LMR_CAPTURE_HIST * cap_hist / 1024 * LMR_HISTORY / 100;
                // AnswerLmr: less for a capture of the piece that has just moved
                if ((ss - 1)->moved_piece != NO_PIECE && m.to() == (ss - 1)->current_move.to())
                    r -= own_side(sp.answer_lmr) * 250;
            }
            // Less where the value that the last search of this very move left in the child's entry lies far from the
            // child's static eval, since a ply changes much there. This one is ours
            // What it takes off weighs by quarters with three switches of ideas-own. UnrestSign: more where that search
            // found the move better than it looks, less where it found it worse. UnrestTakes: half for a capture.
            // UnrestFromQs: half where that search was a captures search
            const TTEntry* const last = TT.peek(after);
            if (last && last->bound() != BOUND_NONE && last->eval() != VALUE_INFINITE
                && std::abs(int(last->value())) < VALUE_KNOWN_WIN && !own_on(sp.ko_child_unrest)) {
                const int unrest = std::clamp((std::abs(int(last->value()) - int(last->eval())) - LMR_UNREST_USUAL)
                                              * LMR_UNREST, LMR_UNREST_MIN, LMR_UNREST_MAX);
                const int quarters = 4 + own_side(sp.unrest_sign) * (last->value() < last->eval() ? 2 : -2)
                                   - own_side(sp.unrest_takes) * (is_quiet ? 0 : 2)
                                   - own_side(sp.unrest_from_qs) * (last->depth() <= 0 ? 2 : 0);
                r -= unrest > 0 ? unrest * std::max(quarters, 0) / 4 : unrest;
            }
            // ChildUnseen: more for a move to a position that the hash table does not know
            if (!last) r += own_side(sp.child_unseen) * 200;
            if (all_node) r += r * LMR_ALL_NODE / (LMR_ALL_PLY * depth + LMR_ALL_OFFSET);
            // AllShrink: that last part twice, or not at all. It is Stockfish's (Stefan Geschwentner, 2025)
            if (all_node)
                r += own_side(sp.all_shrink) * r * LMR_ALL_NODE / (LMR_ALL_PLY * depth + LMR_ALL_OFFSET + LMR_ALL_NODE);
            // ParentGap: a fifth of a ply more where the parent was reduced by over half a ply more than this move is, as in
            // Reckless (Arseniy Surkov)
            if (parent_reduction * LMR_PLY > r + 512) r += own_side(sp.parent_gap) * 200;

            if (reduced) {
                // The sum's whole plies shallower, or up to LMR_DEEPER deeper, and a ply deeper again at a PV node.
                // The plies added share the three of the extensions and end at twice the iteration's depth and at the
                // path cap, so no line grows without end. PvTwo: two plies deeper again there, as in Reckless (Arseniy
                // Surkov), or none
                const bool may_deepen = ss->ply < 2 * iter_depth && !past_path_cap;
                const int most = may_deepen ? std::clamp(3 - ext_count, 0, LMR_DEEPER) : 0;
                new_depth = std::max(1, full_depth + std::min(-r / LMR_PLY, most)) + (pv_node ? 1 + own_side(sp.pv_two) : 0);
                // OldPvBack: a ply deeper too at a node that was on the PV, where the sum lies well below 0, as in Stormphrax
                // (Ciekce), but no more plies than any move may gain. PvTakeFull: a capture of a PV node keeps its depth, as in
                // Berserk (Jay Honnold) and Caissa (Michal Witanowski)
                if (own_on(sp.old_pv_back) && ttPv && !pv_node && r < -900 && new_depth < full_depth + most) ++new_depth;
                if (own_on(sp.pv_take_full) && pv_node && m.is_capture()) new_depth = std::max(new_depth, full_depth);
                g_stats.lmr_total++;
            } else {
                // The first move loses up to two plies. In practice a guess at a cut node does and a hash move does not
                if (tt_move == MOVE_NONE && !left_out) r += LMR_FIRST_NO_HASH;
                // FullTrim: up to depth 4 three fifths of the sum are enough for it, as in Stockfish in 2025 (Jost Triller), or
                // it never loses one
                const int trim = own_side(sp.full_trim);
                const int bar = trim > 0 && depth <= 4 ? LMR_FIRST * 3 / 5 : LMR_FIRST;
                if (trim >= 0)
                    new_depth -= (r > bar ? 1 : 0) + (r > bar + LMR_FIRST_SECOND && full_depth > 2 ? 1 : 0);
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
            node_voices = {{&node_odds.place[node_label][std::min(depth, 16) - 1][band_of(moves_played)], &node_gap, &node_line,
                            &node_hash[m == tt_move ? 1 : 0],
                            &node_odds.mover[piece_type_of(mover)][gives_chk ? 1 : 0]},
                           own_on(sp.node_state) ? &node_state : nullptr};
        }
        // What the switches of ideas-engines, B, note of the move's searches. The depth of a second search that beat beta, less
        // than 0 where it fell to alpha (LookReply), how many searches the move gets here (TriedCount) and whether the reduced
        // one beat alpha (LookBonus)
        int look_answer = 0;
        uint8_t tries = 1;
        bool look_beat = false;
        // ParentScore: the lessons of the child ask what the histories say of this move, as the reduction counts it
        if (own_on(sp.parent_score))
            ss->record = is_quiet ? (LMR_MAIN * history.main + LMR_ONE_PLY * history.one_ply + LMR_TWO_PLY * history.two_ply) / 1024
                       : m.is_capture() ? LMR_VICTIM[captured_pt] + LMR_CAPTURE_HIST * cap_hist / 1024 : 0;
        // FirstRefuted: a cutoff of the child will cost this move, if it is the node's first guess (below)
        if (own_on(sp.first_refuted))
            ss->first_guess = is_quiet && m != tt_move && moves_played == (tt_move != MOVE_NONE ? 1 : 0) && !left_out;
        // NodeShare counts the nodes of the moves of the first two plies
        const bool counts_nodes = ss->ply <= 1 && !left_out && own_on(sp.node_share);
        const uint64_t nodes_before = counts_nodes ? local_nodes : 0;

        if (!pos.do_move(m)) {
            return false;
        }
        prefetch_eval_cache(pos.table_key());

        Value value;
        bool found_first = false;   // the reduced search beat alpha, and a second one was asked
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
                look_beat = true;
                // SecondByDepth: both margins grow with the depth, by two centipawns and by one a ply, as in Obsidian
                // (Gabriele Lombardo), Stormphrax (Ciekce), Viridithas (Cosmo Bobak) and Berserk (Jay Honnold)
                const bool by_depth = own_on(sp.second_by_depth);
                // ResearchLabel: the bar for the ply more is 20 higher at expected cut nodes, where the move that beats alpha
                // ends the node, and 20 lower at all nodes, or the other way
                const int deeper = (by_depth ? 35 + 2 * full_depth : RESEARCH_DEEPER)
                                 + own_side(sp.research_label) * (cut_node ? 20 : all_node ? -20 : 0);
                const int shallower = by_depth ? full_depth : RESEARCH_SHALLOWER;
                const int r_depth = full_depth
                                  + (new_depth < full_depth && value > best_value + deeper ? 1 : 0)
                                  - (value < best_value + shallower ? 1 : 0);
                // SkipSecond: a PV node goes straight to its open window below, whatever the value, as in Zoomies (Angelo
                // Wolff). PlentyChess (Yoshie2000) does so only where its own hash entry is far deeper and says that the node
                // fails low, which hardly ever holds in ours
                const bool spared = pv_node && own_on(sp.skip_second) && r_depth > new_depth && new_depth < full_depth;
                // Not at a depth the reduced search already ran, and not after one
                // that was not shallower than the full depth. The flag keeps the
                // child from its internal iterative reduction
                if (r_depth > new_depth && new_depth < full_depth && !spared) {
                    // A quiet move that beat alpha in its reduced search stood too far back, whatever this search
                    // says, so its tables hear of that one too (Stefan Geschwentner in Stockfish, 2019)
                    if (is_quiet && !own_on(sp.ko_look_teaches))
                        teach_by_search(ss->voices, node_voices, true, new_depth, label_share);
                    found_first = true;
                    (ss + 1)->re_search = true;
                    value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, r_depth, !cut_node);
                    (ss + 1)->re_search = false;
                    look_answer = value >= beta ? r_depth : value <= alpha ? -r_depth : 0;
                    ++tries;
                }
                if (stop.load(std::memory_order_relaxed)) {
                    pos.undo_move(m);
                    return false;
                }
                if (pv_node && value > alpha && (value < beta || spared)) {
                    ++tries;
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
                ++tries;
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

        if (is_quiet) {
            // LateFind: a move that beat alpha weighs more the later it stood, or less. TakenBack: one whose second search
            // took back what the reduced one had found weighs double, or teaches nothing
            const bool beat_alpha = value > alpha;
            int share = label_share;
            if (const int side = own_side(sp.late_find); side && beat_alpha)
                share += side * std::min(moves_played, 20) * (side > 0 ? 4 : 3);
            if (const int side = own_side(sp.taken_back); side && found_first && !beat_alpha) share = side > 0 ? share + 80 : 0;
            teach_by_search(ss->voices, node_voices, beat_alpha, depth, share);
        }

        int moves_played_before = moves_played;
        moves_played++;
        if (is_quiet) g_stats.quiets_searched++;
        else g_stats.captures_searched++;

        // The lessons of ideas-engines, B, from a move's searches. LookReply: the second search of a reduced quiet move
        // teaches the reply tables of the reductions as well, half the bonus of a cutoff at its depth where it beat beta and as
        // much off where it fell back to alpha. Known from Berserk (Jay Honnold), Obsidian (Gabriele Lombardo), Viridithas
        // (Cosmo Bobak) and Stormphrax (Ciekce)
        if (look_answer != 0 && is_quiet && own_on(sp.look_reply)) {
            const int size = std::clamp(BONUS_PLY * std::abs(look_answer) - BONUS_OFFSET, 0, BONUS_MAX) * REPLY_STEP / 100;
            const int step = look_answer > 0 ? size : -size;
            teach_quiet(worker, ss, pos.is_check(), mover, m, 0, step / 2, step / 3);
        }
        // LookBonus: one that beat alpha in its reduced search earns there whatever the second one says, a fixed step as in
        // Stockfish, where the idea is Stefan Geschwentner's (2019). PlentyChess (Yoshie2000) has it too
        if (look_beat && is_quiet && own_on(sp.look_bonus)) teach_quiet(worker, ss, pos.is_check(), mover, m, 0, 350, 240);
        // SquareVoices: the two squares learn what the other tables leave unsaid
        if (is_quiet && own_on(sp.square_voices)) {
            int32_t &leaves = square_odds[0][m.from()], &enters = square_odds[1][m.to()];
            const int error = (value > alpha ? 4096 : 0)
                            - chance(odds_of(ss->voices.sum()) + node_voices.sum() + leaves + enters);
            for (int32_t* entry : {&leaves, &enters}) *entry += error * 16 * LESSON_NODE / 1000;
        }
        if (counts_nodes)
            for (const Move whose : {m, MOVE_NONE}) add_nodes(worker, node_count_key(pos, whose), local_nodes - nodes_before);

        // Track quiet moves for history gravity
        if (is_quiet && quiet_count < 64) {
            quiet_tries[quiet_count] = tries;
            quiets_searched[quiet_count++] = m;
        }

        // Track captures for capture history malus
        if (!is_quiet && captured_pt != PT_NONE && capturesSearched_count < 64) {
            capturesSearched[capturesSearched_count] = m;
            capturesSearched_piece[capturesSearched_count] = pos.piece_on(m.from());
            capturesSearched_cap[capturesSearched_count] = captured_pt;
            capturesSearched_tries[capturesSearched_count] = tries;
            capturesSearched_count++;
        }
        if (value > alpha) ++raises;

        if (value > best_value) {
            best_value = value;
            best_move_found = m;

            if (value > alpha) {
                // RaiseStores: what a PV node knows once a move raised alpha goes to the hash table at once, and not only
                // when its last move is searched, for the lines below that come back to it. Known from Reckless (Arseniy
                // Surkov)
                if (own_on(sw.raise_stores) && value < beta && m != tt_move
                    && TT.should_store(tte, found, depth + sp.tt_store_slack))
                    tte->save(node_key, value_to_tt(value, ss->ply), pv_node, BOUND_LOWER, depth, m, tt_store_eval, TT.generation());
                alpha = value;
                // Once a move raised alpha without a cutoff, the other moves of a PV node are searched shallower. The
                // rule is Stockfish's (Stephane Nicolet, 2022)
                if (value < beta && depth >= RAISED_MIN_DEPTH && depth < RAISED_MAX_DEPTH
                    && std::abs(int(value)) < VALUE_TB_WIN_IN_MAX_PLY)
                    depth -= RAISED_PLIES;

                if (value >= beta) {
                // One cutoff more at this ply, unless a non-PV node had it from a move extended by two plies or more
                ss->cutoff_count += pv_node || ext_count < 2 ? 1 : 0;

                // The histories learn the move that cut and the moves that failed before it. The bonus rests on a depth
                // one higher where the static eval did not foresee the cutoff, and one higher again where the value
                // beats beta clearly, as in many engines. It is larger for the hash move and grows with the moves that
                // failed. The penalty is far larger, and falls by a tenth with each failed quiet move. The quiet moves
                // pay only where a quiet move cuts, since a capture that cuts says nothing of which quiet move was
                // right. The reply tables learn about seven times slower than the main one. The shape and the
                // rates are Stockfish's, in these tables' units: the rates apart by Shawn Xu (2024) and KazApps (2025),
                // the falling penalty by Michael Chaly (2025) and the higher depth by Shreeyans Dodda (2026)
                // PassTeaches: and one higher right after a pass of the opponent, whose refutation it is, as in Viridithas (Cosmo
                // Bobak)
                const int learn_depth = depth + (!pos.is_check() && eval <= value ? 1 : 0)
                                      + (value >= beta + BONUS_CLEAR && !own_on(sp.ko_clear_cut) ? 1 : 0)
                                      + (own_on(sp.pass_teaches) && (ss - 1)->current_move == MOVE_NULL ? 1 : 0);
                int bonus = std::clamp(BONUS_PLY * learn_depth - BONUS_OFFSET, 0, BONUS_MAX)
                          + (m == tt_move ? BONUS_HASH_MOVE : 0);
                // The switches of ideas-engines, B, in the lessons. OffHashCut: where another move than the hash move cuts, it
                // earns as a ply deeper, and the hash move, which was wrong, pays half more. Known from Hobbes (Dan Kelsey,
                // 2025), where all the failed moves pay more. TriedCount: each lesson counts as often as the move was searched
                // here, as in PlentyChess (Yoshie2000) and Clover (Luca Metehau)
                const bool off_hash = own_on(sp.off_hash_cut) && tt_move != MOVE_NONE && m != tt_move;
                const auto pays = [&](Move failed, int step, int searches) {
                    return step * (own_on(sp.tried_count) ? searches : 1) * (off_hash && failed == tt_move ? 3 : 2) / 2;
                };
                if (off_hash) bonus += BONUS_PLY;
                // CutEarns: a cutoff earns less where it was expected, as in Reckless (Arseniy Surkov) and Hobbes, or more
                if (cut_node) bonus = std::max(0, bonus - own_side(sp.cut_earns) * 90);
                // ParentScore: the bonus is larger where the move that led here had a good record, since to refute that one
                // says more, and smaller where it had a bad one. Known from Stockfish (Taras Vuk, 2025)
                if (own_on(sp.parent_score)) bonus = std::max(0, bonus + (ss - 1)->record * 35 / 100);
                bonus += bonus * moves_played_before / BONUS_FAILED;
                if (own_on(sp.tried_count)) bonus *= tries;
                // MalusDepth: at an expected all node the moves that failed pay as at a ply deeper, as in Clover (Luca
                // Metehau)
                const int fail_depth = learn_depth + (all_node && own_on(sp.malus_depth) ? 1 : 0);
                int penalty = std::clamp(PENALTY_PLY * fail_depth - PENALTY_OFFSET, 0, PENALTY_MAX);
                // ManyPayLess: three percent less for each move that failed, 20 moves at the most, as in Reckless (Arseniy
                // Surkov) and in Stockfish in 2025 (Nonlinear2)
                if (own_on(sp.many_pay_less)) penalty = penalty * (100 - 3 * std::min(moves_played_before, 20)) / 100;
                // FirstRefuted: the quiet move that led here pays in the reply tables, if it was its node's first guess beside
                // the hash move, two thirds of what one that failed at this node would. Known from Stockfish (VoyagerOne, 2015)
                if ((ss - 1)->first_guess && own_on(sp.first_refuted) && !left_out) {
                    const int step = -(penalty * PENALTY_MAIN / 100) * 2 / 3;
                    teach_quiet(worker, ss - 1, (ss - 1)->forced_ply_count > 0, (ss - 1)->moved_piece, (ss - 1)->current_move, 0,
                                step * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100, step * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
                }
                // What the captures that failed pay beyond the penalty below, by OffHashCut and TriedCount
                if (off_hash || own_on(sp.tried_count))
                    for (int i = 0; i < capturesSearched_count; ++i) {
                        const int step = -(penalty * PENALTY_CAPTURE / 100);
                        const int more = pays(capturesSearched[i], step, capturesSearched_tries[i]) - step;
                        if (capturesSearched[i] != m)
                            teach_capture(worker, ss, capturesSearched_piece[i], capturesSearched[i], capturesSearched_cap[i], more);
                    }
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
                        const int price = pays(qm, malus, quiet_tries[i]);
                        teach_quiet(worker, ss, in_check, pos.piece_on(qm.from()), qm, price,
                                    price * PENALTY_ONE_PLY / 1000 * REPLY_STEP / 100,
                                    price * PENALTY_TWO_PLY / 1000 * REPLY_STEP / 100);
                    }
                    if (own_on(sp.struct_refute)) refutation_of(worker, pos) = m;
                } else if (captured_pt != PT_NONE)
                    teach_capture(worker, ss, mover, m, captured_pt, bonus * BONUS_CAPTURE / 100);

                // Every capture searched is penalized except the cutoff move, when
                // it is the last capture searched (a non-capture promotion is not
                // in the list)
                int cap_malus_end = (!is_quiet && capturesSearched_count > 0 && capturesSearched[capturesSearched_count - 1] == m)
                                  ? capturesSearched_count - 1 : capturesSearched_count;
                const int cap_malus = -(penalty * PENALTY_CAPTURE / 100);
                for (int i = 0; i < cap_malus_end; ++i)
                    teach_capture(worker, ss, capturesSearched_piece[i], capturesSearched[i], capturesSearched_cap[i],
                                  cap_malus);

                // The cutoff says and stores a value drawn toward beta, the more the shallower the node (Michael Chaly
                // in Stockfish, 2024, simplified by FauziAkram)
                const Value value_found = value;
                // SoftLabel: beta counts twice at expected all nodes, whose cutoffs the parent did not expect, and not at all
                // at cut nodes, or the other way
                const int beta_part = 1 + own_side(sp.soft_label) * (all_node ? 1 : cut_node ? -1 : 0);
                if (std::abs(int(value)) < VALUE_KNOWN_WIN && std::abs(int(beta)) < VALUE_KNOWN_WIN && !own_on(sp.ko_soft_cut))
                    best_value = value = Value((int(value) * depth + int(beta) * beta_part) / (depth + beta_part));

                if (!stop.load(std::memory_order_relaxed)
                    && TT.should_store(tte, found, depth + sp.tt_store_slack)) {
                    tte->save(node_key, value_to_tt(value, ss->ply), pv_node, BOUND_LOWER, depth, m, tt_store_eval, TT.generation());
                } else TT.keep_move(tte, node_key, m);   // MoveStores
                // A cutoff proves the node is worth at least `value`. Above the
                // static eval, that says the eval was too low here, so cut nodes
                // teach the correction history too, not only fail-low ends. What
                // a capture wins says little about the eval, so it teaches little.
                // RawMiss: from the value that was found, not from the one drawn toward
                // beta, which often lies below the eval and then teaches nothing
                const Value taught = own_on(sp.raw_miss) ? value_found : value;
                if (!stop.load(std::memory_order_relaxed) && !ss->excluded_move && !pv_node
                    && !pos.is_check() && taught > told_eval && !known_eg
                    && std::abs(taught) < VALUE_KNOWN_WIN && std::abs(eval) < VALUE_KNOWN_WIN
                    && depth >= 2
                    // CorrQuietOnly: what a capture wins teaches it nothing at all, as in Integral and Tarnished (Anik Patel)
                    && !(own_on(sw.corr_quiet_only) && m.is_capture())) {
                    teach_corrections(pos, ss, taught - told_eval, m.is_capture() ? CORRECTION_NOISE_TAKE : CORRECTION_NOISE_CUT);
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
            if (!stop.load(std::memory_order_relaxed)) {
                g_stats.pmg_tt_cutoffs++;
                return best_value;
            }
        }
    }

    // ========================================
    // PHASE 2: Good captures + promotions
    // Captures that lose too much by exchange are deferred until after the quiet moves
    // ========================================
    MoveStorage<64> bad_storage;
    ScoredMove* const bad_captures = bad_storage.data();
    int bad_cap_count = 0;
    // The depth that decides how the quiet moves are ordered: a capture that raises alpha does not lower it
    const Depth order_depth = depth;
    {
        MoveStorage<MAX_MOVES> capture_storage;
        ScoredMove* const captures = capture_storage.data();
        ScoredMove* cap_end = generate<MOVES_CAPTURES>(pos, captures);
        g_stats.captures_generated += (cap_end - captures);

        // For the capture check bonus
        Square cap_opp_ksq = pos.king_sq(Color(pos.side_to_move() ^ 1));

        // Score captures: MVV-LVA + SEE classification + check bonus
        // What a good one may lose by exchange follows the piece it takes and its history, as in Stockfish (VoyagerOne,
        // 2022, and Stefan Geschwentner, 2024)
        static constexpr int piece_value[] = {100, 320, 330, 500, 900, 20000, 0};
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            Move m = it->move;
            int score = 0;

            if (m == tt_move) {
                score = -1;  // Already searched in Phase 1, skip
            } else if (bad_cap_count < 64
                       && ((own_on(sp.under_last) && m.is_promotion() && m.promotion_type() != QUEEN)
                           || (own_on(sp.queen_trade) && m.is_capture() && even_queen_trade(pos, m)))) {
                // UnderLast: a promotion to less than a queen waits behind the losing captures, as in Obsidian (Gabriele
                // Lombardo). QueenTrade: a trade of queens that wins nothing waits among them, as in Zoomies (Angelo Wolff)
                bad_captures[bad_cap_count].move = m;
                bad_captures[bad_cap_count].value = m.is_promotion() ? -1000000 + int(m.promotion_type()) : piece_value[QUEEN] * 9;
                bad_cap_count++;
                score = -2;
            } else if (m.is_promotion()) {
                score = 1800000 + m.promotion_type() * 10000;
            } else {
                // EP target square is empty. Treat the victim as a pawn so
                // the 7-entry value/history tables stay in bounds.
                PieceType captured = m.is_en_passant() ? PAWN : pos.piece_type_on(m.to());
                PieceType attacker = pos.piece_type_on(m.from());
                int mvv_lva = piece_value[captured] * 10 - piece_value[attacker];
                int cap_hist = capture_points(worker, ss, pos.piece_on(m.from()), m, captured);
                // TakeBarLabel: a good capture may lose more at an expected cut node, or less
                const int label_bar = own_side(sp.take_bar_label) * (cut_node ? 40 : 0);
                const int may_lose = own_on(sp.ko_take_bar) ? 70 : CAPTURE_LOSS[captured] + CAPTURE_LOSS_HIST * cap_hist / 1024;
                if (pos.see_ge(m, Value(-(may_lose + label_bar)))) {
                    score = 1500000 + mvv_lva + cap_hist;
                } else {
                    // Bad capture: deferred (losing_captures)
                    if (bad_cap_count < 64) {
                        bad_captures[bad_cap_count].move = m;
                        bad_captures[bad_cap_count].value = mvv_lva + cap_hist / 2;
                        // LoserOrder: the one that loses least by exchange comes first
                        if (own_on(sp.loser_order)) bad_captures[bad_cap_count].value -= loss_step(pos, m) * 100000;
                        bad_cap_count++;
                    }
                    score = -2;  // Skip in this phase
                }
                // VictimMore: the worth of the pieces counts twice against the history, or half. In Stockfish it weighs about
                // three times as much as in ours (VoyagerOne, 2022)
                if (const int side = own_side(sp.victim_more)) {
                    const int more = side > 0 ? mvv_lva : -mvv_lva / 2;
                    if (score != -2) score += more;
                    else if (bad_captures[bad_cap_count - 1].move == m) bad_captures[bad_cap_count - 1].value += more;
                }
                // Check bonus: captures that give check are forcing, prioritize them
                if (score != -2) {
                    bool gives_chk = false;
                    if (attacker == PAWN) {
                        gives_chk = (pawn_attacks_bb(pos.side_to_move(), m.to()) & square_bb(cap_opp_ksq)) != 0;
                    } else if (attacker == KNIGHT) {
                        gives_chk = (knight_attacks_bb(m.to()) & square_bb(cap_opp_ksq)) != 0;
                    }
                    if (gives_chk && !own_on(sp.small_out)) score += 200000;   // SmallOut takes it out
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

    // Searches the deferred captures, the best first. Returns true on a beta cutoff
    bool losing_done = false;
    auto losing_captures = [&]() -> bool {
        losing_done = losers_turn = true;
        for (int i = 0; i < bad_cap_count; ++i) {
            if (stop.load(std::memory_order_relaxed)) break;
            int best = i;
            for (int j = i + 1; j < bad_cap_count; ++j)
                if (bad_captures[j].value > bad_captures[best].value) best = j;
            std::swap(bad_captures[i], bad_captures[best]);
            const int places_before = places;
            if (search_move(bad_captures[i].move, false) && !stop.load(std::memory_order_relaxed)) return true;
            // LoserNoPlace: a capture that loses takes no place from the quiet moves that come after it
            if (own_on(sp.loser_no_place)) places = places_before;
        }
        return false;
    };

    // PHASE 3: Quiet moves (only if no cutoff from good captures, and not once
    // late move pruning's count is reached)
    // ========================================
    if (!quiet_moves_done()) {
        g_stats.pmg_quiet_generated++;
        // The rows of the tables that order the quiet moves, beside the one by the move's squares: what is known of the
        // replies one, two, three, four and six plies back, the side to move's half of the pawn structure's row and of
        // its own pieces', and at plies 1 to 3 the low-ply table's. They load while the moves are generated. With KingZones
        // and MaterialOdds of ideas-own one more each, and with SmallOut none for the replies six plies back
        const Piece our_pawn = make_piece(stm, PAWN);   // the first of our six pieces
        QuietScores scores;
        scores.rows[0] = one_ply_row(ss);
        scores.rows[1] = replies_to(ss, 2).two_ply_odds[0];
        scores.rows[2] = ss->near_only ? no_replies.one_ply_odds[0] : replies_to(ss, 3).one_ply_odds[0];
        scores.rows[3] = ss->near_only ? no_replies.two_ply_odds[0] : replies_to(ss, 4).two_ply_odds[0];
        scores.rows[4] = ss->near_only || own_on(sp.small_out) ? no_replies.two_ply_odds[0] : replies_to(ss, 6).two_ply_odds[0];
        scores.rows[5] = pawn_row[our_pawn];
        scores.rows[6] = own_row[our_pawn];
        int row_count = 7;
        if (is_low_ply(ss->ply)) scores.rows[row_count++] = worker->low_ply_odds[ss->ply][our_pawn];
        if (ss->zone_row) scores.rows[row_count++] = ss->zone_row + int(our_pawn) * 64;
        if (ss->material_row) scores.rows[row_count++] = ss->material_row + int(our_pawn) * 64;
        prefetch_rows(pos, stm, scores.rows, row_count);

        // Nineteen lists of twenty have at most so many moves. They are looked at in one length, with the lowest score in
        // every entry that holds no move or one already picked, since no processor can guess how long a list is
        constexpr int SHORT_LIST = 48;
        constexpr Value NOTHING_HERE = std::numeric_limits<Value>::min();
        MoveStorage<MAX_MOVES> quiet_storage;
        ScoredMove* const quiets = quiet_storage.data();
        std::fill_n(quiets, SHORT_LIST, ScoredMove{MOVE_NONE, 0, NOTHING_HERE});
        ScoredMove* quiet_end = generate<MOVES_QUIETS>(pos, quiets);
        g_stats.quiets_generated += (quiet_end - quiets);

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
        static constexpr std::array SCORERS = {&score_quiets<7>, &score_quiets<8>, &score_quiets<9>, &score_quiets<10>};
        ScoredMove** const to_check_end = SCORERS[row_count - 7](scores, quiets, quiet_end, to_check);
        const Bitboard leaves = (pos.pieces(stm, KNIGHT, BISHOP) & lesser[KNIGHT]) | (pos.pieces(stm, ROOK) & lesser[ROOK])
                              | (pos.pieces(stm, QUEEN) & lesser[QUEEN]);
        escaping = leaves;
        if (leaves)
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if ((leaves & square_bb(it->move.from())) && it->move != tt_move)
                    it->value += LESSER_WORTH[(it->place >> 6) * 2 + 1];
        // The switches of ideas-engines, B, in the order, in thousandths of a unit of the log odds. PushThreat: a pawn that
        // another one holds on its new square and that attacks a piece from there comes sooner by the worth of the best one,
        // as in Viridithas (Cosmo Bobak). HitsHigher: so does a move to a square that the other side does not attack, if it
        // attacks a piece of higher worth from there or, by a knight or the queen, one that nobody defends, or if it brings a
        // rook to their king's file, as in Reckless (Arseniy Surkov). WallPawn: a pawn beside our king comes later while he
        // stands on the first rank, Reckless's too. StructRefute: the last quiet move that cut where the pawns and kings stood
        // like this comes sooner, as in Clover (Luca Metehau). HitsRing: so does a piece that attacks a square beside their
        // king from its new one, and PawnSooner: every pawn, or pawns later, both Clover's. NodeShare: at the first two plies
        // a move comes sooner by its share of the nodes that the node's moves took so far, as in Caissa (Michal Witanowski).
        // SquareVoices joins them (squares_say)
        const bool by_nodes = own_on(sp.node_share) && ss->ply <= 1;
        if (own_on(sp.push_threat) || own_on(sp.hits_higher) || own_on(sp.wall_pawn) || own_on(sp.struct_refute)
            || own_on(sp.hits_ring) || own_side(sp.pawn_sooner) || own_on(sp.square_voices) || by_nodes) {
            static constexpr int PUSH_WORTH[5] = {150, 600, 600, 900, 1200};   // pawn to queen
            const Bitboard our_pawns = pos.pieces(stm, PAWN), majors = pos.pieces(them, ROOK, QUEEN);
            const Bitboard loose = pos.pieces(them) & ~attacked;   // the pieces of the other side that it does not defend
            Bitboard hits[6] = {};
            if (own_on(sp.hits_higher)) {
                hits[PAWN] = pawn_attacks_bb(them, pos.pieces(them, KNIGHT, BISHOP) | majors);
                for (Bitboard b = majors | (loose & pos.pieces(BISHOP)); b;) hits[KNIGHT] |= knight_attacks_bb(pop_lsb(b));
                for (Bitboard b = pos.pieces(them, ROOK); b;) hits[BISHOP] |= bishop_attacks_bb(pop_lsb(b), occ);
                hits[ROOK] = file_bb(file_of(pos.king_sq(them)));
                for (Bitboard b = loose & pos.pieces(BISHOP); b;) hits[QUEEN] |= rook_attacks_bb(pop_lsb(b), occ);
                for (Bitboard b = loose & pos.pieces(ROOK); b;) hits[QUEEN] |= bishop_attacks_bb(pop_lsb(b), occ);
                for (Bitboard& h : hits) h &= ~attacked;
            }
            Bitboard ring[6] = {};   // the squares from which a piece attacks one beside their king
            if (own_on(sp.hits_ring)) {
                for (Bitboard b = king_attacks_bb(pos.king_sq(them)); b;) {
                    const Square s = pop_lsb(b);
                    ring[KNIGHT] |= knight_attacks_bb(s);
                    ring[BISHOP] |= bishop_attacks_bb(s, occ);
                    ring[ROOK] |= rook_attacks_bb(s, occ);
                }
                ring[QUEEN] = ring[BISHOP] | ring[ROOK];
            }
            const Square our_king = pos.king_sq(stm);
            const Bitboard wall = own_on(sp.wall_pawn) && relative_rank(stm, our_king) == RANK_1
                                ? king_attacks_bb(our_king) & our_pawns : 0;
            const Move refutation = own_on(sp.struct_refute) ? refutation_of(worker, pos) : MOVE_NONE;
            for (ScoredMove* it = quiets; it != quiet_end; ++it) {
                const Move m = it->move;
                if (m == tt_move) continue;
                const int kind = it->place >> 6;
                int more = 0;
                if (kind == PAWN && own_on(sp.push_threat) && (pawn_attacks_bb(them, m.to()) & our_pawns)) {
                    const Bitboard targets = pawn_attacks_bb(stm, m.to()) & pos.pieces(them);
                    for (int pt = QUEEN; pt >= PAWN; --pt)
                        if (targets & pos.pieces(PieceType(pt))) {
                            more += PUSH_WORTH[pt];
                            break;
                        }
                }
                if (kind == PAWN) more += own_side(sp.pawn_sooner) * 300;
                if (hits[kind] & square_bb(m.to())) more += 320;
                if (ring[kind] & square_bb(m.to())) more += 250;
                if (wall & square_bb(m.from())) more -= 420;
                if (m == refutation) more += 1000;
                if (by_nodes) more += 3 * node_share_of(worker, pos, m);
                it->value += more * ODDS / 1000 + squares_say(m);
            }
        }
        for (ScoredMove** it = to_check; it != to_check_end; ++it)
            if ((*it)->move != tt_move && pos.see_ge((*it)->move, Value(-ORDER_CHECK_LOSS)))
                (*it)->value += ORDER_CHECK * ODDS / 1000;
        // The moves of the piece that we moved last, in thousandths of a unit of the log odds. TwiceOrder: later, since the
        // same piece twice in a row loses time. BackOrder: later where it goes back to the square it came from
        const int again = -own_side(sp.twice_order) * 400, back = -own_side(sp.back_order) * 700;
        if ((again || back) && has_own_last)
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if (it->move.from() == own_last.to() && it->move != tt_move)
                    it->value += (again + (it->move.to() == own_last.from() ? back : 0)) * ODDS / 1000;

        // Eval-change ordering: a quiet move's change of the raw static eval
        // (the child's, from our side, less the node's) joins its score,
        // clamped to 300 cp, up to 64 moves a node. From depth 11 every
        // child takes part (its hash entry, the eval cache, or a fresh eval). At
        // depths 9 and 10, with the network, only children found in one of the
        // two: a fresh eval costs more there than the order gains. key_after
        // misses a new en passant square, lost castling rights and castling, and
        // a child in check keeps no eval, so those children give none.
        // SmallOut takes out the fresh evals, and from depth 9 on the known ones stay
        const bool eval_order = order_depth >= 11 && !own_on(sp.small_out) && !pos.is_check() && !known_eg
                             && tt_store_eval != VALUE_INFINITE;
        const bool eo_hash_only = !eval_order && order_depth >= 9 && nnue::enabled() && !pos.is_check() && !known_eg
                                  && tt_store_eval != VALUE_INFINITE;
        const bool eo_peek = (eval_order && nnue::enabled()) || eo_hash_only;
        if (eo_peek)
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if (it->move != tt_move && !it->move.is_castling()) {
                    const Key after = pos.key_after(it->move);
                    TT.prefetch(after);
                    prefetch_eval_cache(after);
                }
        if (eval_order || eo_hash_only) {
            int eval_ordered = 0;
            for (ScoredMove* it = quiets; it != quiet_end && eval_ordered < 64; ++it) {
                const Move m = it->move;
                if (m == tt_move || !pos.legal(m, true)) continue;
                Value child = VALUE_INFINITE;
                if (eo_peek && !m.is_castling()) {
                    const Key after = pos.key_after(m);
                    if (const TTEntry* ce = TT.peek(after)) {
                        child = ce->eval();
                        // OrderValue: what a search of the child has said counts in place of its static eval
                        if (own_on(sp.order_value) && ce->bound() != BOUND_NONE && std::abs(int(ce->value())) < VALUE_KNOWN_WIN)
                            child = ce->value();
                    }
                    if (child == VALUE_INFINITE) child = peek_eval_cache(after);
                }
                if (child == VALUE_INFINITE && eval_order && pos.do_move(m)) {
                    child = eval_cached_raw(pos);
                    pos.undo_move(m);
                }
                if (child != VALUE_INFINITE) {
                    ++eval_ordered;
                    it->value += ORDER_EVAL_CP * std::clamp(-int(child) - int(tt_store_eval), -EVAL_ORDER_MAX, EVAL_ORDER_MAX);
                }
            }
        }

        // Pick-best through quiets
        const bool is_short = quiet_end - quiets <= SHORT_LIST;
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            if (stop.load(std::memory_order_relaxed)) break;

            if (quiet_moves_done()) {
                g_stats.lmp_prunes += quiet_end - it;
                // UnrestKeeps: of the moves that the count drops, those are still searched whose last search ended twice as
                // far from their static eval as usual. From depth 3 on, where the node has been searched before
                if (own_on(sp.unrest_keeps) && order_depth >= 3 && node_unrest >= 0) {
                    for (ScoredMove* jt = it; jt != quiet_end; ++jt) TT.prefetch(pos.key_after(jt->move));
                    for (ScoredMove* jt = it; jt != quiet_end && !list_ends; ++jt) {
                        if (stop.load(std::memory_order_relaxed)) break;
                        if (jt->move == tt_move || unrest_of(TT.peek(pos.key_after(jt->move))) < 2 * LMR_UNREST_USUAL) continue;
                        if (search_move(jt->move, true) && !stop.load(std::memory_order_relaxed)) return best_value;
                    }
                }
                break;
            }

            // Pick best remaining
            std::swap(*it, is_short ? *best_scored<SHORT_LIST>(quiets, quiets + SHORT_LIST) : *best_scored(it, quiet_end));
            const int score = it->value;
            it->value = NOTHING_HERE;

            // Skip TT move (already searched in Phase 1)
            if (it->move == tt_move) continue;   // not by its -1 mark: a quiet's history can be -1 too

            // Quiet moves with bad odds come after the losing captures (mstembera in Stockfish, 2024)
            if (score < ORDER_LAST && !losing_done && !own_on(sp.ko_worst_quiets) && losing_captures()) return best_value;

            if (search_move(it->move, true)) {
                if (!stop.load(std::memory_order_relaxed)) {
                    g_stats.pmg_quiet_cutoffs++;
                    return best_value;
                }
            }
            if (list_ends) {
                // FutSee: the quiet move that futility drops is searched all the same if the exchange test lets it, and the
                // list ends behind it, as in Berserk (Jay Honnold). One that was dropped for its log odds drops again
                if (own_on(sp.fut_see) && !stop.load(std::memory_order_relaxed)) {
                    spares_futility = true;
                    --moves_met, --places;
                    const bool cuts = search_move(it->move, true);
                    spares_futility = false;
                    if (cuts && !stop.load(std::memory_order_relaxed)) return best_value;
                }
                break;
            }
        }
    }

    // ========================================
    // PHASE 4: The captures deferred from Phase 2, unless a quiet move with bad odds has called them
    // Search after quiets: many will be pruned by cutoffs from earlier phases
    // ========================================
    if (!losing_done && losing_captures()) return best_value;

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
        // LowDraw: where every move failed low, the node says and stores a value drawn toward alpha, as a cutoff draws its
        // own toward beta, only less. Not in a singular test, since how far its value falls short decides the extension
        if (bound == BOUND_UPPER && !left_out && own_on(sp.low_draw))
            best_value = drawn_toward(best_value, original_alpha, depth + 2);
        // A fail-low node has no best move: every move failed, and the one that
        // failed least is noise. It stores none, so the entry keeps the move an
        // earlier search found (TTEntry::save preserves it).
        if (TT.should_store(tte, found, depth + sp.tt_store_slack))
            tte->save(node_key, value_to_tt(best_value, ss->ply), pv_node, bound, depth,
                      bound == BOUND_UPPER ? MOVE_NONE : best_move_found, tt_store_eval, TT.generation());
        else if (bound == BOUND_EXACT) TT.keep_move(tte, node_key, best_move_found);   // MoveStores
        if (left_out) return best_value;

        // Where every move failed low, the opponent's move that led here held, and its own side's tables learn it. A
        // capture earns a fixed step. A quiet move earns more with the depth and with how much better it did than
        // expected: it came late among its node's searched moves, or the value here lies well below the static eval of
        // this node or of its own. At shallow depth it takes one of those to earn any. The rule is Stockfish's
        // (VoyagerOne, 2015, Michael Chaly, 2023, and Daniel Monroe, 2025)
        const Move prev_move = (ss - 1)->current_move;
        const Piece prev_pc = (ss - 1)->moved_piece;
        if (bound == BOUND_UPPER && prev_move != MOVE_NONE && prev_pc != NO_PIECE) {
            if (prev_move.is_capture()) {
                const PieceType victim = prev_move.is_en_passant() ? PAWN : pos.captured_type();
                if (victim != PT_NONE)
                    teach_capture(worker, ss - 1, prev_pc, prev_move, victim, HELD_CAPTURE);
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
        if (!pv_node && !pos.is_check() && best_value < told_eval && !known_eg
            && abs(best_value) < VALUE_KNOWN_WIN && abs(eval) < VALUE_KNOWN_WIN
            && moves_played > 0 && depth >= 2) {
            teach_corrections(pos, ss, best_value - told_eval, CORRECTION_NOISE_LOW);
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
    const QuietRows rows(w, w->stack, pos.side_to_move());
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
            if (pc != NO_PIECE) score = quiet_history(rows, piece_kind(pc), m).main;
        }

        // NodeShare: a quiet move also by its share of the nodes of the iterations before, up to the range of the history
        if (own_on(SPSAParams::get().node_share) && score < 100000) score += 16 * node_share_of(w, pos, m);
        it->value = score;
    }

    // Stable, so equal scores keep the generation order: std::sort orders ties
    // differently in libc++ and libstdc++, and the trees would differ
    std::stable_sort(moves, end, [](const ScoredMove& a, const ScoredMove& b) {
        return a.value > b.value;
    });
}

// RootTeaches of ideas-own: a quiet move of the root teaches the tables of the quiet moves as the moves of every other node
// do. The node's own part of its chance is what a PV node says of a move at that place
static void teach_at_root(const Position& pos, Move m, bool beat_alpha, int depth, int moves_before) {
    if (m.is_capture() || m.is_promotion()) return;
    Stack* const root = worker->stack;
    Voices v;
    v.apart = rows_apart(root);
    const int odds = odds_of(find_voices(worker, root, pawn_row_of(worker, pos), own_row_of(worker, root, pos, depth),
                                         pos.piece_on(m.from()), m, v))
                   + worker->node_odds.place[pos.is_check() ? 5 : 2][std::clamp(depth, 1, 16) - 1][band_of(moves_before)];
    const int error = (beat_alpha ? 4096 : 0) - chance(odds);
    if (std::abs(error) >= LEAST_ERROR) teach_voices(v, error, lesson_weight(beat_alpha, std::max(depth, 1)));
}

// PvTeaches of ideas-own: when an iteration ends, the quiet moves of its best line teach the tables as moves that beat
// alpha, each where so many plies were left. The line comes from the hash table, up to eight plies of it
static void teach_best_line(Position& pos, Move first, int depth) {
    Move line[8];
    int plies = 0;
    for (Move m = first; plies < 8 && depth > plies && m != MOVE_NONE && pos.legal(m);) {
        Stack* const ss = worker->stack + plies;
        const Piece mover = pos.piece_on(m.from());
        if (!m.is_capture() && !m.is_promotion()) teach_success(worker, ss, pos, m, depth - plies, 100);
        note_move(worker, ss, pos.is_check(), m, mover);
        if (!pos.do_move(m)) break;
        line[plies++] = m;
        const TTEntry* const entry = pos.is_draw() ? nullptr : TT.peek(pos.table_key());
        m = entry ? entry->move() : MOVE_NONE;
    }
    while (plies > 0) pos.undo_move(line[--plies]);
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

// How far the first window of an iteration reaches on both sides of the last score. AspSquare of ideas-engines: 9, and more
// by the square of the score, since a large score moves more from one iteration to the next. Known from PlentyChess,
// Obsidian, Stormphrax, Reckless, Alexandria, Clover and Astra
static int first_window(Value last) {
    const SPSAParams& sp = SPSAParams::get();
    return own_on(sp.asp_square) ? std::min(9 + int(last) * int(last) / 10000, 400) : sp.aspiration_delta;
}

// One root iteration at `depth`: the aspiration loop around a root PVS. The
// main thread and every helper run it, so a helper's hash entries are the ones
// the main thread probes for.
static RootIteration root_iteration(Position& pos, ScoredMove* moves, ScoredMove* end, int depth,
                                    Value alpha, Value beta, int aspiration_delta) {
    RootIteration r;
    int fail_high_streak = 0;
    know_places(worker, worker->stack, pos);   // the root's own rows, for the lessons of its moves (ideas-own)
    iter_depth = depth;
    sel_depth = 0;
    while (true) {
        // Of the small windows of AspSquare only those as wide as the usual first one count, for the full window below and
        // for the clock
        if (aspiration_delta >= SPSAParams::get().aspiration_delta) r.aspiration_attempts++;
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
        // RootDropFirst: from the first fail high on, as in Obsidian (Gabriele Lombardo), Alexandria and Stockfish
        const int free_fails = own_on(SPSAParams::get().root_drop_first) ? 0 : 1;
        int asp_depth = depth - 1 - std::clamp(fail_high_streak - free_fails, 0, 3);
        // A run of fail highs never takes the re-search below depth 1 (the
        // depth-1 iteration itself searches the root's children at depth 0)
        asp_depth = std::max(asp_depth, std::min(depth - 1, 1));

        // The nodes at ply 0 read the cutoffs of ply 1 and count their own null moves that cut, which every other node
        // clears for the nodes below it
        worker->stack[2].cutoff_count = 0;
        worker->stack[1].null_cuts = 0;
        worker->stack[1].null_fails = worker->stack[1].rfp_cuts = 0;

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
            const uint64_t own_nodes_before = local_nodes;   // NodeShare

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
                // RootLmr of ideas-own: half a ply less, or half a ply more
                const int r = log_table[std::min(depth, 255)] * log_table[std::min(rank, 255)]
                            + RANK_OFFSET - RANK_PV_NODE + RANK_ON_PV
                            + LMR_OFFSET - LMR_ON_PV - LMR_PV_NODE - LMR_RANK * rank
                            - own_side(SPSAParams::get().root_lmr) * LMR_PLY / 2;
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
            if (own_on(SPSAParams::get().root_teaches))
                teach_at_root(pos, it->move, value > running_alpha, asp_depth, root_moves_searched);
            root_moves_searched++;

            // No clock check here: it would throw away the move just finished.
            // The check at the top of the loop stops before the next one.

            // Track node effort per root move
            uint64_t nodes_spent_on_move = nodes.load(std::memory_order_relaxed) - nodes_before_move;
            if (own_on(SPSAParams::get().node_share))
                for (const Move whose : {it->move, MOVE_NONE})
                    add_nodes(worker, node_count_key(pos, whose), local_nodes - own_nodes_before);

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
            // AspThree: three quarters of the way down, or only a quarter. Known from Stockfish (CSTENTOR, 2025)
            const int down = 2 + own_side(SPSAParams::get().asp_three);   // quarters
            beta = Value((down * int(alpha) + (4 - down) * int(beta)) / 4);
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
            // AspNarrow: the lower end follows to just below the bound that was beaten, so the window does not grow with
            // every fail high. Known from Stockfish (nicolasduhamel, 2025)
            if (own_on(SPSAParams::get().asp_narrow)) alpha = std::max(alpha, Value(beta - aspiration_delta));
            beta = std::min(Value(VALUE_INFINITE),
                            Value(r.best_value + aspiration_delta));
            aspiration_delta += aspiration_delta / 2;
        } else {
            // Score inside window: accept result
            if (own_on(SPSAParams::get().pv_teaches)) teach_best_line(pos, r.best_move, depth);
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
    if (own_on(SPSAParams::get().node_share))
        std::fill(std::begin(w->node_counts), std::end(w->node_counts), SearchWorker::NodeCount{});
    std::memset(w->low_ply_odds, 0, sizeof(w->low_ply_odds));
    // The large tables of ideas-own, empty until their switch is on
    const SPSAParams& sp = SPSAParams::get();
    if (own_on(sp.material_odds) && w->material_odds.empty()) w->material_odds.reset(MATERIAL_ROWS);
    if (own_on(sp.reply_squares) && w->reply_squares.empty()) w->reply_squares.reset(SQUARES_ROWS);
    if (own_on(sp.take_own) && w->take_own.empty()) w->take_own.reset(TAKE_ROWS);
    if (own_on(sp.own_history) && w->own_history.empty()) w->own_history.reset(OWN_ROWS);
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

    // Initialize stack
    for (int i = -SearchWorker::BEFORE_ROOT; i < MAX_PLY_PLUS_6; ++i) {
        w->stack[i].ply = i - 1;
        w->stack[i].current_move = MOVE_NONE;
        w->stack[i].moved_piece = NO_PIECE;
        w->stack[i].replies = &no_replies;
        w->stack[i].squares_row = nullptr;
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
        const int aspiration_delta = first_window(prev_value);
        lean_on_score(pos_copy, prev_value);   // Optimism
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

    // The search stack: stack[0] is the root's entry at ply -1 (it holds the
    // root move being searched), stack[1] the root moves' children at ply 0
    for (int i = -SearchWorker::BEFORE_ROOT; i < MAX_PLY_PLUS_6; ++i) {
        worker->stack[i].ply = i - 1;
        worker->stack[i].current_move = MOVE_NONE;
        worker->stack[i].moved_piece = NO_PIECE;
        worker->stack[i].replies = &no_replies;
        worker->stack[i].squares_row = nullptr;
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
    helpers_running = true;
    helper_threads.resize(num_threads - 1);   // ends those a lower Threads leaves over
    for (int i = 1; i < num_threads; ++i) {
        std::unique_ptr<SearchThread>& thread = helper_threads[i - 1];
        if (!thread) thread = std::make_unique<SearchThread>();
        auto copy = std::make_shared<Position>(pos);
        thread->run([copy, i] { helper_thread_func(*copy, i); });
    }

    begin_worker_search(worker);

    // Counter-move and continuation histories are not aged: the gravity update
    // decays them within each search.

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
        int aspiration_delta = first_window(best_value);
        lean_on_score(pos, best_value);   // Optimism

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
            TTEntry* root_tte = TT.probe(pos.table_key(), root_found);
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
        TTEntry* pv_tte = TT.probe(pv_pos.table_key(), found);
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
        std::memset(w->corrections, 0, sizeof(w->corrections));
        std::memset(w->move_corrections, 0, sizeof(w->move_corrections));
    };
    if (main_search_worker) clear(main_search_worker);
    for (SearchWorker* w : helper_workers)
        if (w) clear(w);
}

void clear_search_history() {
    auto clear = [](SearchWorker* w) {
        std::memset(w->history, 0, sizeof(w->history));
        std::memset(w->capture_history, 0, sizeof(w->capture_history));
        std::memset(w->defended_captures, 0, sizeof(w->defended_captures));
        for (auto& side : w->refutations) std::fill(std::begin(side), std::end(side), MOVE_NONE);
        std::memset(w->square_odds, 0, sizeof(w->square_odds));
        std::memset(w->replies.data(), 0, w->replies.size() * sizeof(ReplyRows));
        std::memset(w->pawn_odds.data(), 0, w->pawn_odds.size() * sizeof(PieceToHistory));
        std::memset(w->own_odds.data(), 0, w->own_odds.size() * sizeof(PieceToHistory));
        std::memset(w->move_odds, 0, sizeof(w->move_odds));
        std::memset(w->low_ply_odds, 0, sizeof(w->low_ply_odds));
        std::memset(w->zone_odds, 0, sizeof(w->zone_odds));
        std::memset(w->threat_history, 0, sizeof(w->threat_history));
        if (!w->take_own.empty()) std::memset(w->take_own.data(), 0, w->take_own.size() * sizeof(TakeToHistory));
        if (!w->own_history.empty()) std::memset(w->own_history.data(), 0, w->own_history.size() * sizeof(TypeToHistory));
        if (!w->material_odds.empty())
            std::memset(w->material_odds.data(), 0, w->material_odds.size() * sizeof(PieceToHistory));
        if (!w->reply_squares.empty())
            std::memset(w->reply_squares.data(), 0, w->reply_squares.size() * sizeof(TypeToHistory));
        w->node_odds = NodeOdds();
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

// Tuning only: after an option changed a constant (tune.h)
void constants_changed() {
    for (int i = 1; i < 256; ++i) log_table[i] = int(RANK_LOG / 100.0 * std::log(double(i)));
    for (int i = 0; i < 6; ++i) LESSER_WORTH[2 * i + 1] = ORDER_LESSER[i] * ODDS / 1000;
}

} // namespace luminex
