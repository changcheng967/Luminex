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
// The depth of the root iteration this thread is searching (root_iteration sets it)
static thread_local int iter_depth = 1;
// The best line of the last finished iteration, as it was printed, and no moves before the first one (follow_pv)
static thread_local Move followed_line[64] = {};
// Whether the iteration before this thread's current one, from depth 8 on, scored a decided game (DECIDED_GAME). The first
// scores swing too far to tell
static thread_local bool decided_game = false;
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
// before comes twice at the most. Nor may it come from another position, whose entry hardly ever has a move that is legal
// here (TTCluster)
inline bool hash_value_stands(const Position& pos, const TTEntry& entry) {
    const int size = std::abs(int(entry.value()));
    return size < VALUE_TB_WIN_IN_MAX_PLY
        || (size >= VALUE_MATE_IN_MAX_PLY && VALUE_MATE - size + pos.halfmove_clock() <= 100 && !pos.repeated_since_zeroing()
            && (entry.move() == MOVE_NONE || pos.legal(entry.move())));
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
    int rank[MAX_MOVES];
    int how = 2;
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
        rank[i] = -2 * TB_SURE;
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
        rank[i] = dtz > 0 ? (dtz + clock <= 99 && !repeated ? TB_SURE : TB_SURE / 2 - (dtz + clock))
                : dtz < 0 ? (-dtz * 2 + clock < 100 ? -TB_SURE : -TB_SURE / 2 + (-dtz + clock))
                          : 0;
    }
    if (!ok) {
        how = 1;
        ok = true;
        for (int i = 0; i < n && ok; ++i) {
            rank[i] = -2 * TB_SURE;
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

// The correction history (from Stash): six tables learn the eval errors tied to one
// part of the position each, and their sum corrects the eval (teach_correction
// says how they learn). It began in Caissa (Michal Witanowski, 2023), the keys by
// the minor and by the major pieces in Sirius and those by the pieces of one side
// in Starzix. The errors are side-to-move relative, so each table keeps
// one half per side to move, or opposite errors would cancel in one entry.
// An entry is one word, read and written whole: its value in 1/256 centipawns in
// the upper half, then a byte that says how unsure the value is (variance_of, 0 for
// an entry never taught), then a byte of the key, which tells the entry's own
// positions from the others that share it. For those it counts as empty.
// The lab builds the tables in other sizes too (the compiler's -D)
#ifndef LAB_CORRECTION_BITS
#define LAB_CORRECTION_BITS 12
#endif
#ifndef LAB_OWN_ROWS
#define LAB_OWN_ROWS 8192
#endif
constexpr int CORRECTION_BITS = LAB_CORRECTION_BITS;   // of the key find the entry, and the next 8 are kept in it
struct CorrectionTable {
    uint32_t data[2][1 << CORRECTION_BITS] = {};  // [side to move][key]
};
constexpr int PAIR_BITS = 16;   // and as many for the tables by pairs of moves (corr_pairs)
struct PairTable {
    uint32_t data[2][1 << PAIR_BITS] = {};
};

constexpr int REPLY_ROWS = 4 * 12 * 64;   // the earlier moves told apart: their kind (note_move), piece and destination
constexpr int PAWN_ROWS = 8192;           // the pawn structures told apart, by the low bits of their key
constexpr int OWN_ROWS = LAB_OWN_ROWS;    // and the placements of a side's king and pieces, by those of theirs
using PieceToHistory = int16_t[12][64];   // a history by the piece that moves and its destination

// The key's low bits choose the slot and its high half tells the position, so an
// entry is 8 bytes and the cache half a megabyte.
struct EvalCacheEntry {
    uint32_t check;
    int32_t value;
};
constexpr int EVAL_CACHE_SIZE = 65536;

// A bound that holds on one line alone, with the position above its own on whose repetition it counts (path_line)
struct LineBound {
    uint64_t key = 0, above = 0;
    int16_t value = 0;
    uint8_t depth = 0, bound = 0;
};
constexpr int LINE_BOUNDS = 1 << 15;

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

// Per-thread search state for lazy SMP
struct SearchWorker {
    // The search stack. stack[0] is the root's entry at ply -1, stack[1] that of the root moves' children at ply 0. The
    // entries before the root's hold the game's last moves, and two more hold none, since a node looks two plies back
    static constexpr int BEFORE_ROOT = PLAYED_MOVES + 2;
    Stack stack_room[BEFORE_ROOT + MAX_PLY + 6];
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
    LargeArray<PairTable> pair_corrections;   // the other side's last move with the own one two plies back, and four
    LargeArray<int16_t> yardstick;   // corr_rule's four tables, each by the side to move and 16 bits of its key
    LargeArray<LineBound> line_bounds;   // by the low bits of the node's key
    // The other tables that hold log odds, which start at 0 (teach_voices):
    // by the side to move and the move's squares, at plies 1 to 3 (index 0
    // unused, emptied before every search), and what the node itself says.
    int16_t move_odds[2][64][64] = {};
    int16_t low_ply_odds[4][12][64] = {};
    NodeOdds node_odds;
    // What each root move, by its squares, was worth when it was last searched. Emptied before every search
    int16_t root_value[64][64];
    // The depth of the last iteration in which each root move led, 0 for one that never did
    int16_t root_led[64][64];
    // How far the root's score has moved from iteration to iteration lately, -1 before it has. Forgotten before every search
    int score_step;
    // In correction_keys' order, 32 KiB each. Per worker: shared, every thread
    // would write six of their lines a node.
    CorrectionTable corrections[6];
    // Per worker: shared, every miss write would bounce cache lines across
    // threads, and the TT already shares evals between threads. It keeps its
    // entries from one search to the next (clear_learned clears it).
    EvalCacheEntry eval_cache[EVAL_CACHE_SIZE] = {};
    // Ply below which null moves are banned while a null-move verification
    // search is running (0 = no ban)
    int nmp_disabled_ply = 0;

    SearchWorker() {
        replies.reset(REPLY_ROWS);
        pawn_odds.reset(PAWN_ROWS);
        own_odds.reset(OWN_ROWS);
        pair_corrections.reset(14);   // two by pairs of moves, six by shapes (LOCAL_SHAPES), six more (SET_KEYS)
        yardstick.reset(4 * 2 * 65536);
        line_bounds.reset(LINE_BOUNDS);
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
// Every check is odd, so a slot never written, which holds 0, matches no position.
inline Value cached_evaluate(const Position& pos) {
    const uint64_t key = pos.key();
    EvalCacheEntry& e = worker->eval_cache[uint32_t(key) & (EVAL_CACHE_SIZE - 1)];
    const uint32_t check = uint32_t(key >> 32) | 1u;
    if (e.check != check) {
        e.value = int32_t(evaluate(pos)) * SPSAParams::get().eval_scale / 1000;
        if (const int spread = SPSAParams::get().eval_noise) {
            const auto h = uint32_t((key * 0xD6E8FEB86659FD93ULL) >> 32);
            e.value += int32_t((int64_t(h >> 12) - (1 << 19)) * spread * 1732 / (1000LL << 19));
        }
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

// The keys of the last move with the one two plies before it and with the one four plies back, which are the own side's
// last two or three (corr_pairs). 0 where a move is missing: after a pass, and before the game's known ones
inline std::array<uint64_t, 2> pair_keys(const Stack* ss) {
    const auto named = [](const Stack* of) -> uint64_t {
        return of->moved_piece == NO_PIECE ? 0 : 1 + uint64_t(int(of->moved_piece) * 64 + int(of->current_move.to()));
    };
    const uint64_t last = named(ss - 1), two_back = named(ss - 2), four_back = named(ss - 4);
    const auto joined = [&](uint64_t other) -> uint64_t {
        return last && other ? (last * 1024 + other) * 0x9E3779B97F4A7C15ULL >> 24 : 0;   // the product's upper bits
    };
    return {joined(two_back), joined(four_back)};
}
// The shapes that the correction learns by (corr_local), as keys: what stands on the nine squares around the last move, and
// around the own side's move before it (local_own). A network errs again where the same shape comes up, as KataGo's search
// learns for Go by the 5 x 5 points around the last move. With local_links, ours, a shape is the men that bear on the square,
// the man on it and those that he attacks, since a chess piece works along its moves and not on its neighbours. Then the last
// move's shape together with the own move before it (local_joint), the nine squares around each king, the mover's own first
// (local_kings), and the shape around the other side's move before (local_third). 0 where the move is missing
constexpr int LOCAL_SHAPES = 6;
inline std::array<uint64_t, LOCAL_SHAPES> local_keys(const Position& pos, const Stack* ss) {
    const SPSAParams& sp = SPSAParams::get();
    const auto mixed = [](uint64_t key) -> uint64_t { return key * 0x9E3779B97F4A7C15ULL >> 24; };
    const auto around = [&](Square middle) -> uint64_t {
        const int file = int(middle) & 7, rank = int(middle) >> 3;
        uint64_t key = sp.local_place ? uint64_t(middle) + 1 : 65;
        for (int r = rank - 1; r <= rank + 1; ++r)
            for (int f = file - 1; f <= file + 1; ++f)
                key = key * 14 + (((r | f) & ~7) ? 13 : int(pos.piece_on(Square(r * 8 + f))));   // 13: off the board
        return mixed(key);
    };
    const auto linked = [&](Square middle) -> uint64_t {
        const Piece man = pos.piece_on(middle);
        Bitboard men = pos.attackers_to(middle) | square_bb(middle);
        if (man != NO_PIECE)
            men |= piece_type_of(man) == PAWN ? pawn_attacks_bb(piece_color(man), middle)
                                              : attacks_bb(piece_type_of(man), middle, pos.pieces());
        uint64_t key = uint64_t(middle) + 1;
        for (men &= pos.pieces(); men;) {
            const Square s = pop_lsb(men);
            key ^= Zobrist::psq[pos.piece_on(s)][s];
        }
        return mixed(key);
    };
    const auto shape = [&](const Stack* of) -> uint64_t {
        if (of->moved_piece == NO_PIECE) return 0;
        return sp.local_links ? linked(of->current_move.to()) : around(of->current_move.to());
    };
    const Color stm = pos.side_to_move();
    const Stack* const own = ss - 2;
    const uint64_t last = shape(ss - 1);
    const uint64_t own_move = uint64_t(int(own->moved_piece) * 64 + int(own->current_move.to())) + 1;
    return {last, sp.local_own ? shape(own) : 0,
            sp.local_joint && last && own->moved_piece != NO_PIECE ? mixed(last ^ own_move << 40) : 0,
            sp.local_kings ? around(pos.king_sq(stm)) : 0, sp.local_kings ? around(pos.king_sq(~stm)) : 0,
            sp.local_third ? shape(ss - 3) : 0};
}
inline uint32_t& local_entry(int shape, Color stm, uint64_t key) {
    return worker->pair_corrections[2 + shape].data[stm][key & ((1 << SPSAParams::get().local_bits) - 1)];
}

// The dearest of the other side's men that hangs: a cheaper man attacks it, or any man while nothing guards it. Its type and
// square as a number, or 999 where none hangs
inline uint64_t hanging_man(const Position& pos) {
    const Color us = pos.side_to_move(), them = ~us;
    const auto hits = [&](Color side, PieceType pt) {
        Bitboard squares = 0;
        for (Bitboard from = pos.pieces(side, pt); from;) squares |= attacks_bb(pt, pop_lsb(from), pos.pieces());
        return squares;
    };
    const Bitboard pawn_hits = pawn_attacks_bb(us, pos.pieces(us, PAWN)), minor_hits = hits(us, KNIGHT) | hits(us, BISHOP);
    const Bitboard rook_hits = hits(us, ROOK);
    const Bitboard any_hits = pawn_hits | minor_hits | rook_hits | hits(us, QUEEN) | king_attacks_bb(pos.king_sq(us));
    const Bitboard guarded = pawn_attacks_bb(them, pos.pieces(them, PAWN)) | hits(them, KNIGHT) | hits(them, BISHOP)
                           | hits(them, ROOK) | hits(them, QUEEN) | king_attacks_bb(pos.king_sq(them));
    const Bitboard queens = pos.pieces(QUEEN), hangs = pos.pieces(them) & ~pos.pieces(KING)
        & ((pawn_hits & ~pos.pieces(PAWN)) | (minor_hits & (pos.pieces(ROOK) | queens)) | (rook_hits & queens) | (any_hits & ~guarded));
    for (const PieceType pt : {QUEEN, ROOK, BISHOP, KNIGHT, PAWN})
        if (Bitboard of = hangs & pos.pieces(pt)) return 1 + uint64_t(pt) * 64 + uint64_t(pop_lsb(of));
    return 999;
}
// More keys that the correction may learn by, chosen out of some sixty by a judge outside the search (branch key-lab). Each
// has its bit in corr_set. 1: what stands on the 5 x 5 squares around the own side's last move. 2 and 4: the men linked to
// the square of the other side's last move, and to that of the own one before it (local_keys). 8: hanging_man. 16 and 32:
// what stands on the nine squares around the last move, and around the own one before it. 0 where a key is missing
constexpr int SET_KEYS = 6, SET_HANGING = 3;
inline std::array<uint64_t, SET_KEYS> set_keys(const Position& pos, const Stack* ss) {
    const int set = SPSAParams::get().corr_set;
    const auto mixed = [](uint64_t key) -> uint64_t { return key * 0x9E3779B97F4A7C15ULL >> 24; };
    const bool last = (ss - 1)->moved_piece != NO_PIECE, own = (ss - 2)->moved_piece != NO_PIECE;
    const auto around = [&](const Stack* of, int reach) -> uint64_t {
        const Square middle = of->current_move.to();
        const int file = int(middle) & 7, rank = int(middle) >> 3;
        uint64_t key = uint64_t(middle) + 1;
        for (int r = rank - reach; r <= rank + reach; ++r)
            for (int f = file - reach; f <= file + reach; ++f)
                key = (key ^ (((r | f) & ~7) ? 13 : uint64_t(pos.piece_on(Square(r * 8 + f))))) * 0x100000001B3ULL;
        return mixed(key);
    };
    const auto linked = [&](const Stack* of) -> uint64_t {
        const Square middle = of->current_move.to();
        const Piece man = pos.piece_on(middle);
        Bitboard men = pos.attackers_to(middle) | square_bb(middle);
        if (man != NO_PIECE)
            men |= piece_type_of(man) == PAWN ? pawn_attacks_bb(piece_color(man), middle)
                                              : attacks_bb(piece_type_of(man), middle, pos.pieces());
        uint64_t key = uint64_t(middle) + 1;
        for (men &= pos.pieces(); men;) {
            const Square s = pop_lsb(men);
            key ^= Zobrist::psq[pos.piece_on(s)][s];
        }
        return mixed(key);
    };
    return {(set & 1) && own ? around(ss - 2, 2) : 0, (set & 2) && last ? linked(ss - 1) : 0, (set & 4) && own ? linked(ss - 2) : 0,
            (set & 8) ? mixed(hanging_man(pos)) : 0, (set & 16) && last ? around(ss - 1, 1) : 0, (set & 32) && own ? around(ss - 2, 1) : 0};
}
inline uint32_t& set_entry(int i, Color stm, uint64_t key) {
    return worker->pair_corrections[2 + LOCAL_SHAPES + i].data[stm][key & ((1 << SPSAParams::get().set_bits) - 1)];
}
inline uint32_t& pair_entry(int table, Color stm, uint64_t key) {
    return worker->pair_corrections[table].data[stm][key & ((1 << PAIR_BITS) - 1)];
}
inline uint8_t pair_tag(uint64_t key) { return uint8_t(key >> PAIR_BITS); }

// The yardstick's entries of a position (corr_rule), within +- 1024, and what a full one adds to the eval, in our centipawns
// (one of Stockfish's units is 2.33 of ours, the scale at which its search plays best on our evaluation)
constexpr int YARD_WORTH[4] = {188, 160, 203, 203};
constexpr int YARD_STEP[4] = {128, 156, 178, 178};   // and how fast each learns, 128ths
inline std::array<int16_t*, 4> yard_entries(const Position& pos) {
    const uint64_t keys[4] = {pos.pawn_key(), pos.minor_key(), pos.nonpawn_key(WHITE), pos.nonpawn_key(BLACK)};
    std::array<int16_t*, 4> entries;
    for (int i = 0; i < 4; ++i)
        entries[i] = &worker->yardstick[size_t((i * 2 + int(pos.side_to_move())) * 65536) + size_t(keys[i] & 65535)];
    return entries;
}
inline void teach_yardstick(const Position& pos, int error, int depth) {
    const int bonus = std::clamp(error * 43 * depth / 800, -256, 256);
    const std::array<int16_t*, 4> entries = yard_entries(pos);
    for (int i = 0; i < 4; ++i) {
        const int step = bonus * YARD_STEP[i] / 128;
        *entries[i] = int16_t(*entries[i] + step - *entries[i] * std::abs(step) / 1024);
    }
}

// What the correction history adds to the position's eval, 200 centipawns at the most. The tables by pairs of moves speak
// only where the line is known (ss)
inline int get_total_correction(const Position& pos, const Stack* ss = nullptr) {
    if (SPSAParams::get().corr_rule) {
        const std::array<int16_t*, 4> entries = yard_entries(pos);
        int sum = 0;
        for (int i = 0; i < 4; ++i) sum += *entries[i] * YARD_WORTH[i];
        return sum * SPSAParams::get().corr_pct / 102400;
    }
    const std::array<uint64_t, 6> keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    int sum = 0;
    for (int i = 0; i < 6; ++i) {
        const uint32_t entry = correction_entry(tables[i], stm, keys[i]);
        sum += uint8_t(entry) == correction_tag(keys[i]) ? int32_t(entry) >> 16 : 0;
    }
    if (SPSAParams::get().corr_pairs && ss) {
        const std::array<uint64_t, 2> pairs = pair_keys(ss);
        for (int i = 0; i < 2; ++i)
            if (const uint32_t entry = pairs[i] ? pair_entry(i, stm, pairs[i]) : 0; uint8_t(entry) == pair_tag(pairs[i]))
                sum += int32_t(entry) >> 16;
    }
    if (SPSAParams::get().corr_local && ss) {
        const std::array<uint64_t, LOCAL_SHAPES> shapes = local_keys(pos, ss);
        for (int i = 0; i < LOCAL_SHAPES; ++i)
            if (const uint32_t entry = shapes[i] ? local_entry(i, stm, shapes[i]) : 0; uint8_t(entry) == pair_tag(shapes[i]))
                sum += int32_t(entry) >> 16;
    }
    if (SPSAParams::get().corr_set && ss) {
        const std::array<uint64_t, SET_KEYS> more = set_keys(pos, ss);
        for (int i = 0; i < SET_KEYS; ++i)
            if (const uint32_t entry = more[i] ? set_entry(i, stm, more[i]) : 0; uint8_t(entry) == pair_tag(more[i]))
                sum += int32_t(entry) >> 16;
    }
    const int most = SPSAParams::get().corr_wide ? 400 : SPSAParams::get().corr_sum;
    return std::clamp(sum * SPSAParams::get().corr_pct / 25600, -most, most);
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
inline void teach_correction(const Position& pos, const Stack* ss, int error, int noise) {
    constexpr int NEW = variance_of(spread_of(CORRECTION_NEW * 16));
    const SPSAParams& sp = SPSAParams::get();
    const int MOST = (sp.corr_wide ? 126 : sp.corr_most) * 256;
    error = std::clamp(error, -sp.corr_lesson, sp.corr_lesson);
    noise = noise * sp.corr_noise / 100;
    const std::array<uint64_t, 6> keys = correction_keys(pos);
    CorrectionTable* const tables = worker->corrections;
    const Color stm = pos.side_to_move();
    constexpr int ALL_KEYS = 6 + 2 + LOCAL_SHAPES + SET_KEYS;
    uint32_t* entries[ALL_KEYS];
    uint8_t tags[ALL_KEYS];
    int values[ALL_KEYS], variances[ALL_KEYS], limits[ALL_KEYS], leaks[ALL_KEYS];
    int total = noise * 16, count = 0;
    const auto take = [&](uint32_t& entry, uint8_t tag, int fresh) {
        const bool known = uint8_t(entry) == tag && uint8_t(entry >> 8) != 0;
        entries[count] = &entry;
        tags[count] = tag;
        limits[count] = MOST;
        leaks[count] = sp.corr_leak;
        values[count] = known ? int32_t(entry) >> 16 : 0;
        variances[count] = known ? variance_of(uint8_t(entry >> 8)) : fresh;
        total += variances[count++];
    };
    for (int i = 0; i < 6; ++i) take(correction_entry(tables[i], stm, keys[i]), correction_tag(keys[i]), NEW);
    if (sp.corr_pairs) {
        const std::array<uint64_t, 2> pairs = pair_keys(ss);
        for (int i = 0; i < 2; ++i)
            if (pairs[i]) take(pair_entry(i, stm, pairs[i]), pair_tag(pairs[i]), variance_of(spread_of(sp.corr_pairs * 16)));
    }
    if (sp.corr_local) {
        const std::array<uint64_t, LOCAL_SHAPES> shapes = local_keys(pos, ss);
        for (int i = 0; i < LOCAL_SHAPES; ++i)
            if (shapes[i]) take(local_entry(i, stm, shapes[i]), pair_tag(shapes[i]), variance_of(spread_of(sp.corr_local * 16)));
    }
    if (sp.corr_set) {
        const std::array<uint64_t, SET_KEYS> more = set_keys(pos, ss);
        for (int i = 0; i < SET_KEYS; ++i) {
            if (!more[i]) continue;
            take(set_entry(i, stm, more[i]), pair_tag(more[i]), variance_of(spread_of(sp.set_new * 16)));
            if (i == SET_HANGING) limits[count - 1] = sp.hang_most * 256, leaks[count - 1] = sp.hang_leak;
        }
    }
    const int64_t per_variance = 0xFFFFFFFFu / uint32_t(total);   // one division for all shares
    for (int i = 0; i < count; ++i) {
        const int64_t share = (variances[i] * per_variance) >> 16;   // of the miss, in 65536ths
        const int step = int((share * (error * 256 - values[i] * leaks[i] / 100) + 32768) >> 16);
        const int value = std::clamp(values[i] + step, -limits[i], limits[i]);
        const uint8_t spread = spread_of(variances[i] - int((share * variances[i]) >> 16) + sp.corr_drift);
        *entries[i] = uint32_t(value) << 16 | uint32_t(spread) << 8 | tags[i];
    }
}

// Thread-local node counter to avoid atomic overhead on every node
static thread_local uint64_t local_nodes = 0;
static thread_local uint64_t last_reported_nodes = 0;

// Adds the nodes that this thread has not reported yet to every thread's sum
static void report_nodes() {
    nodes.fetch_add(local_nodes - last_reported_nodes, std::memory_order_relaxed);
    last_reported_nodes = local_nodes;
}

static constexpr int LMR_PLY = 1024;   // a ply in the units of the reductions
// The logarithms of the depth and of a move's rank, whose product the rank
// reduction starts from (the chessprogramming wiki's late move reductions)
static const std::array<int, MAX_MOVES> log_table = [] {
    std::array<int, MAX_MOVES> t{};
    for (int i = 1; i < MAX_MOVES; ++i)
        t[i] = int(RANK_LOG / 100.0 * std::log(double(i)));
    return t;
}();

// The main history entry of a move by piece pc
inline int16_t& main_history(SearchWorker* w, Piece pc, Move m) {
    return w->history[int(piece_color(pc))][int(m.from())][int(m.to())];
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

// What is known of the moves after the one made `back` plies before the node of ss, which may be one of the game's
// (begin_worker_search), and zeros where there was none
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
    if (ReplyRows& r = replies_to(ss, 6); &r != &no_replies && SPSAParams::get().reply_six)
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
// pawn structure (Michael Chaly, 2023, after Seer) are Stockfish's. The table by our own king and pieces is ours: a move
// that worked while they stood so will often work again while they stand so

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
inline int find_voices(SearchWorker* w, const Stack* ss, PieceToHistory& pawn_row, PieceToHistory& own_row, Piece pc,
                       Move m, Voices& v) {
    const int to = int(m.to()), place = int(piece_type_of(pc)) * 64 + to, of_piece = int(pc) * 64 + to;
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
    add(5, SPSAParams::get().pawn_table ? &pawn_row[0][0] + of_piece : &no_replies.two_ply_odds[0][0] + place);
    add(6, &own_row[0][0] + of_piece);
    add(7, ss->ply >= 1 && ss->ply <= SPSAParams::get().low_plies ? &w->low_ply_odds[ss->ply][0][0] + of_piece
                                        : &no_replies.two_ply_odds[0][0] + place);
    return sum;
}

// The plies that so many points of a quiet move's log odds add to the depth it is judged at in a node of that depth: the
// quotient, rounded toward 0, by a multiplier for each depth, since a division takes the processor many times longer. It
// is exact while the points times what the multiplier is too large by stay below 2^32
inline int plies_of_odds(int points, int depth) {
    static constexpr auto POINTS_A_PLY = [](int n) { return QUIET_ODDS_PLY + QUIET_ODDS_CURVE * (n - 9) * (n - 8); };
    static constexpr std::array<int64_t, QUIET_ODDS_DEPTH_MAX + 1> MULTIPLIER = [] {
        std::array<int64_t, QUIET_ODDS_DEPTH_MAX + 1> t{};
        for (int n = 0; n <= QUIET_ODDS_DEPTH_MAX; ++n) t[n] = (int64_t(1) << 32) / POINTS_A_PLY(n) + 1;
        return t;
    }();
    static_assert((int64_t(Voices::COUNT) * 32768 * QUIET_ODDS / 100 + QUIET_ODDS_OFFSET)
                  * std::max(POINTS_A_PLY(0), POINTS_A_PLY(QUIET_ODDS_DEPTH_MAX)) < int64_t(1) << 32);
    return int(points * MULTIPLIER[std::min(depth, QUIET_ODDS_DEPTH_MAX)] >> 32) + (points < 0);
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
    weight = weight * SPSAParams::get().lesson_rate / 100;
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

// The lesson of the static eval, by the change that the move of v made to it, seen from the side that moved
inline void teach_by_eval(const Voices& v, int change) {
    const int error = chance(std::clamp(change + LESSON_EVAL_OFFSET, -1000, 1000) * 65536 / LESSON_EVAL_UNIT)
                    - chance(odds_of(v.sum()));
    if (std::abs(error) >= LEAST_ERROR) teach_voices(v, error, 64 * SPSAParams::get().lesson_eval / 100);
}

// What the node says of one move beside the moves' tables: an entry of each of its small tables
struct NodeVoices {
    int32_t* entry[5];
    int sum() const { return *entry[0] + *entry[1] + *entry[2] + *entry[3] + *entry[4]; }
};

// The lesson of a search: whether the move of v beat alpha, searched where so many plies were left
inline void teach_by_search(const Voices& v, const NodeVoices& node, bool beat_alpha, int depth) {
    const int error = (beat_alpha ? 4096 : 0) - chance(odds_of(v.sum()) + node.sum());
    const SPSAParams& sp = SPSAParams::get();
    for (int32_t* entry : node.entry) *entry += error * 16 * sp.lesson_node / 1000;
    if (std::abs(error) < LEAST_ERROR) return;
    const int weight = 64 * (100 + sp.lesson_ply * std::min(depth - 1, LESSON_PLY_MAX)) / 100;
    teach_voices(v, error, beat_alpha ? weight * sp.lesson_success / 100 : weight);
}

// The static eval of a node not in check, by the raw eval that the tables keep: every read adds the current correction, and
// an eval counts for less as the 50-move draw nears. A known endgame takes neither, which would blur its way to the mate
inline Value static_eval_of(const Position& pos, Value raw, int correction) {
    return Value((raw + correction) * (200 - pos.halfmove_clock()) / 200);
}

// The eval of a leaf that the captures search does not enter
inline Value eval_cached(const Position& pos) {
    Value known;
    return known_endgame(pos, known) ? known : Value(cached_evaluate(pos) + get_total_correction(pos));
}

// The static eval that the entry of the root or of a position before it holds: in check the one from two plies back, as a
// node's entry does, where there is one
static Value entry_eval(const Position& pos, const Value* two_back) {
    if (pos.is_check() && two_back) return *two_back;
    Value known;
    return known_endgame(pos, known) ? known : static_eval_of(pos, cached_evaluate(pos), get_total_correction(pos));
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
// The last line printed of the move that will be played, before and after the numbers that grow with the search, with the
// nodes it told, and whether any line was printed since the ponderhit: report_end
static struct { std::string before, after; uint64_t nodes = 0; } last_line;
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
inline Value draw_value(const Position& pos) {
    const int held = params.contempt / 2;
    return VALUE_DRAW - (int(pos.side_to_move()) == root_side.load(std::memory_order_relaxed) ? held : -held);
}

// Set when the first iteration has finished: until then a clock limit does not
// stop the search, so the move played is always one the search has scored.
static std::atomic<bool> depth1_done{false};
// INVARIANT: both are written once per search, before the helper threads are
// created, which makes them safe to read without atomics. Keep the assignment
// above the thread spawn (see search(): "Time management").
static int ideal_time = 0;  // Ideal time to use for this search
static int max_time = 0;    // Maximum time to use

// What thinking time is worth at own move k: values of the phases, linear between their midpoints
static double value_of_time(int64_t k) {
    static constexpr double AT[] = {8, 23, 40, 65};
    static constexpr double VALUE[] = {1.25, 1.55, 0.80, 0.60};
    if (k <= AT[0]) return VALUE[0];
    for (int i = 1; i < 4; ++i)
        if (k <= AT[i]) return VALUE[i - 1] + (VALUE[i] - VALUE[i - 1]) * (k - AT[i - 1]) / (AT[i] - AT[i - 1]);
    return VALUE[3];
}

// The own moves still to be played from own move m through own move last (0 = to the end of the game), this one included:
// how many are expected (72.6 at move 1, 31.25 from move 70 on), and the same with each weighted by what thinking time is
// worth there relative to move m. The game ends after own move k with probability 3.2% scaled by (k-20)/50 clamped to
// [0, 1], fitted to game lengths. last is 64-bit, since a movestogo near the int range puts its block's last move past it.
struct Horizon {
    double moves = 0, weighted = 0;
    Horizon(int m, int64_t last) {
        double survive = 1;
        for (int64_t k = m; k <= (last ? last : m + 400) && survive > 1e-4; ++k) {
            moves += survive;
            weighted += survive * value_of_time(k) / value_of_time(m);
            survive *= 1 - 0.032 * std::clamp((k - 20) / 50.0, 0.0, 1.0);
        }
    }
};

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
    std::optional<double> score;   // the printed score that the search ended with, for time_after_fall()
} prev_clock;
// This search's clock, committed to prev_clock by finish_clock() if its move is
// played. A ponder search keeps its sample here until the ponderhit
static struct {
    int time_left = 0, inc = 0, ply = -1;
    int64_t sample = 0;   // 64-bit: a clock near the int range plus its increment passes that range
    bool timed = false, valid = false, has_sample = false;
    std::optional<double> score;
} pending_clock;
static double lag_ms = 0.0;   // the estimate

static void add_lag_sample(int64_t sample) {
    lag_ms += (std::clamp<int64_t>(sample, 0, LAG_SAMPLE_CAP_MS) - lag_ms) / 8.0;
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
    pending_clock = {time_left, inc, pos.game_ply(), sample, timed, true, has_sample && request.ponder, std::nullopt};
    if (has_sample && !request.ponder)
        add_lag_sample(sample);
}

// Sets ideal_time and max_time for a search on the clock. In 64 bits: the clock, the increment and the moves to go each
// reach the int range, and the sums and products below pass it from a few hours of clock on (target * 116 from 5.1 hours).
// The budgets are held to the clock at the end, so they fit the int limits exactly.
static void set_time_budget(const Position& pos) {
    const int64_t time_left = std::max(0, budget.clock_ms);
    const int64_t time_inc  = std::max(0, budget.increment_ms);
    const int64_t overhead  = std::max(0, params.move_overhead_ms);
    const int move_no = std::max(1, pos.game_ply() / 2 + 1);
    // A move costs the clock its thinking and the lag, so of the increment
    // it can spend what the lag leaves, and lag beyond the increment is a loss
    // on every move.
    const int64_t lag  = int64_t(lag_ms + 0.5);
    const int64_t gain = std::max<int64_t>(0, time_inc - lag);
    const int64_t loss = std::max<int64_t>(0, lag - time_inc);
    // With an increment the clock keeps a floor for a lag that nobody could
    // foresee: the most of half a second, an increment and ten lags, the
    // option's or the measured one, but at most ten increments. Below it
    // `above` is negative, so that the clock climbs back.
    const int64_t floor = std::min(10 * time_inc, std::max<int64_t>({500, time_inc, 10 * std::max(overhead, lag)}));
    const int64_t above = time_left - overhead - floor;

    int64_t target, hard, least = time_inc + 50;   // the time to aim at, and the most and the least of the hard limit
    if (budget.moves_to_go > 0) {
        // Moves to go: the clock above a small reserve (it refills after
        // this block, 0.1 s at the default overhead) and the loss of the
        // block's moves spread over the value-weighted horizon to its last
        // move, plus 90% of what a move gains. Before that last move, one
        // takes at most 2/3 of the excess.
        const int64_t mtg    = budget.moves_to_go;
        const int64_t excess = std::max<int64_t>(0, time_left - overhead - std::max<int64_t>(100, 3 * overhead) - loss * mtg);
        target = int64_t(excess / Horizon(move_no, move_no + mtg - 1).weighted) + gain * 9 / 10;
        hard   = (mtg > 1 ? excess * 2 / 3 : excess) + gain * 9 / 10;
    } else if (gain == 0) {
        // No increment, or none that the lag leaves: the clock above a
        // reserve spread over the value-weighted horizon to the end of the
        // game. The reserve pays for a long game's tail at about 12 ms a
        // move: 1 s, or 30 move overheads if more. The moves still expected
        // pay their loss first, and the tail reserve grows to
        // 1 s x (12 + loss) / 12.
        const Horizon horizon(move_no, 0);
        const int64_t tail   = std::max<int64_t>({1000, 30 * overhead, 1000 * (12 + loss) / 12});
        const int64_t excess = std::max<int64_t>(0, time_left - overhead - tail - int64_t(loss * horizon.moves));
        target = int64_t(excess / horizon.weighted);
        hard   = excess / 2;
        least  = 50;
    } else {
        // Solved schedule (dynamic programming over move number and clock).
        // The clock above the floor is spread over a horizon (in moves, x100
        // here) that shrinks with the move number, plus 90% of what a move
        // gains. No move takes more than half of the floor.
        target = above * 100 / std::max(1000, 4200 - 120 * move_no) + gain * 9 / 10;
        hard   = std::min(above / 2 + gain * 9 / 10, time_left - overhead - floor / 2);
    }
    // The stop rule spent about 0.86 of the ideal time on average when the schedule was solved, hence the 116/100. A move
    // thinks for 10 ms at least while the clock can pay for it: with what a move gains and a fortieth of what stands above
    // the floor, or less a tenth of what is missing
    int64_t ideal = std::min(target * 116 / 100, hard);
    const int64_t maximum = std::min(hard, std::max(ideal * 6, least));
    ideal = std::max(std::clamp<int64_t>(gain * 9 / 10 + above / (above > 0 ? 40 : 10), 1, 10), ideal);
    const int64_t cap = std::max<int64_t>(1, time_left - overhead);
    ideal_time = int(std::min(ideal, cap));
    max_time   = int(std::min(std::max(ideal, maximum), cap));
}

// The share of the usual time, in percent, for a move whose printed score has fallen by this much since the own last move
// (below 0 it rose). It follows what more time gains. At a score of 1.00 a doubling is worth 1.9 thousandths of a point
// where the score stands still, 5 after a fall of 0.10 to 0.20, 7 up to 0.35, 14 up to 0.60 and nothing after a rise of
// 0.25, with the same ratios at other scores (7,549 positions of our own games, their moves judged by Stockfish 19). That
// a falling score asks for more time was known, Stockfish looks at the last move's score as well
static int time_after_fall(double fall) {
    return int(std::clamp(75 + 800 * std::max(0.0, fall - 0.05) + 200 * std::clamp(fall, -0.225, 0.0), 30.0, 450.0));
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

// Whether a limit of this search is reached
static bool limit_reached() {
    if (budget.max_nodes && nodes >= budget.max_nodes) return true;
    // No other limit stops a ponder search. The main thread takes the ponderhit
    // (helpers stay in ponder mode until its release store), which starts the
    // own clock. The stop rule then counts pondering as thinking time: an
    // iteration it would not have started (begun past the limit, or a forced
    // reply) is dropped and the last finished iteration's move is played.
    if (ponder_mode.load(std::memory_order_acquire)) {
        if (worker != main_search_worker || !take_ponderhit()) return false;
        if (budget.on_clock() && past_soft_limit) return true;
    }
    if (budget.move_time_ms) return ms_since(clock_start) >= budget.move_time_ms;
    return budget.on_clock() && ms_since(clock_start) >= max_time;
}

// Whether the search must stop: `stop` already set (by a limit or the UCI
// reader), or a limit reached now, which sets it. A limit lets depth 1 finish:
// `go nodes 1` would otherwise play the first legal move, never searched
bool check_time() {
    if (!stop.load(std::memory_order_relaxed) && limit_reached() && depth1_done.load(std::memory_order_relaxed)) stop = true;
    return stop.load(std::memory_order_relaxed);
}

// Whether a pseudo-legal move gives check: direct, discovered (en passant too), by the castling rook, or as the
// promoted piece, worked out on the board after the move. CheckSquares below answers for most moves at once.
static bool move_gives_check(const Position& pos, Move m) {
    const Color us = pos.side_to_move();
    const Square from = m.from(), to = m.to(), ksq = pos.king_sq(Color(us ^ 1));
    const PieceType pt = m.is_promotion() ? m.promotion_type() : pos.piece_type_on(from);
    // The board after the move, and our pieces on it that attack along lines
    Bitboard occ = (pos.pieces() ^ square_bb(from)) | square_bb(to);
    Bitboard rooks = pos.pieces(us, ROOK, QUEEN) & ~square_bb(from);
    Bitboard bishops = pos.pieces(us, BISHOP, QUEEN) & ~square_bb(from);
    if (pt == ROOK || pt == QUEEN) rooks |= square_bb(to);
    if (pt == BISHOP || pt == QUEEN) bishops |= square_bb(to);
    if (m.is_en_passant()) occ ^= square_bb(Square(to - (us == WHITE ? 8 : -8)));
    if (m.is_castling()) {
        const Bitboard rook = to > from ? square_bb(Square(from + 3)) | square_bb(Square(from + 1))
                                        : square_bb(Square(from - 4)) | square_bb(Square(from - 1));
        occ ^= rook;
        rooks ^= rook;
    }
    return (pt == PAWN && (pawn_attacks_bb(us, to) & square_bb(ksq)))
        || (pt == KNIGHT && (knight_attacks_bb(to) & square_bb(ksq)))
        || (rook_attacks_bb(ksq, occ) & rooks) || (bishop_attacks_bb(ksq, occ) & bishops);
}

// Check seen from the enemy king's square, one look at the board for every move of a node: the squares from which
// each kind of piece attacks the king, and our pieces that alone stand between one of our sliders and the king, which
// may uncover a check by moving. Stockfish keeps the same sets in its position's state.
struct CheckSquares {
    Bitboard from[KING + 1];
    Bitboard blockers;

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
        blockers = pos.king_blockers(them) & pos.pieces(us);
    }

    // move_gives_check, for a move of the node. A piece that already stood on the line it moves along would have the
    // king in check before the move, so its own square never hides a direct check. Promotions, castling and en
    // passant change more of the board, and a blocker may stay on its line: the full test takes those. pt is the type of
    // the piece that moves
    bool gives_check(const Position& pos, Move m, PieceType pt) const {
        const uint16_t f = m.flags();
        if ((f != MF_QUIET && f != MF_CAPTURE && f != MF_DOUBLE_PAWN) || (blockers & square_bb(m.from())))
            return move_gives_check(pos, m);
        return from[pt] & square_bb(m.to());
    }
};

// The first of the highest-scored moves in [it, end), it < end, as a scan finds it that keeps a move only when it
// beats the best so far. From eight moves up it takes eight scores a step: each lane keeps its best score and that
// move's place, the last step overlaps the one before, and the lanes then meet as 64-bit keys, the score above the
// inverted place, so that of equal scores the earliest wins. With a LENGTH the list has that many entries and the steps
// are written out, without a jump.
template <int LENGTH = 0>
static ScoredMove* best_scored(ScoredMove* it, ScoredMove* end) {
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
    Bitboard shields;   // our pieces that uncover a check when they leave their line
    Move hash_move;
    Value hash_score;   // -1, or no score where bar_first takes it out of the list
};

// The score of a place in a list of quiet moves that holds no move or one that is no longer asked for
constexpr Value NOTHING_HERE = std::numeric_limits<Value>::min();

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
[[gnu::noinline]] static ScoredMove** score_quiets(const QuietScores& q, ScoredMove* it, ScoredMove* const end, int32_t* odds,
                                                   ScoredMove** found) {
    const int16_t* rows[ROWS];
    for (int i = 0; i < ROWS; ++i) rows[i] = q.rows[i];
    const int16_t* const by_squares = q.by_squares;
    for (; it != end; ++it, ++odds) {
        const unsigned place = it->place, kind = place >> 6, move = it->move.raw();
        int sum = by_squares[move & 0xFFF];
        for (int i = 0; i < ROWS; ++i) sum += rows[i][place];
        const unsigned check = q.checks[kind] >> (place & 63) & 1, uncovers = q.shields >> (move >> 6 & 63) & 1;
        *odds = check | uncovers | move >> 13 ? std::numeric_limits<int32_t>::max() : sum;
        sum -= LESSER_WORTH[kind * 2 + (q.lesser[kind] >> (place & 63) & 1)];
        it->value = it->move == q.hash_move ? q.hash_score : Value(sum);
        *found = it;
        found += check;
    }
    return found;
}

// Takes the quiet moves out of the list whose log odds lie below least, eight at a time. The list and its odds may be read
// and written up to the next multiple of eight, where the odds hold the largest number. Returns the best odds that went,
// or the lowest number
static int drop_hopeless(ScoredMove* list, const int32_t* odds, int count, int least) {
    typedef int32_t I32x8 __attribute__((vector_size(32)));
    I32x8 best = {}, none = {};
    none += std::numeric_limits<int32_t>::min();
    best = none;
    for (int i = 0; i < count; i += 8) {
        I32x8 o, a, b;
        std::memcpy(&o, odds + i, sizeof o);
        std::memcpy(&a, list + i, sizeof a);
        std::memcpy(&b, list + i + 4, sizeof b);
        const I32x8 out = o < least, gone = out ? o : none;
        best = gone > best ? gone : best;
        const I32x8 stay = {};   // the first half of a move's eight bytes, the move and its place, is never touched
        a = __builtin_shufflevector(out, stay, 8, 0, 8, 1, 8, 2, 8, 3) ? none : a;
        b = __builtin_shufflevector(out, stay, 8, 4, 8, 5, 8, 6, 8, 7) ? none : b;
        std::memcpy(list + i, &a, sizeof a);
        std::memcpy(list + i + 4, &b, sizeof b);
    }
    int most = best[0];
    for (int i = 1; i < 8; ++i) most = std::max(most, best[i]);
    return most;
}

// The quiet moves that give check, without promotions or castling, built from the enemy king's square instead of
// testing every quiet move: the moves to an empty check square (CheckSquares), and those moves of a blocker for which
// move_gives_check says so.
static ScoredMove* gen_quiet_checks(const Position& pos, ScoredMove* list) {
    const Color us = pos.side_to_move();
    const Bitboard occ = pos.pieces(), empty = ~occ;
    const CheckSquares cs(pos);
    const auto emit = [&](PieceType pt, Square from, Bitboard targets, uint16_t flags = MF_QUIET) {
        const bool blocker = cs.blockers & square_bb(from);
        for (Bitboard b = blocker ? targets : targets & cs.from[pt]; b;) {
            const Move m(from, pop_lsb(b), flags);
            if (!blocker || move_gives_check(pos, m)) (list++)->move = m;
        }
    };
    const int up = us == WHITE ? 8 : -8;
    for (Bitboard pawns = pos.pieces(us, PAWN); pawns;) {
        const Square from = pop_lsb(pawns), to = Square(from + up);
        if ((occ & square_bb(to)) || relative_rank(us, to) == RANK_8) continue;
        emit(PAWN, from, square_bb(to));
        if (relative_rank(us, from) == RANK_2) emit(PAWN, from, square_bb(Square(to + up)) & empty, MF_DOUBLE_PAWN);
    }
    for (const PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN, KING})   // the king only uncovers checks
        for (Bitboard pieces = pos.pieces(us, pt); pieces;) {
            const Square from = pop_lsb(pieces);
            emit(pt, from, attacks_bb(pt, from, occ) & empty);
        }
    return list;
}

// The order of captures: by what they take, then by the least taker (the chessprogramming wiki's MVV-LVA)
constexpr int ORDER_VALUE[] = {100, 320, 330, 500, 900, 20000};
inline int mvv_lva(const Position& pos, Move m) {
    return ORDER_VALUE[pos.victim_of(m)] * 10 - ORDER_VALUE[pos.piece_type_on(m.from())];
}

// Quiescence search
Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth) {
    ss->hangs = Stack::NO_PLY;
    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) {
        return evaluate(pos);
    }
    if (ss->ply > sel_depth) sel_depth = ss->ply;
    const bool in_check = pos.is_check();

    // Captures stop at depth -4. A side in check must not stand pat, so
    // evasions go on to the hard cap at -12, where a side with no legal
    // evasion must score as mated, not by its eval.
    if (depth < -12) {
        ScoredMove evasions[MAX_MOVES];
        const bool mated = in_check && generate<MOVES_LEGAL>(pos, evasions) == evasions;
        return mated ? -VALUE_MATE + ss->ply : evaluate(pos);
    }
    if (depth < -4 && !in_check) return eval_cached(pos);

    if (stop.load(std::memory_order_relaxed)) return VALUE_ZERO;
    ++local_nodes;

    // A draw returns its own value, with a little noise, even at or below alpha
    if (pos.is_draw()) {
        if (const int back = pos.repeats_back()) ss->hangs = ss->ply - back;
        return draw_value(pos) + int(local_nodes & 2) - 1;
    }

    // The draw that the side to move can have at once (coming_draw)
    if (SPSAParams::get().coming_draw && alpha < VALUE_DRAW && pos.can_repeat()) {
        alpha = std::max(alpha, draw_value(pos) + int(local_nodes & 2) - 1);
        if (alpha >= beta) return alpha;
    }

    // TT probe. Every entry is at least as deep as qsearch.
    bool tt_found;
    const TTEntry tt_entry = TT.probe(pos.key(), tt_found);
    Value tt_value = tt_found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    Move tt_move = MOVE_NONE;

    if (tt_found) {
        // A colliding entry's move may not fit here. Out of check only a
        // capture or a promotion is taken: a quiet check in the entry is
        // searched in its own stage at qsearch's second ply alone
        const Move m = tt_entry.move();
        if ((in_check || m.is_capture() || m.is_promotion()) && pos.legal(m)) tt_move = m;
        // Known wins and mates count too. So what the search has proven is not
        // scored by the static eval again at the horizon, unless it lies inside
        // the open window of the PV, and the next iteration need not prove it anew
        if (hash_value_stands(pos, tt_entry)) {
            if (tt_value >= beta && (tt_entry.bound() & BOUND_LOWER)) return tt_value;
            if (tt_value <= alpha && (tt_entry.bound() & BOUND_UPPER)) return tt_value;
        }
    }

    // The node fails soft: it returns the best value it found, not alpha, so a node that fails low reports how far below the
    // window it lies. In check there is no stand pat
    Value best_value = -VALUE_INFINITE, eval = VALUE_ZERO;
    Value tt_eval_store = VALUE_INFINITE;   // the raw eval, for the TT, none in check
    if (!in_check) {
        if (known_endgame(pos, eval)) tt_eval_store = eval;
        else {
            tt_eval_store = tt_found && tt_entry.eval() != VALUE_INFINITE ? tt_entry.eval() : cached_evaluate(pos);
            eval = static_eval_of(pos, tt_eval_store, get_total_correction(pos, ss));
        }

        // The node stands pat on the hash value where its bound says more than
        // the static eval. Known from Stockfish (Lucas Braesch, 2013)
        if (tt_found && std::abs(tt_value) < VALUE_KNOWN_WIN
            && (tt_entry.bound() & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = tt_value;

        // Stand pat returns halfway from beta to the eval (beta itself near
        // known-win scores). The shape is Stockfish's (sf_18)
        if (eval >= beta)
            return std::abs(eval) < VALUE_KNOWN_WIN && std::abs(beta) < VALUE_KNOWN_WIN ? (eval + beta) / 2 : beta;
        best_value = eval;
        alpha = std::max(alpha, eval);
    }

    // Captures by MVV-LVA, or in check every evasion, captures first and then the rest by history. The TT move leads
    MoveStorage<MAX_MOVES> move_storage;
    ScoredMove* const moves = move_storage.data();
    ScoredMove* end = in_check ? generate<MOVES_LEGAL>(pos, moves) : generate<MOVES_CAPTURES>(pos, moves);
    const QuietRows rows(worker, ss, pos.side_to_move());
    for (ScoredMove* it = moves; it != end; ++it) {
        const Move m = it->move;
        if (m == tt_move)
            it->value = 4000000;
        else if (m.is_capture())
            it->value = 2000000 + mvv_lva(pos, m) + (!in_check && m.is_promotion() ? ORDER_VALUE[m.promotion_type()] : 0);
        else if (m.is_promotion())   // a queen, between a pawn that takes a queen and one that takes a rook
            it->value = in_check ? 1900000 : 2000000 + (ORDER_VALUE[QUEEN] - ORDER_VALUE[PAWN]) * 10 - ORDER_VALUE[PAWN];
        else
            it->value = combined_history(quiet_history(rows, pos.piece_type_on(m.from()), m));
    }

    int moves_searched = 0;
    // Searches one move. Whether it ends the node: by a cut, whose bound and move stay in the hash table for the next
    // visit, or by a stop, whose value is not used
    const auto search_ends = [&](Move m) -> bool {
        note_move(worker, ss, in_check, m, pos.piece_on(m.from()));
        if (!pos.do_move(m)) return false;   // refused, and the position is unchanged: nothing to undo
        prefetch_eval_cache(pos.key());
        moves_searched++;
        const Value value = -qsearch(pos, ss + 1, -beta, -alpha, depth - 1);
        pos.undo_move(m);
        if (stop.load(std::memory_order_relaxed)) {
            best_value = VALUE_ZERO;
            return true;
        }
        best_value = std::max(best_value, value);
        alpha = std::max(alpha, value);
        ss->hangs = value >= beta ? (ss + 1)->hangs : std::min(ss->hangs, (ss + 1)->hangs);   // as in search_worker
        if (ss->hangs >= ss->ply) ss->hangs = Stack::NO_PLY;
        if (value >= beta) TT.save(pos.key(), value_to_tt(value, ss->ply), false, BOUND_LOWER, 0, m, tt_eval_store);
        return value >= beta;
    };

    for (ScoredMove* it = moves; it != end; ++it) {
        std::swap(*it, *best_scored(it, end));
        if (!in_check && !pos.legal(it->move, true)) continue;
        TT.prefetch(pos.key_after(it->move));   // loads during the exchange test below

        // Evasions and promotions are searched in any case
        if (!in_check && !it->move.is_promotion()) {
            // Skip captures that fail the SEE threshold, which falls with depth, tolerating worse captures
            if (!pos.see_ge(it->move, Value(SPSAParams::get().qs_see_coeff * depth))) continue;

            // Two captures are enough, as in Stockfish (Michael Chaly, 2020), and one
            // whose victim and a margin do not lift the eval to alpha is not tried. The
            // node still claims that sum (the chessprogramming wiki's delta pruning, in
            // Stockfish from the start). A check and a recapture are tried all the same
            if (best_value > -VALUE_KNOWN_WIN && it->move.to() != (ss - 1)->current_move.to()) {
                const Value most = Value(eval + 240 + CAPTURE_FUT_VICTIM[pos.victim_of(it->move)]);
                if ((moves_searched >= 2 || most <= alpha) && !move_gives_check(pos, it->move)) {
                    if (moves_searched < 2) best_value = std::max(best_value, most);
                    continue;
                }
            }
        }

        if (search_ends(it->move)) return best_value;
    }

    // Quiet checks at qsearch's second ply, outside check: after the captures, a
    // quiet move that gives check and loses nothing by exchange is searched (the
    // chessprogramming wiki's checks in quiescence). At the first ply they brought
    // nothing in games. The capture list's storage is reused
    if (!in_check && depth == -1 && SPSAParams::get().qs_checks) {
        end = gen_quiet_checks(pos, moves);
        for (ScoredMove* it = moves; it != end; ++it)
            if (pos.legal(it->move, true) && pos.see_ge(it->move, VALUE_ZERO) && search_ends(it->move)) return best_value;
    }

    if (in_check && moves_searched == 0) return -VALUE_MATE + ss->ply;

    // The cutoffs stored their own lower bounds, so this value is an upper bound
    TT.save(pos.key(), value_to_tt(best_value, ss->ply), false, BOUND_UPPER, 0, MOVE_NONE, tt_eval_store);
    return best_value;
}

// A depth limit near the root that was chosen in searches of 18 iterations, grown by share percent of what the iteration has
// gone beyond them
inline int grown(int limit, int share) { return limit + limit * std::max(0, iter_depth - 18) * share / 1800; }

// Hindsight depth, the ply that a node gains or loses by what its parent did: a
// parent reduced 3 or more while the opponent is not worsening was likely
// reduced too far, so add a ply. Otherwise a high sum of both plies' evals takes
// one off, whether or not the parent was reduced, but not where it was searched
// deeper than its depth.
inline int hindsight(const Stack* parent, Depth depth, Value eval) {
    // Summed up without a jump, which the processor would guess wrong too often
    const SPSAParams& sp = SPSAParams::get();
    const bool deeper = (parent->reduction >= sp.hind_reduced) & (eval <= -parent->static_eval);
    const bool shallower = (parent->reduction >= sp.hind_prior) & (depth >= 2) & (eval + parent->static_eval > sp.hind_sum);
    return int(deeper) - int(shallower & !deeper);
}

// The search of every node but the root (root_iteration)
static Value search_worker(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, bool cut_node) {
    Value original_alpha = alpha;
    Move best_move_found = MOVE_NONE;
    ss->hangs = Stack::NO_PLY;

    // Check for max ply to prevent stack overflow
    if (ss->ply >= MAX_PLY) return eval_cached(pos);
    if (ss->ply > sel_depth) sel_depth = ss->ply;

    if (stop.load(std::memory_order_relaxed)) return VALUE_ZERO;
    if (pos.is_draw()) {
        if (const int back = pos.repeats_back()) ss->hangs = ss->ply - back;
        return draw_value(pos) + int(local_nodes & 2) - 1;   // as in qsearch
    }

    // A horizon node (depth <= 0) is counted by qsearch, which it calls below: count it once
    if (depth > 0) ++local_nodes;

    // Report the node count and check the time every 1024 nodes
    if (local_nodes - last_reported_nodes >= 1024) {
        report_nodes();
        if (check_time()) return VALUE_ZERO;
    }

    const bool pv_node = beta - alpha > 1;

    // Mate distance pruning
    alpha = std::max(-VALUE_MATE + ss->ply, alpha);
    beta = std::min(VALUE_MATE - ss->ply - 1, beta);
    if (alpha >= beta) return alpha;

    // Quiescence search at depth 0
    if (depth <= 0) return qsearch(pos, ss, alpha, beta, 0);

    // The draw that the side to move can have at once (coming_draw). Not in a singular test, whose left out move may be the
    // one that repeats
    if (SPSAParams::get().coming_draw && !ss->excluded_move && alpha < VALUE_DRAW && pos.can_repeat()) {
        original_alpha = alpha = std::max(alpha, draw_value(pos) + int(local_nodes & 2) - 1);
        if (alpha >= beta) return alpha;
    }

    const bool in_check = pos.is_check();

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
    const TTEntry tt_entry = TT.probe(node_key, found);

    // A colliding entry's move may not fit here: check it in full
    const Move tt_move = found && pos.legal(tt_entry.move()) ? tt_entry.move() : MOVE_NONE;
    Value tt_value = found ? value_from_tt(tt_entry.value(), ss->ply) : VALUE_ZERO;
    // probe() ages depth() by a ply per search since the store, so stale
    // entries lose cutoff authority and replacement priority together.
    Depth tt_depth = found ? tt_entry.depth() : DEPTH_ZERO;
    int tt_bound_probed = found ? int(tt_entry.bound()) : 0;

    // Tunable search constants (SPSAParams, params.h). The move lambdas below use them too
    const SPSAParams& sp = SPSAParams::get();

    // What an earlier visit on this line found, where the hash entry says less (path_line). No repetition spans a pass
    int entry_hangs = Stack::NO_PLY;
    if (sp.path_line && sp.path_from) {
        const LineBound& own = worker->line_bounds[node_key % LINE_BOUNDS];
        if (own.key == node_key && own.depth > (tt_bound_probed ? tt_depth : 0)) {
            const int back = pos.back_on_line(own.above);
            bool passed = back == 0;
            for (int i = 1; i <= back; ++i) passed |= (ss - i)->current_move == MOVE_NULL;
            if (!passed) {
                tt_value = own.value;
                tt_depth = own.depth;
                tt_bound_probed = own.bound;
                entry_hangs = ss->ply - back;
            }
        }
    }

    // ttPv: this position was a PV node when stored in TT
    bool ttPv = found && tt_entry.is_pv();
    if (!left_out) ss->on_pv = pv_node || ttPv;
    ss->follows = (ss - 1)->follows && ss->ply < int(std::size(followed_line)) && (ss - 1)->current_move == followed_line[ss->ply];
    const bool follows = sp.follow_pv && ss->follows;
    if (!left_out && !ss->revisit) {   // those two searches stand at the entry of the node that runs them
        ss->lost = (ss - 1)->lost + std::max(0, (ss - 1)->entered - 1 - depth);
        ss->entered = depth;
    }
    const bool on_trunk = ss->lost <= sp.trunk_lost;

    // The plies that the node loses for want of a hash move at depth d. Not in the zero-window re-search after a reduced
    // fail-high: that child lacks a hash move only because its reduced search failed low and stored none. Nor in a singular
    // test: the node has a hash move, the one left out
    const auto borrows = [&](Depth d) -> int {
        return tt_move == MOVE_NONE && !left_out && !ss->re_search && !follows && d >= sp.iir_min && (!pv_node || sp.iir_pv)
            && (pv_node || cut_node || sp.iir_all) && (!found || !sp.iir_unseen) ? 1 + (sp.iir_deep && d >= 12 ? 1 : 0) : 0;
    };

    // No hash cutoff near the 50-move draw: a bound proven with more clock left
    // does not transfer
    const bool bounds_hold = pos.halfmove_clock() < 88;
    // Whether the bound would end this node if the entry is deep enough
    const bool bound_cuts = !pv_node && bounds_hold
                         && (tt_bound_probed & (tt_value >= beta ? BOUND_LOWER : BOUND_UPPER));

    // The entry is asked for the depth that the node would really be searched at,
    // after the ply of the hindsight rule and the one that it loses for want of a
    // hash move (both below). Else a node that lost a ply never cut on the entry
    // it had stored itself when it was asked again at the same depth. Who asks
    // decides too: from depth 9 on an answer has to be a ply deeper than that,
    // since a wrong one costs the most there, and a singular test, which only
    // wants to know whether the node has another move, takes one a ply short.
    // The node's two plies matter to an entry at that border or up to two below
    const bool above = tt_value >= beta;
    const bool eval_held = bound_cuts && !in_check && tt_entry.eval() != VALUE_INFINITE;
    Value own_eval = VALUE_ZERO;   // as the node will have it
    if (eval_held && !known_endgame(pos, own_eval)) own_eval = static_eval_of(pos, tt_entry.eval(), get_total_correction(pos, ss));
    // The depth of this border may hang on whether the static eval says the same (trust_agree, trust_against)
    const int witness = !eval_held ? 0 : (own_eval >= beta) == above ? sp.trust_agree : sp.trust_against;
    const bool doubted = depth >= (witness ? witness : grown(sp.trust_from, sp.grow_trust)) || (sp.hash_above && tt_value > beta);
    const int more = int(doubted) - int(left_out != MOVE_NONE) + (on_trunk && depth >= 9 ? sp.trunk_trust : 0);
    Depth asked = depth;
    if (bound_cuts && tt_depth <= depth + more && tt_depth >= depth + more - 2) {
        if (eval_held && depth <= sp.hind_upto) asked += hindsight(ss - 1, depth, own_eval);
        asked -= borrows(asked);
    }
    // Whether the entry after the hash move lies on the other side of beta (hash_agree)
    const auto contradicted = [&]() -> bool {
        if (depth < sp.hash_agree || tt_move == MOVE_NONE) return false;
        bool known;
        const TTEntry after = TT.probe(pos.key_after(tt_move), known);
        return known && after.bound() != BOUND_NONE && (-value_from_tt(after.value(), ss->ply + 1) >= beta) != above;
    };
    // A win by mate that is at least so good, and a loss by mate that is at least so bad, are proven whatever the depth of
    // the entry (known from Glaurung, by Tord Romstad, 2008). That a mate is no faster holds only as deep as the entry. And
    // no mate counts where it no longer stands: a repetition may have broken it since
    const bool sure_mate = sp.sure_mate && (tt_value >= beta ? tt_value >= VALUE_MATE_IN_MAX_PLY : tt_value <= -VALUE_MATE_IN_MAX_PLY);

    if (bound_cuts
        && (sure_mate || (tt_depth >= asked + more && (depth > sp.hash_type || cut_node == above) && !contradicted()))
        && (std::abs(tt_value) < VALUE_MATE_IN_MAX_PLY || hash_value_stands(pos, tt_entry))) {
        // A quiet hash move that cuts here learns as one that cuts in the move loop does, at rates of its own (they
        // are Stockfish's too), the reply tables a seventh as much as the main one. Not in a singular test
        if (tt_value >= beta && tt_move && !tt_move.is_capture() && !tt_move.is_promotion() && !left_out) {
            const int bonus = std::min(sp.hash_cut_bonus * depth, HISTORY_MAX);
            const int reply_bonus = bonus / HASH_CUT_REPLY * sp.reply_step / 100;
            teach_quiet(worker, ss, in_check, pos.piece_on(tt_move.from()), tt_move, bonus, reply_bonus,
                        reply_bonus);
        }
        ss->hangs = entry_hangs;
        return tt_value;
    }

    // Cutoffs from the children's entries (Plaat, Schaeffer, Pijls and de Bruin, 1996), from depth etc_from on: a child that
    // the hash table refutes at the depth it would be searched to ends the node, unless the move repeats a position
    if (!pv_node && !left_out && bounds_hold && depth >= sp.etc_from) {
        ScoredMove replies[MAX_MOVES];
        const ScoredMove* const last = generate<MOVES_LEGAL>(pos, replies);
        for (const ScoredMove* it = replies; it != last; ++it) TT.prefetch(pos.key_after(it->move));
        const Depth needed = depth - 1 + int(depth - 1 >= grown(sp.trust_from, sp.grow_trust));
        for (const ScoredMove* it = replies; it != last; ++it) {
            bool known;
            const TTEntry child = TT.probe(pos.key_after(it->move), known);
            if (!known || !(child.bound() & BOUND_UPPER) || child.depth() < needed) continue;
            const Value value = -value_from_tt(child.value(), ss->ply + 1);
            if (value < beta || std::abs(value) >= VALUE_KNOWN_WIN || !pos.do_move(it->move)) continue;
            const bool repeats = pos.is_draw();
            pos.undo_move(it->move);
            if (repeats) continue;
            TT.save(pos.key(), value_to_tt(value, ss->ply), ttPv, BOUND_LOWER, depth, it->move, found ? tt_entry.eval() : VALUE_INFINITE,
                    sp.tt_store_slack);
            return value;
        }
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
                    TT.save(pos.key(), value_to_tt(value, ss->ply), ttPv, bound, depth + 6, MOVE_NONE, VALUE_INFINITE,
                            MAX_PLY);
                    return value;
                }
            }
        }
    }

    // Static evaluation: eval drives the pruning, tt_store_eval is the raw one for the TT. An entry that holds it spares the
    // cache probe and the network. A known endgame teaches the correction history nothing
    Value eval = VALUE_ZERO, tt_store_eval = VALUE_INFINITE;
    bool known_eg = false;
    int correction = 0;   // what the correction history adds to the eval (0 in check and in a known endgame)
    if (!in_check) {
        known_eg = known_endgame(pos, eval);
        if (known_eg) tt_store_eval = eval;
        else {
            tt_store_eval = found && tt_entry.eval() != VALUE_INFINITE ? tt_entry.eval() : cached_evaluate(pos);
            correction = get_total_correction(pos, ss);
            eval = static_eval_of(pos, tt_store_eval, correction);
        }
    }
    // What reverse futility and razoring read: the static eval, or the hash
    // value where its bound says more. So a position that a search found lost is
    // not taken for a good one by its static eval at the next visit. Known from
    // Stockfish (Marco Costalba, 2010)
    Value refined_eval = eval;
    if (!in_check && (tt_bound_probed & (tt_value > eval ? BOUND_LOWER : BOUND_UPPER))
        && hash_value_stands(pos, tt_entry))
        refined_eval = tt_value;
    // A node in check has no static eval: eval stays 0 and nothing here prunes
    // on it. It passes on the one from two plies back, so the tests of the
    // nodes after it compare against an eval, not 0. Stockfish carries the
    // eval through a check the same way.
    ss->static_eval = in_check ? (ss - 2)->static_eval : eval;

    // A node in check is never improving (no eval of its own)
    ss->told_eval = in_check ? (ss - 2)->told_eval : refined_eval;
    ss->improving = !in_check && (depth >= sp.improve_hash ? refined_eval > (ss - 2)->told_eval : eval > (ss - 2)->static_eval);

    // The opponent's last move, when it was quiet, learns from the change it made to the static eval, seen from its own
    // side and before any search: every table that spoke for it, and the main history. Neither side in check, and once
    // a visit. The rule is Stockfish's (Guenther Demetz, 2020)
    const Move prev_move = (ss - 1)->current_move;
    const Piece prev_pc = (ss - 1)->moved_piece;   // none after a pass
    const bool parent_eval_known = (ss - 1)->forced_ply_count == 0;   // its own, not a carried one
    if (!in_check && parent_eval_known && !left_out && !ss->revisit) {
        const int change = -(eval + (ss - 1)->static_eval);
        if ((ss - 1)->voices.speaks) teach_by_eval((ss - 1)->voices, change);
        if (prev_pc != NO_PIECE && !prev_move.is_capture() && !prev_move.is_promotion())
            history_step(main_history(worker, prev_pc, prev_move),
                         (EVAL_CHANGE_CP * std::clamp(change, EVAL_CHANGE_MIN, EVAL_CHANGE_MAX) + EVAL_CHANGE_OFFSET)
                         * sp.eval_change / 1024);
    }

    // How many times in a row this side is in check now. A run of checks extends as a whole (below), which single check
    // extensions miss
    ss->forced_ply_count = in_check ? (ss - 2)->forced_ply_count + 1 : 0;

    // Hindsight depth: the rule reads only the parent, which may be the root
    if (!pv_node && !in_check) {
        if (depth <= sp.hind_upto) depth += hindsight(ss - 1, depth, eval);
        // Read once: the null-move and singular verification searches run at
        // this same stack entry and would apply the parent's reduction again
        (ss - 1)->reduction = 0;
    }

    // Internal iterative reduction without a TT move, from depth 4 (borrows above). With iir_late the rules up to the null
    // move read the node's whole depth
    if (!sp.iir_late) depth -= borrows(depth);

    const bool queens_on = pos.pieces(WHITE, QUEEN) && pos.pieces(BLACK, QUEEN);

    // Reverse futility pruning. With both queens on the margin is queens_rfp
    // tighter, and in an ending (12 men or fewer, kings and pawns counted) 30.
    // It never falls below 0, where the options could take it, so a node cuts
    // only with its eval at beta or above. Not in a singular verification:
    // ProbCut and the null move skip it too, since pruning there shortcuts the
    // measurement it exists to make. Nor in a null move's, which would repeat
    // the eval that allowed the pass
    const int rev_margin = std::max(0, sp.rev_fut_coeff * depth + sp.rfp_not_improving * !ss->improving
                                       + sp.queens_rfp * queens_on - sp.rfp_ending * (popcount(pos.pieces()) <= 12)
                                       + sp.rfp_corr * std::abs(correction) / 100 + sp.rfp_iter * std::clamp(iter_depth - 16, 0, 8));
    if (!pv_node && !in_check && depth <= grown(sp.rfp_max, sp.grow_rfp) && refined_eval - rev_margin >= beta
        && (!left_out || (sp.test_rfp && left_out.is_capture())) && !ss->revisit
        && !(sp.flag_rfp && ttPv) && !(on_trunk && depth >= sp.trunk_rfp)) {
        // The static eval stays in the hash table where the node had no entry,
        // for its next visit and for the order of the quiet moves above it.
        // Stockfish keeps the eval of every such node (Marco Costalba, 2010)
        if (!found) TT.save(pos.key(), tt_store_eval, false, BOUND_NONE, 0, MOVE_NONE, tt_store_eval);
        if (refined_eval != eval) ss->hangs = entry_hangs;
        return refined_eval;
    }

    // Razoring: at low depths, if eval is far below alpha, try qsearch to confirm. What it returns at alpha is an upper
    // bound and confirms nothing. Not where alpha is a known win or loss, which is no scale for a margin of the eval:
    // below a known win every node would be razored, and a mate near the horizon missed
    if (!pv_node && !in_check && depth <= sp.razor_max && std::abs(alpha) < VALUE_KNOWN_WIN
        && refined_eval + sp.razor_base + depth * depth * sp.razor_coeff < alpha)
        if (const Value value = qsearch(pos, ss, alpha - 1, alpha, 0); value < alpha) return value;
    ss->hangs = Stack::NO_PLY;

    // The other half of ProbCut, as Michael Buro has it (Multi-ProbCut, 1997): where the eval stands prob_low below alpha, a
    // search four plies shallower asks whether the node stays below that bar, and then it fails low (prob_low)
    if (sp.prob_low && !pv_node && !in_check && depth >= 6 && !left_out && !ss->revisit && std::abs(alpha) < VALUE_KNOWN_WIN
        && refined_eval + sp.prob_low <= alpha) {
        const Value bar = alpha - sp.prob_low;
        ss->revisit = true;
        const Value value = search_worker(pos, ss, bar, bar + 1, depth - 4, cut_node);
        ss->revisit = false;
        if (stop.load(std::memory_order_relaxed)) return VALUE_ZERO;
        if (value <= bar) return value;
        ss->hangs = Stack::NO_PLY;
    }

    // Null move pruning, at expected cut nodes alone, as in Stockfish (Shahin M.
    // Shahin, 2024), so never two in a row, and not inside a verification
    // search's ply window. The side to move needs a piece of its own: with only
    // king and pawns, passing is the move zugzwang forbids. piece_count (both
    // sides' pieces) still sizes R.
    const int piece_count = popcount(pos.pieces()) - popcount(pos.pieces(PAWN)) - 2;
    const Color stm = pos.side_to_move();
    const int own_pieces = popcount(pos.pieces(stm)) - popcount(pos.pieces(stm, PAWN)) - 1;
    if (cut_node && !in_check && depth >= 2 && own_pieces >= 1 && !left_out && ss->ply >= worker->nmp_disabled_ply && ss->ply >= sp.null_from
        && eval >= beta + (depth <= sp.nmp_shallow_depth ? sp.nmp_shallow_margin : 0) + sp.null_corr * std::abs(correction) / 100) {
        // The child reads this ply as its (ss-1): a pass has no replies to learn
        // or to read and no place among the moves, and no LMR reduction was
        // applied to reach it.
        ss->current_move = MOVE_NULL;
        ss->moved_piece = NO_PIECE;
        ss->replies = &no_replies;
        ss->voices.speaks = false;
        ss->move_count = 0;
        ss->reduction = 0;
        pos.do_null_move();

        // The child may have no depth left. Then it is a quiescence search, as in
        // Stockfish
        const int R = std::min(sp.nmp_base + depth * 100 / sp.nmp_depth_div + std::min((eval - beta) / sp.nmp_eval_div, 3)
                               - (piece_count < 4 ? sp.null_few : 0), depth);
        (ss + 1)->carry = 0;
        Value null_value = -search_worker(pos, ss + 1, -beta, -beta + 1, depth - R, false);
        pos.undo_null_move();

        if (null_value >= beta) {
            // Distrust mate and table-win scores from null move
            if (null_value >= VALUE_TB_WIN_IN_MAX_PLY) null_value = beta;

            // At high depth the cut is verified, against zugzwang: the same position by its moves, passes banned for the
            // first 3/4 of the depth that is left. Two plies at the least, since a captures search would stand pat on
            // the eval that allowed the pass
            if (depth < (on_trunk ? std::min(sp.trunk_null, sp.null_verify) : sp.null_verify)) return null_value;
            const int left = std::max(depth - R, 2);
            const int saved = std::exchange(worker->nmp_disabled_ply, ss->ply + 3 * left / 4);
            ss->revisit = true;
            const Value verified = search_worker(pos, ss, beta - 1, beta, left, false);
            ss->revisit = false;
            worker->nmp_disabled_ply = saved;
            if (verified >= beta) return null_value;
            ss->hangs = Stack::NO_PLY;
        }
    }
    if (sp.iir_late) depth -= borrows(depth);

    // ProbCut. Not in excluded nodes: pruning would shortcut the singular
    // verification's measurement. With both queens on the bar is queens_pc
    // higher.
    if (!pv_node && depth >= 4 && depth <= sp.prob_upto && !in_check && ss->ply >= 1 && (!left_out || sp.test_prob) && !(sp.trunk_prob && on_trunk)) {
        const Value rbeta = beta + sp.probcut_margin + (queens_on ? sp.queens_pc : 0);
        const int rdepth = depth - sp.prob_less;

        MoveStorage<MAX_MOVES> probcut_storage;
        ScoredMove* const probcut_moves = probcut_storage.data();
        ScoredMove* const probcut_end = generate<MOVES_CAPTURES>(pos, probcut_moves);
        for (ScoredMove* it = probcut_moves; it != probcut_end; ++it) {
            // The capture must gain enough by exchange to reach rbeta from the eval
            const Move m = it->move;
            if (m == left_out || !pos.see_ge(m, std::max(rbeta - eval, 0)) || !pos.legal(m, true)) continue;

            // The child's (ss-1) must describe this capture, not a stale move. It
            // counts as a first move
            note_move(worker, ss, false, m, pos.piece_on(m.from()));
            ss->move_count = 1;
            ss->reduction = 0;
            if (!pos.do_move(m)) continue;

            // The capture must hold in qsearch first, as in Ethereal (Andrew Grant):
            // one whose exchange does not reach ProbCut's beta there is not worth the
            // reduced search, which at depths 4 and 5 has no depth and would only
            // repeat it
            (ss + 1)->carry = 0;
            Value value = sp.prob_look || rdepth <= 0 ? -qsearch(pos, ss + 1, -rbeta, -rbeta + 1, 0) : rbeta;
            if (value >= rbeta && rdepth > 0)
                value = -search_worker(pos, ss + 1, -rbeta, -rbeta + 1, rdepth, !cut_node);

            pos.undo_move(m);

            if (value >= rbeta) {
                if ((ss + 1)->hangs < ss->ply) ss->hangs = (ss + 1)->hangs;
                // The bound and the capture stay in the hash table, a ply deeper than
                // the search below the capture. Known from Stockfish (Michael Chaly, 2020)
                if (!stop.load(std::memory_order_relaxed) && !(sp.path_from && rdepth >= sp.path_from && ss->hangs < ss->ply))
                    TT.save(node_key, value_to_tt(value, ss->ply), false, BOUND_LOWER, rdepth + 1, m, tt_store_eval);
                return value;
            }
        }
    }

    // A small ProbCut from the hash entry alone: a lower bound far above beta ends the
    // node though the entry is up to four plies short. In check too, where Stockfish
    // had it first (Michael Chaly, 2021, and at every node Shawn Xu, 2024)
    const Value far_above = Value(beta + sp.small_pc);
    if (!pv_node && bounds_hold && !left_out && (tt_bound_probed & BOUND_LOWER) && tt_depth >= depth - 4
        && tt_value >= far_above && std::abs(int(beta)) < VALUE_KNOWN_WIN && std::abs(int(tt_value)) < VALUE_KNOWN_WIN) {
        ss->hangs = entry_hangs;
        return far_above;
    }

    // ================================================================
    // Staged move generation: the TT move, then captures and promotions,
    // then quiets, each phase generated only if no cutoff came before.
    // ================================================================

    Value best_value = -VALUE_INFINITE;   // it also takes the bounds that quiet moves pruned by futility claim
    int moves_played = 0;
    int moves_met = 0;   // the legal moves met, pruned ones too: a move's rank

    // For the histories after a cutoff: the quiet moves searched without one, and the entries of such captures
    Move quiets_failed[63];
    int16_t* takes_failed[64];
    int quiet_count = 0, take_count = 0;
    Value best_try = -VALUE_INFINITE;   // the most that a quiet move searched here was worth (tail_ends)

    // Singular extension: check if TT move is significantly better than alternatives. A PV node asks too, but only with much
    // depth left. The test costs little of such a node's search, near the leaves it costs more than it brings
    int singular_extension = 0;
    Move tested_best = MOVE_NONE;   // the best move of a test that found the hash move not singular (test_second, test_less)
    bool node_deeper = false;   // whether the test gave every move of the node a ply
    const bool near_root = sp.sing_pv_top && depth >= iter_depth - sp.sing_pv_top && ss->ply <= sp.sing_pv_ply;
    if (tt_move != MOVE_NONE && (!pv_node || depth >= grown(sp.sing_pv, sp.grow_sing) || near_root) && tt_depth >= depth - 4 && depth >= sp.sing_min &&
        (tt_bound_probed & BOUND_LOWER) && abs(tt_value) < VALUE_KNOWN_WIN
        // No singular test inside a verification search: the inner test's
        // reset of excluded_move would wipe the outer exclusion
        && !ss->excluded_move) {
        // Where the hash value is above beta the bound comes from beta, so the
        // test asks whether another move nearly reaches what the node needs (the
        // fail-high singular moves of Anantharaman, Campbell and Hsu, 1988)
        Value sBeta = Value(std::min(tt_value, beta) - depth * sp._singular_margin
                            * (pv_node ? sp.sing_pv_margin : ttPv ? sp.flag_sing : on_trunk ? sp.trunk_sing : 100) / 32000);
        ss->excluded_move = tt_move;
        // The verification searches this same node without its hash move, so it keeps the node's own label. It takes a
        // sixth of all nodes, so it goes to less than half of the depth
        const int half = (depth - sp.sing_less + (depth >= 14 ? sp.sing_deep : 0)) / 2;
        Value singular_value = search_worker(pos, ss, sBeta - 1, sBeta, std::max(1, half), cut_node);
        ss->excluded_move = MOVE_NONE;
        if ((sp.test_second || sp.test_less) && singular_value >= sBeta) {   // the test keeps its best move in an entry of its own
            bool has_entry;
            const TTEntry of_test = TT.probe(pos.key() ^ uint64_t(tt_move.raw()) * 0x9E3779B97F4A7C15ULL, has_entry);
            if (has_entry) tested_best = of_test.move();
        }
        if (singular_value < sBeta) {
            // All moves of the node go a ply deeper, as in Stockfish, and the TT
            // move by one more where the rivals fail well below the bound, by two
            // where they fail by more than three centipawns a ply
            const int short_by = sBeta - singular_value + sp.sing_corr * std::abs(correction) / 100;
            if (short_by > depth * sp.dext_margin / 16) singular_extension = short_by > sp.sing_triple * depth ? 2 : 1;
            if (pv_node && !sp.sing_pv_all) singular_extension = std::min(sp.sing_pv_ext, 1 + singular_extension);   // the hash move alone
            else {
                if (pv_node) singular_extension = std::min(sp.sing_pv_ext - 1, singular_extension);
                depth++;
                node_deeper = true;
            }
        } else if (pv_node && !sp.sing_pv_cut) {   // no cut and no ply less there
        } else if (singular_value >= beta && depth <= sp.multi_upto && !(sp.trunk_multi && on_trunk)) {
            // Multi-cut: other moves beat beta too
            return singular_value;
        } else if (tt_value >= beta) {
            // Not singular but expected to beat beta: a negative extension
            singular_extension = -2 + (depth >= 14 ? sp.neg_less : 0);
        } else if (cut_node) {
            singular_extension = -3 + (depth >= 14 ? sp.neg_less : 0);
        }
    }

    // What the rules of the move loop read of the node, once for all its moves. An eval at beta or above counts as
    // improving too, and a node whose hash entry came from a PV node still counts as on the PV
    const bool improving = ss->improving || (!in_check && eval >= beta);
    const bool on_pv = pv_node || ttPv;
    const bool all_node = !pv_node && !cut_node;
    const int gap_eval = in_check ? ss->static_eval : sp.gap_hash ? refined_eval : eval;   // in check the one carried from two plies back
    const int rank_node_part = RANK_OFFSET - (pv_node ? RANK_PV_NODE : 0) + (on_pv ? RANK_ON_PV : 0);
    const int rank_slope = improving ? 512 : 512 + RANK_NOT_IMPROVING;   // of the logarithms' product, 512ths
    // By how many nodes at the children's ply have cut, three and more alike
    const int cutoffs_part[4] = {0, 0, (LMR_CUTOFFS_2 + (all_node ? LMR_CUTOFFS_ALL : 0)) * sp.lmr_cutoffs / 100,
                                 (LMR_CUTOFFS_2 + LMR_CUTOFFS_3 + (all_node ? LMR_CUTOFFS_ALL : 0)) * sp.lmr_cutoffs / 100};
    // Whether the node's last search was deep enough to speak here
    const bool told = depth >= 8 && tt_bound_probed != 0 && tt_depth * 2 >= depth;
    const bool critical = told && !pv_node && std::abs(tt_value - beta) <= 20;
    const int lmr_node_part = sp.lmr_offset + sp.lmr_deep * std::max(0, depth - 8) - (critical ? sp.crit_less : 0)
                            + ((cut_node ? sp.cut_deep : 0) + (all_node ? sp.all_deep : 0) - (on_pv ? sp.pv_deep : 0))
                                  * std::max(0, depth - 10)
                            - sp.lmr_correction * std::abs(correction) / 100 - (on_pv ? sp.lmr_on_pv : 0)
                            + (cut_node ? sp.lmr_cut + (tt_move == MOVE_NONE && !left_out ? sp.lmr_cut_no_hash : 0) : 0)
                            + (tt_move.is_capture() ? sp.lmr_hash_capture : 0) - sp.near_less * std::max(0, 4 - ss->ply)
                            - (on_trunk ? sp.trunk_less : 0) - sp.widen_iter * std::clamp(iter_depth - 16, 0, 8)
                            + (iter_depth < 10 ? 0 : iter_depth & 1 ? -sp.breathe : sp.breathe)
                            - (worker->score_step < 0 ? 0 : sp.wild_less * (std::min(worker->score_step, 48) - 12) / 12);
    const QuietRows rows(worker, ss, stm);
    PieceToHistory& pawn_row = worker->pawn_odds[uint32_t(pos.pawn_key()) & (PAWN_ROWS - 1)];
    PieceToHistory& own_row = worker->own_odds[uint32_t(pos.nonpawn_key(stm)) & (OWN_ROWS - 1)];
    ss->voices.apart = rows_apart(ss);

    // What the node says of the chance of its quiet moves, but for the parts that the move decides (node_voices). A null
    // move has no place, so its child stands apart
    static constexpr uint8_t PARENT_RANK[17] = {8, 0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7};
    NodeOdds& node_odds = worker->node_odds;
    const int node_label = (pv_node ? 2 : cut_node ? 1 : 0) + (in_check ? 3 : 0);
    const int from_beta = in_check ? 0 : std::clamp(int(eval) - int(beta), -400, 400);
    int32_t& node_gap = node_odds.gap[node_label][(from_beta + 425) / 50];
    int32_t& node_line = node_odds.line[PARENT_RANK[std::min((ss - 1)->move_count, 16)]]
                                       [(prev_move.is_capture() ? 1 : 0) + (ss->improving ? 2 : 0) + (on_pv ? 4 : 0)];
    int32_t (&node_hash)[2] = node_odds.hash[(tt_move != MOVE_NONE ? 2 : 0)
                                             + (!found ? 0 : 1 + (tt_bound_probed & BOUND_LOWER ? 4 : 0)
                                                             + (tt_bound_probed & BOUND_UPPER ? 8 : 0)
                                                             + (tt_value >= beta ? 16 : 0)
                                                             + (tt_depth >= depth - 3 ? 32 : 0))];

    std::optional<CheckSquares> check_squares;   // worked out for the first move

    // A move may be pruned once a searched one is not lost (before the first, best_value is as low as it can be), and while
    // the side to move has a piece. With king and pawns alone every move may matter (zugzwang)
    auto may_prune = [&]() -> bool { return best_value > -VALUE_TB_WIN_IN_MAX_PLY && own_pieces >= 1; };

    // Late move pruning: no quiet move is searched once the node has met this many legal moves. Not in check. A node
    // that has reached the count stays past it, since the moves met and the best value only grow and a raised alpha
    // only lowers the depth. The rule is Stockfish's (Gary Linscott, 2013, and VoyagerOne, 2017). One thing in it is
    // ours: the count is a quarter longer at depths 1 and 2, where its last moves still bring more than they cost, and
    // a quarter shorter below, where hardly one in a hundred of them beats alpha
    static constexpr auto MOST_MOVES = [] {   // by whether the node improves and its depth
        std::array<std::array<int16_t, 64>, 2> t{};
        for (int n = 0; n < 64; ++n) {
            const int moves_100 = (LATE_COUNT + n * n) * (n <= 2 ? LATE_COUNT_NEAR : LATE_COUNT_DEEP);
            t[0][n] = int16_t(moves_100 / 200);
            t[1][n] = int16_t(moves_100 / 100);
        }
        return t;
    }();
    static_assert(MOST_MOVES[0][63] > MAX_MOVES);   // so a deeper node has no limit either
    auto quiet_moves_done = [&]() -> bool {
        return !in_check && !(follows && pv_node) && may_prune()
            && moves_met * 100 >= MOST_MOVES[improving][std::min(depth, 63)]
                                      * (sp.late_pct + (on_trunk ? sp.trunk_count : 0) + sp.count_iter * std::clamp(iter_depth - 16, 0, 8));
    };

    // Set by the first quiet move that futility drops. The order reads the same log odds as the depth it was judged at, so
    // those after it stand hardly better, and the list ends there. Ethereal ends its quiet moves so (Andrew Grant)
    bool list_ends = false;

    // The squares whose pieces may have a generated move that is illegal: the king's and those of the pieces that shield
    // him. In check the lists hold the others' moves that answer it alone. An en passant capture is looked at in any case
    const Bitboard may_be_illegal = pos.king_blockers(stm) | square_bb(pos.king_sq(stm));

    // The squares that the other side attacks, and those that its sliders do. Every square until the quiet moves' order
    // works them out
    Bitboard attacked = BB_ALL, on_open_lines = BB_ALL;

    // How bad the chance of a quiet move may be before it is pruned for any loss by exchange, by what the node is expected
    // to do. At an all node the dropped move may have been the one that beats alpha, and nobody looks again. At a cut node
    // the first moves decide, and the parent checks an answer that fails low
    const int loss_bar = all_node ? QUIET_LOSS_BAR_ALL : cut_node ? QUIET_LOSS_BAR_CUT : QUIET_LOSS_BAR_PV;

    // Teaches the correction history how far the node's value lies from its eval. Not at a PV node or at depth 1, not in a
    // singular test, whose value omits the hash move, and nothing of known wins and known endgames
    const auto teach_eval = [&](Value value, int noise) {
        if (sp.corr_rule) {   // the yardstick hears every depth and the PV, and nothing of a capture that cuts
            if (!left_out && !in_check && !known_eg && noise != CORRECTION_NOISE_TAKE && std::abs(value) < VALUE_KNOWN_WIN
                && std::abs(eval) < VALUE_KNOWN_WIN)
                teach_yardstick(pos, value - eval, depth);
            return;
        }
        if (!pv_node && (!left_out || sp.test_corrects) && !in_check && !known_eg && depth >= 2 && std::abs(value) < VALUE_KNOWN_WIN
            && std::abs(eval) < VALUE_KNOWN_WIN)
            // The deeper the search, the less noise its lesson has (corr_depth, 0 for all alike, at depth 3 as ever)
            teach_correction(pos, ss, value - eval, noise * 100 / std::max(50, 100 + sp.corr_depth * (depth - 3)));
    };

    // Whether the node's last search, not much shallower than this one, had proved the opposite (disputed)
    const auto turned = [&](Value value, int other) -> bool {
        return sp.disputed && depth >= 6 && tt_bound_probed == other && tt_depth >= depth - 4
            && (other == BOUND_UPPER ? tt_value < value : tt_value > value);
    };

    // Whether the node's value holds on this line alone (path_from), and what the hash table then keeps: the move and the
    // static eval, without a bound
    const auto on_path_alone = [&]() -> bool { return sp.path_from && depth >= sp.path_from && ss->hangs < ss->ply; };
    const auto keep_by_line = [&](Move m, Value value, Bound bound) {
        TT.save(node_key, tt_store_eval != VALUE_INFINITE ? tt_store_eval : VALUE_ZERO, pv_node, BOUND_NONE, 0, m, tt_store_eval);
        if (sp.path_line && std::abs(value) < VALUE_KNOWN_WIN)
            worker->line_bounds[node_key % LINE_BOUNDS] = {node_key, pos.key_back(ss->ply - ss->hangs), int16_t(value),
                                                           uint8_t(std::min(depth, 126)), uint8_t(bound)};
    };

    // Searches one move. Returns true on a beta cutoff. What no move changes is captured by value, which saves a load at
    // each use
    auto search_move = [&, ss, beta, cut_node, left_out, tt_move, tt_value, tt_depth, tt_bound_probed, in_check, eval, pv_node,
                        on_pv, all_node, own_pieces, may_prune, may_be_illegal, singular_extension, gap_eval, rank_slope,
                        rank_node_part, lmr_node_part, node_label, loss_bar](Move m, bool is_quiet) -> bool {
        if (stop.load(std::memory_order_relaxed) || m == left_out) return false;

        // Generated moves are pseudo-legal already, and most need no further look
        if (((may_be_illegal & square_bb(m.from())) || m.is_en_passant()) && !pos.legal(m, true)) return false;
        ++moves_met;
        TT.prefetch(pos.key_after(m));   // the child's hash entry loads during the pruning tests below

        // What the pruning rules and the reduction read of the move, once for all of them: whether it gives check, its
        // log odds or its history, and in 1024ths of a ply what its rank and the node alone take off its depth
        const Piece mover = pos.piece_on(m.from());
        const PieceType pt = piece_type_of(mover);
        if (!check_squares) check_squares.emplace(pos);
        const bool gives_chk = check_squares->gives_check(pos, m, pt);
        // Of a quiet move, in points of the tables. Its history is for the reduction alone, but it loads during the tests
        const int odds = is_quiet ? find_voices(worker, ss, pawn_row, own_row, mover, m, ss->voices) : 0;
        // And what the node says of it at its place among the searched ones: the first four apart, then to the 6th, the
        // 9th, the 15th, and all later ones together
        NodeVoices node_voices{};
        if (is_quiet) {
            static constexpr uint8_t BAND[16] = {0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7};
            const int band = BAND[std::min(moves_played, 15)];
            node_voices = {{&node_odds.place[node_label][std::min(depth, 16) - 1][band], &node_gap, &node_line,
                            &node_hash[m == tt_move ? 1 : 0],
                            &node_odds.mover[pt][gives_chk ? 1 : 0]}};
        }
        const QuietHistory history = is_quiet ? quiet_history(rows, pt, m) : QuietHistory{};
        const PieceType captured_pt = m.is_capture() ? pos.victim_of(m) : PT_NONE;
        int16_t* const take_entry = m.is_capture() ? &worker->capture_history[mover][m.to()][captured_pt] : nullptr;
        const int cap_hist = take_entry ? *take_entry : 0;
        const int log_product = log_table[std::min(depth, 255)] * log_table[moves_met];
        const int rank_reduction = log_product * rank_slope / 512 * sp.rank_pct / 100 + rank_node_part;

        // Pruning. A move is judged at the depth its rank leaves it, never a promotion. The shape of these rules is
        // Stockfish's, the units are ours: pruning on the reduced depth by VoyagerOne (2016), futility there with the
        // history in it and for captures by Michael Chaly (2020 and 2021), pruning by exchange at every depth after
        // Joona Kiiski (2010) and Stefano80 (2016), a capture's history in it by Dubslow (2024), after Ethereal
        if (may_prune() && !m.is_promotion() && !(follows && pv_node && is_quiet)) {
            int left = depth - 1 - rank_reduction / LMR_PLY;
            // A node in check has no eval, and a known win's is no scale for a margin
            const bool eval_tells = !in_check && std::abs(int(eval)) < VALUE_KNOWN_WIN;
            if (m.is_capture() || gives_chk) {
                // A capture without check goes when the eval, a margin, the piece it takes and its history do not beat
                // alpha together
                if (!gives_chk && left < CAPTURE_FUT_DEPTH && eval_tells
                    && eval + sp.cap_fut + sp.cap_fut_ply * left + CAPTURE_FUT_VICTIM[captured_pt]
                       + CAPTURE_FUT_HIST * cap_hist / 1024 <= alpha)
                    return false;
                // A capture or a quiet check goes when it loses more by exchange than its depth and history allow. Not
                // where it gives up our last piece while we stand worse than a draw, which may lead to stalemate
                const bool may_stalemate = alpha < VALUE_DRAW && own_pieces == 1 && pt != PAWN && pt != KING;
                if (!may_stalemate
                    && !pos.see_ge(m, Value(-((sp.cap_exchange + (all_node ? sp.cap_all : cut_node ? sp.cap_cut : 0)) * depth
                                              + sp.cap_see_hist * cap_hist / 1024))))
                    return false;
            } else {
                // The log odds of any other quiet move move the depth it is judged at, most at depths 8 and 9
                left += plies_of_odds(odds * sp.quiet_odds / 100 + sp.odds_offset, depth);
                // It goes when the eval and a margin stay well below alpha. That sum is the most the move is worth, so the
                // node still claims an upper bound
                if (left < QUIET_FUT_DEPTH && eval_tells) {
                    const int sum = eval + (sp.fut_base + QUIET_FUT_PLY * left) * sp.fut_pct / 100 + (eval > alpha ? sp.fut_above : 0)
                                  + sp.fut_corr * std::abs(correction) / 100 + sp.fut_iter * std::clamp(iter_depth - 16, 0, 8);
                    if (sum + QUIET_FUT_SHORT <= alpha) {
                        best_value = std::max(best_value, Value(sum));
                        list_ends = sp.list_ends;
                        return false;
                    }
                }
                // And when it loses more by exchange than its chance can bear. A loss of 110 centipawns takes a unit off the
                // log odds, at every depth alike, counted in our own searches where the test was left out. What is left has
                // to stand above a bar that falls with the depth. This is ours. Nothing can take the move where the square it
                // enters is not attacked and no slider looks through the one it leaves, and no more than the piece can be lost
                if ((attacked & square_bb(m.to())) | (on_open_lines & square_bb(m.from()))) {
                    const int spare = odds_of(odds) + node_voices.sum()
                                    + int(int64_t(loss_bar + sp.loss_bar + sp.loss_ply * depth) * 65536 / 100);
                    const int may_lose = sp.quiet_loss * std::max(spare / 1024, 0) / 64;
                    if (PIECE_VALUE[pt] > may_lose && !pos.see_ge(m, -may_lose)) return false;
                }
            }
        }

        // Extensions, three plies at the most: the singular test's for the hash move, and a ply each for a check that wins
        // 123 and more by exchange, for a recapture at a PV node that loses nothing (the chessprogramming wiki's), and
        // where nothing else extends for every move of a side that is in check for the third time in a row, since late
        // moves of such a line would be reduced. From twice the iteration's depth on a move gets none of them
        const bool may_grow = ss->ply < 2 * iter_depth;
        int ext_count = m == tt_move ? singular_extension : 0;
        if (gives_chk && pos.see_ge(m, Value(sp.check_see))) ++ext_count;
        if (sp.recapture && pv_node && m.is_capture() && prev_move.is_capture() && m.to() == prev_move.to() && pos.see_ge(m, VALUE_ZERO))
            ++ext_count;
        if (sp.forcing && ss->forced_ply_count >= 3 && ext_count == 0 && depth >= 4) ++ext_count;
        if (!may_grow) ext_count = std::min(ext_count, 0);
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
        int rest = ss->carry;   // a move that is not reduced hands on what it was given (carry)
        if (reduced || (depth >= 2 && !pv_node)) {
            int r = rank_reduction + lmr_node_part - sp.lmr_rank * moves_met;
            // On the PV less again where the hash value beats alpha and where its search was as deep as this one
            if (on_pv)
                r -= ((tt_bound_probed != 0 && tt_value > alpha ? LMR_HASH_ABOVE : 0)
                   + (tt_depth >= depth ? LMR_HASH_DEEP + (cut_node ? LMR_HASH_DEEP_CUT : 0) : 0)) * sp.lmr_hash_pv / 100;
            // More where nodes at the child's ply keep cutting, and less for the hash move where they do not
            const int child_cutoffs = (ss + 1)->cutoff_count;
            r += cutoffs_part[std::min(child_cutoffs, 3)];
            if (m == tt_move && child_cutoffs <= 1) r -= sp.lmr_hash_move;
            if (m == tested_best) r -= sp.test_less;
            // One move in eight has its turn at each iteration, another eighth at the next (turn_look)
            if (reduced && sp.turn_look && depth >= 8 && ((unsigned(m.raw()) * 0x9E3779B1u >> 20) + iter_depth) % 8 == 0) r -= sp.turn_look;
            // How far the move fell short when it was last searched: a near miss loses less depth and a far one more, by the
            // law of the root's moves. Its child's entry holds a bound, which speaks from half of this node's depth on. One that
            // says only how much the move is worth at least tells nothing unless that reaches alpha
            if (reduced && (sp.last_short || sp.rise_less) && depth >= sp.last_short_from && m != tt_move && std::abs(alpha) < VALUE_KNOWN_WIN) {
                const TTEntry last = TT.peek(pos.key_after(m));
                if (last.depth() * 2 >= depth && std::abs(last.value()) < VALUE_KNOWN_WIN) {
                    const int gap = alpha + last.value();
                    if ((last.bound() & BOUND_LOWER) || gap <= 0)
                        r += std::clamp((gap - 30) * 10, -300, LMR_PLY) * sp.last_short / 100;
                    // And less where its search found more in the move than the child's static eval had promised (rise_less)
                    if ((last.bound() & BOUND_LOWER) && last.eval() != VALUE_INFINITE)
                        r -= std::clamp((int(last.eval()) - int(last.value())) * 8, 0, LMR_PLY) * sp.rise_less / 100;
                }
            }
            if (reduced && told && (tt_bound_probed & BOUND_LOWER) && best_value < tt_value - 25)
                r -= pv_node ? sp.fall_pv : cut_node ? sp.fall_cut : 0;
            if (is_quiet) {
                r -= int(int64_t(LMR_MAIN * history.main + LMR_ONE_PLY * history.one_ply + LMR_TWO_PLY * history.two_ply)
                         * (depth >= 8 ? sp.lmr_hist_deep : sp.lmr_hist) / 100 / 1024);
                // How far the eval falls short of alpha
                if (std::abs(alpha) < VALUE_TB_WIN_IN_MAX_PLY)
                    r += sp.lmr_gap * std::clamp(alpha - gap_eval, LMR_GAP_MIN, LMR_GAP_MAX) / 100;
            } else if (m.is_capture()) {
                r -= LMR_VICTIM[captured_pt] + sp.lmr_cap_hist * cap_hist / 1024;
            }
            if (all_node) r += r * sp.lmr_all / (LMR_ALL_PLY * depth + LMR_ALL_OFFSET);

            if (reduced) {
                // The sum's whole plies shallower, or up to LMR_DEEPER deeper, and a ply deeper again at a PV node.
                // The plies added share the three of the extensions and end where those do. They buy accuracy where a
                // result is still open. In a decided game only depth finds the mate, and the plies of one line take it
                // from all others, so none is added
                if (pv_node && depth >= 12 && moves_met <= sp.pv_top) r = std::min(r, 0);
                r += sp.carry * ss->carry / 100;
                const int most = may_grow && !decided_game ? std::min(3 - ext_count, sp.lmr_deeper) : 0;
                new_depth = std::max(1, full_depth + std::min(-r / LMR_PLY, most));
                rest = std::clamp(r - (full_depth - new_depth) * LMR_PLY, 0, LMR_PLY) - LMR_PLY / 2;
                new_depth += pv_node ? sp.pv_ply : 0;
            } else {
                // The first move loses up to two plies. In practice a guess at a cut node does and a hash move does not
                if (tt_move == MOVE_NONE && !left_out) r += LMR_FIRST_NO_HASH;
                new_depth -= (r > sp.lmr_first ? 1 : 0) + (r > sp.lmr_first + LMR_FIRST_SECOND && full_depth > 2 ? 1 : 0);
            }
        }
        if (sp.hash_tail && pv_node && m == tt_move && new_depth < 1 && tt_depth > 1 && iter_depth > 8) new_depth = 1;
        if (sp.line_keeps && pv_node && m == tt_move && may_grow) {
            const TTEntry last = TT.peek(pos.key_after(m));
            if (last.bound() != BOUND_NONE && last.depth() > new_depth) new_depth = std::min(last.depth(), new_depth + sp.line_keeps);
        }

        // The child reads the move, its piece, its place among the moves searched and its reduction (the hindsight
        // rule), which leaves the extensions out and is below 0 for a move searched deeper
        note_move(worker, ss, in_check, m, mover);
        ss->voices.speaks = is_quiet && !m.is_promotion();
        ss->move_count = moves_played + 1;
        ss->reduction = reduced ? full_depth - new_depth : 0;

        if (!pos.do_move(m)) return false;
        prefetch_eval_cache(pos.key());
        (ss + 1)->carry = rest;

        Value value;
        if (reduced) {
            // LMR: reduced zero-window search. Its child is an expected cut node, at a cut node too: a cut node whose
            // first move did not cut is acting as an all node, and an all node's children are cut nodes (Knuth and
            // Moore's node types, as the chessprogramming wiki gives them)
            value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, new_depth, true);
            // A reduced move that beats alpha is searched again unreduced
            // with a zero window. Its depth follows the reduced score: far
            // above the current best earns a ply more, barely above it a
            // ply less, and in a decided game none earns more. Only a PV node
            // whose score lands inside (alpha, beta) then pays for the full
            // window, as a PV child.
            ss->reduction = 0;   // the re-search is not a reduced child: the child's hindsight rule reads this
            (ss + 1)->carry = ss->carry;
            if (value > alpha) {
                const SPSAParams& sp = SPSAParams::get();
                const bool on_trunk = ss->lost <= sp.trunk_lost;
                const int r_depth = full_depth
                                  + (new_depth < full_depth && !decided_game
                                     && (value > best_value + sp.second_deeper || (sp.trunk_confirm && on_trunk)) ? 1 : 0)
                                  - (value < best_value + sp.second_shallower && !(sp.trunk_second && on_trunk) ? 1 : 0);
                // Not at a depth the reduced search already ran. The flag keeps the
                // child from its internal iterative reduction
                if (r_depth > new_depth) {
                    (ss + 1)->re_search = true;
                    value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, r_depth, !cut_node);
                    (ss + 1)->re_search = false;
                }
                if (pv_node && value > alpha && (value < beta || sp.open_at_beta))
                    value = -search_worker(pos, ss + 1, -beta, -alpha, r_depth, false);
            }
        } else if (moves_played > 0) {
            // PVS: at depth 1, where no move is reduced, the moves after the first get a zero-window scout search
            value = -search_worker(pos, ss + 1, -alpha - 1, -alpha, full_depth, !cut_node);
            if (value > alpha && (value < beta || (pv_node && sp.open_at_beta)))
                value = -search_worker(pos, ss + 1, -beta, -alpha, full_depth, false);
        } else
            // First move: full window search. At a non-PV node the child is the opposite node type
            value = -search_worker(pos, ss + 1, -beta, -alpha, new_depth, all_node);

        pos.undo_move(m);
        if (stop.load(std::memory_order_relaxed)) return false;   // a stopped search's value is not used

        // A cut hangs on what its move's value hangs on, a node that fails low on all of them. A repetition of the node
        // itself or of one below it holds wherever the position comes up
        ss->hangs = value >= beta ? (ss + 1)->hangs : std::min(ss->hangs, (ss + 1)->hangs);
        if (ss->hangs >= ss->ply) ss->hangs = Stack::NO_PLY;

        if (is_quiet) {
            teach_by_search(ss->voices, node_voices, value > alpha, depth);
            best_try = std::max(best_try, value);
        }

        if (value < beta) {
            ++moves_played;
            if (is_quiet && quiet_count < int(std::size(quiets_failed))) quiets_failed[quiet_count++] = m;
            if (take_entry && take_count < int(std::size(takes_failed))) takes_failed[take_count++] = take_entry;
            if (value > best_value) {
                best_value = value;
                best_move_found = m;
            }
            if (value > alpha) {
                alpha = value;
                // Once a move raised alpha without a cutoff, the other moves of a PV node are searched shallower. The
                // rule is Stockfish's (Stephane Nicolet, 2022)
                if (depth >= RAISED_MIN_DEPTH && depth < grown(sp.raised_max, sp.grow_raised) && std::abs(value) < VALUE_TB_WIN_IN_MAX_PLY)
                    depth = std::max(1, depth - sp.raised_plies);
            }
            return false;
        }

        // One cutoff more at this ply, unless a non-PV node had it from a move extended by two plies or more. The hash
        // move's count the one that the singular test gave the whole node
        best_value = value;
        ss->cutoff_count += pv_node || ext_count + (node_deeper && m == tt_move ? 1 : 0) < 2 ? 1 : 0;

        // The histories learn the move that cut and the moves that failed before it. The bonus rests on a depth one higher
        // where the static eval did not foresee the cutoff, is larger for the hash move and grows with the moves that
        // failed. The penalty is far larger, and falls by a tenth with each failed quiet move. The quiet moves pay only
        // where a quiet move cuts, since a capture that cuts says nothing of which quiet move was right. The reply tables
        // learn about seven times slower than the main one. The shape and the rates are Stockfish's, in these tables'
        // units: the rates apart by Shawn Xu (2024) and KazApps (2025), the falling penalty by Michael Chaly (2025) and
        // the higher depth by Shreeyans Dodda (2026), after Stormphrax, Viridithas and Alexandria
        const int learn_depth = depth + (!in_check && eval <= value ? sp.learn_more : 0);
        int bonus = std::clamp(sp.bonus_ply * learn_depth - BONUS_OFFSET, 0, sp.bonus_max) + (m == tt_move ? BONUS_HASH_MOVE : 0);
        bonus += bonus * moves_played / BONUS_FAILED;
        const int penalty = std::clamp(sp.penalty_ply * learn_depth - PENALTY_OFFSET, 0, sp.penalty_max);
        if (is_quiet) {
            teach_quiet(worker, ss, in_check, mover, m, bonus * BONUS_MAIN / 100,
                        (bonus * BONUS_ONE_PLY / 100 + BONUS_ONE_PLY_OFFSET) * sp.reply_step / 100,
                        bonus * BONUS_TWO_PLY / 100 * sp.reply_step / 100);
            int malus = -(penalty * PENALTY_MAIN / 100);
            for (int i = 0; i < quiet_count; ++i) {
                const Move failed = quiets_failed[i];
                malus = malus * sp.penalty_fade / 100;
                teach_quiet(worker, ss, in_check, pos.piece_on(failed.from()), failed, malus,
                            malus * PENALTY_ONE_PLY / 1000 * sp.reply_step / 100, malus * PENALTY_TWO_PLY / 1000 * sp.reply_step / 100);
            }
        } else if (take_entry)
            history_step(*take_entry, bonus * BONUS_CAPTURE / 100);
        for (int i = 0; i < take_count; ++i) history_step(*takes_failed[i], -(penalty * PENALTY_CAPTURE / 100));

        if (on_path_alone()) {
            keep_by_line(m, value, BOUND_LOWER);
            return true;
        }
        TT.save(node_key, value_to_tt(value, ss->ply), pv_node || (sp.flag_keep && ss->on_pv) || turned(value, BOUND_UPPER), BOUND_LOWER, depth, m, tt_store_eval,
                sp.trunk_store && ss->lost <= sp.trunk_lost ? 0 : sp.tt_store_slack);
        // The node is worth at least `value`, so an eval below it was too low. What a capture wins says little of that
        if (value > eval) teach_eval(value, m.is_capture() ? CORRECTION_NOISE_TAKE : CORRECTION_NOISE_CUT);
        return true;
    };

    // Phase 1: the TT move
    ss->hangs = Stack::NO_PLY;
    if (tt_move && search_move(tt_move, !tt_move.is_capture() && !tt_move.is_promotion())) return best_value;

    // Phase 2: promotions and good captures, which lose at most 70 by exchange. The others wait for phase 4
    MoveStorage<64> bad_storage;
    ScoredMove* const bad_captures = bad_storage.data();
    int bad_cap_count = 0;
    // The depth that decides how the quiet moves are ordered: a capture that raises alpha does not lower it
    const Depth order_depth = depth;
    {
        MoveStorage<MAX_MOVES> capture_storage;
        ScoredMove* const captures = capture_storage.data();
        ScoredMove* const cap_end = generate<MOVES_CAPTURES>(pos, captures);
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            const Move m = it->move;
            it->value = -1;   // the TT move, already searched, and those that wait
            if (m == tt_move) continue;
            if (m.is_promotion()) {
                it->value = 1800000 + m.promotion_type() * 10000;
                continue;
            }
            const int cap_hist = worker->capture_history[pos.piece_on(m.from())][m.to()][pos.victim_of(m)];
            if (pos.see_ge(m, Value(-70)))
                it->value = 1500000 + mvv_lva(pos, m) + cap_hist;
            else if (bad_cap_count < 64)
                bad_captures[bad_cap_count++] = {m, it->place, mvv_lva(pos, m) + cap_hist / 2};
        }
        for (ScoredMove* it = captures; it != cap_end; ++it) {
            std::swap(*it, *best_scored(it, cap_end));
            if (it->value < 0) break;
            if (search_move(it->move, false)) return best_value;
        }
    }

    // Phase 3: quiet moves, not once late move pruning's count is reached
    if (!quiet_moves_done()) {
        // The rows of the tables that order the quiet moves, beside the one by the move's squares: what is known of the
        // replies one, two, three and four plies back, the side to move's half of the pawn structure's row and of its own
        // pieces', and at plies 1 to 3 the low-ply table's. The first six load while the moves are generated
        const Piece our_pawn = make_piece(stm, PAWN);   // the first of our six pieces
        const bool low_ply = ss->ply >= 1 && ss->ply <= sp.low_plies;
        QuietScores scores;
        scores.rows[0] = replies_to(ss, 1).one_ply_odds[0];
        scores.rows[1] = replies_to(ss, 2).two_ply_odds[0];
        scores.rows[2] = replies_to(ss, 3).one_ply_odds[0];
        scores.rows[3] = replies_to(ss, 4).two_ply_odds[0];
        scores.rows[4] = sp.pawn_table ? pawn_row[our_pawn] : no_replies.two_ply_odds[0];
        scores.rows[5] = own_row[our_pawn];
        scores.rows[6] = low_ply ? worker->low_ply_odds[ss->ply][our_pawn] : nullptr;
        prefetch_rows(pos, stm, scores.rows);

        // Nineteen lists of twenty have at most so many moves. They are looked at in one length, with the lowest score in
        // every entry that holds no move or one already picked, since no processor can guess how long a list is
        constexpr int SHORT_LIST = 48;
        MoveStorage<MAX_MOVES> quiet_storage;
        ScoredMove* const quiets = quiet_storage.data();
        std::fill_n(quiets, SHORT_LIST, ScoredMove{MOVE_NONE, 0, NOTHING_HERE});
        ScoredMove* quiet_end = generate<MOVES_QUIETS>(pos, quiets);

        // A quiet move's score is its log odds, its worth where it leaves a square that a lesser piece attacks, the
        // same taken off where it enters one, and a fixed amount for a direct check that loses little by exchange.
        // Those are known from Stockfish: Michael Chaly (leaving, 2022, in part an idea of Koivisto's), rn5f107s2
        // (entering, 2023) and mstembera (checks, 2022). The squares a lesser piece attacks, by the type of the piece
        // that moves:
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
        scores.hash_score = sp.bar_first ? NOTHING_HERE : -1;
        scores.shields = check_squares->blockers;
        std::copy_n(check_squares->from, 6, scores.checks);
        const int quiets_made = int(quiet_end - quiets);
        int32_t quiet_odds[MAX_MOVES];
        ScoredMove* to_check[MAX_MOVES];
        ScoredMove** const to_check_end = low_ply ? score_quiets<7>(scores, quiets, quiet_end, quiet_odds, to_check)
                                                  : score_quiets<6>(scores, quiets, quiet_end, quiet_odds, to_check);
        std::fill_n(quiet_odds + quiets_made, 8, std::numeric_limits<int32_t>::max());
        const Bitboard leaves = (pos.pieces(stm, KNIGHT, BISHOP) & lesser[KNIGHT]) | (pos.pieces(stm, ROOK) & lesser[ROOK])
                              | (pos.pieces(stm, QUEEN) & lesser[QUEEN]);
        if (leaves)
            for (ScoredMove* it = quiets; it != quiet_end; ++it)
                if ((leaves & square_bb(it->move.from())) && it->move != tt_move)
                    it->value += LESSER_WORTH[(it->place >> 6) * 2 + 1];
        for (ScoredMove** it = to_check; it != to_check_end; ++it)
            if ((*it)->move != tt_move && pos.see_ge((*it)->move, Value(-ORDER_CHECK_LOSS)))
                (*it)->value += sp.order_check * ODDS / 1000;

        // Eval-change ordering from depth 9: a quiet move's change of the raw
        // static eval (the child's, from our side, less the node's) joins its
        // score, clamped to 300 cp, up to 64 moves a node.
        // Only children whose eval stands in their hash entry or in the eval
        // cache take part, since a fresh one costs more than the order gains.
        // key_after misses a new en passant square and lost castling rights, and
        // a child in check keeps no eval, so those children give none.
        if (order_depth >= 9 && !in_check && !known_eg && tt_store_eval != VALUE_INFINITE) {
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
                Value child = TT.peek_eval(after);
                if (child == VALUE_INFINITE) child = peek_eval_cache(after);
                if (child == VALUE_INFINITE && order_depth >= sp.fresh_from && pos.do_move(m)) {
                    if (!pos.is_check()) child = cached_evaluate(pos);
                    pos.undo_move(m);
                }
                if (child != VALUE_INFINITE) {
                    ++eval_ordered;
                    it->value += sp.order_eval * std::clamp(-int(child) - int(tt_store_eval), -300, 300);
                }
            }
        }

        if (sp.test_second && tested_best != MOVE_NONE)
            for (int i = 0; i < quiets_made; ++i)
                if (quiets[i].move == tested_best) {
                    quiets[i].value = std::numeric_limits<Value>::max() / 2;   // before all others, and no bar for it
                    quiet_odds[i] = std::numeric_limits<int32_t>::max();
                }

        // THE BAR BEFORE THE MOVES (bar_first), as on branch list-bar, with the lab's own numbers
        if (sp.bar_first) {
            const bool bar_stands = !in_check && std::abs(int(eval)) < VALUE_KNOWN_WIN;
            const int ply_worth = std::max(QUIET_FUT_PLY * sp.fut_pct / 100, 1);
            const auto most_worth = [&](int left) {
                return eval + (sp.fut_base + QUIET_FUT_PLY * left) * sp.fut_pct / 100 + (eval > alpha ? sp.fut_above : 0);
            };
            int asked = std::numeric_limits<int>::min();
            Value most_gone = NOTHING_HERE;   // what the best that went is worth at most, kept for the end of the list (bar_late)
            // Neither the hash move nor the one left out nor one that is not legal speaks for those that go, and no check goes
            const auto judge_apart = [&](int i, bool legal, bool checks) {
                if (!legal) quiets[i].value = NOTHING_HERE;
                if (!legal || checks) quiet_odds[i] = std::numeric_limits<int32_t>::max();
            };
            const Bitboard look_at = pos.king_blockers(stm) | check_squares->blockers
                                   | (pos.pieces(stm, PAWN) & (stm == WHITE ? BB_RANK_7 : BB_RANK_2));
            for (int i = 0; i < quiets_made; ++i) {
                const Move m = quiets[i].move;
                if ((look_at & square_bb(m.from())) || m == left_out)
                    judge_apart(i, m != left_out && pos.legal(m, true),
                                check_squares->gives_check(pos, m, PieceType(quiets[i].place >> 6)));
                if (m == tt_move) quiet_odds[i] = std::numeric_limits<int32_t>::max();
            }
            for (int i = quiets_made; i-- > 0 && quiets[i].place >> 6 == KING;) {
                const Move m = quiets[i].move;
                if (m.is_castling()) judge_apart(i, pos.legal(m, true), check_squares->gives_check(pos, m, KING));
                else if (attacked & square_bb(m.to())) judge_apart(i, false, false);
            }
            while (!quiet_moves_done()) {
                if (bar_stands && may_prune()) {
                    const int left = depth - 1 - (log_table[std::min(depth, 255)] * log_table[moves_met + 1] * rank_slope / 512
                                                  * sp.rank_pct / 100 + rank_node_part) / LMR_PLY;
                    const int gap = alpha - QUIET_FUT_SHORT - most_worth(0);
                    const int spared = (gap < 0 ? gap - ply_worth + 1 : gap) / ply_worth + 1;
                    if (const int plies = std::min(spared, QUIET_FUT_DEPTH) - left; plies > asked) {
                        asked = plies;
                        const int n = std::min(depth, QUIET_ODDS_DEPTH_MAX);
                        const int points = (plies > 0 ? plies : plies - 1) * (QUIET_ODDS_PLY + QUIET_ODDS_CURVE * (n - 9) * (n - 8));
                        const int least = (points - sp.odds_offset) * 100 / std::max(sp.quiet_odds, 1) - 1;
                        const int best_gone = drop_hopeless(quiets, quiet_odds, quiets_made, least);
                        if (best_gone != std::numeric_limits<int32_t>::min())
                            most_gone = std::max(most_gone, Value(most_worth(left + plies_of_odds(best_gone * sp.quiet_odds / 100
                                                                                                 + sp.odds_offset, depth))));
                        if (!sp.bar_late) best_value = std::max(best_value, most_gone);
                    }
                }
                ScoredMove* const best = quiets_made <= SHORT_LIST ? best_scored<SHORT_LIST>(quiets, quiets + SHORT_LIST)
                                                                   : best_scored(quiets, quiet_end);
                if (best->value == NOTHING_HERE) break;
                best->value = NOTHING_HERE;
                quiet_odds[best - quiets] = std::numeric_limits<int32_t>::max();   // its own search speaks for it from now on
                if (search_move(best->move, true)) return best_value;
            }
            best_value = std::max(best_value, most_gone);
        } else
        // Pick-best through quiets
        for (ScoredMove* it = quiets; it != quiet_end; ++it) {
            const bool is_short = quiet_end - quiets <= SHORT_LIST;
            if (quiet_moves_done()) {
                // One of those left over has its turn at each visit, another one at the next iteration (turn_extra)
                if (!sp.turn_extra || depth < sp.turn_extra) break;
                ScoredMove* const turn = it + (uint32_t(node_key >> 32) + unsigned(iter_depth) * 7) % unsigned(quiet_end - it);
                if (turn->value != NOTHING_HERE && turn->move != tt_move && search_move(turn->move, true)) return best_value;
                break;
            }
            // What the first three tries found says what the rest can hope for (tail_ends)
            if (sp.tail_ends && quiet_count >= 3 && depth <= 8 && !in_check && may_prune()
                && best_try + sp.tail_ends * (depth + 1) <= alpha) break;

            // Pick best remaining
            std::swap(*it, is_short ? *best_scored<SHORT_LIST>(quiets, quiets + SHORT_LIST) : *best_scored(it, quiet_end));
            it->value = NOTHING_HERE;

            // Skip TT move (already searched in Phase 1)
            if (it->move == tt_move) continue;   // not by its -1 mark: a quiet's history can be -1 too

            if (search_move(it->move, true)) return best_value;
            if (list_ends) break;
        }
    }

    // Phase 4: the captures that wait
    for (int i = 0; i < bad_cap_count; ++i) {
        std::swap(bad_captures[i], *best_scored(bad_captures + i, bad_captures + bad_cap_count));
        if (search_move(bad_captures[i].move, false)) return best_value;
    }

    // A stopped search's result is incomplete: nothing below may store it or learn from it
    if (stop.load(std::memory_order_relaxed)) return VALUE_ZERO;

    // Checkmate or stalemate, unless a singular test left out the only legal move, which is singular then
    if (moves_met == 0) return left_out ? alpha : in_check ? -VALUE_MATE + ss->ply : draw_value(pos);

    // No legal move could be made (do_move refuses one when its state stack is full): the eval, never -INFINITE
    if (moves_played == 0) return eval;

    // A cutoff has returned already, so either a move raised alpha, at a PV node, or every move failed low. Then the node
    // says and stores a value drawn toward alpha, the more the shallower it is, since a shallow search knows little of how
    // far its moves fall short. This is ours. Stockfish draws the value of a cutoff toward beta (Michael Chaly, 2024). Not
    // in a singular test, whose extension hangs on that distance
    const bool failed_low = best_value <= original_alpha;
    if (failed_low && !left_out && std::abs(best_value) < VALUE_KNOWN_WIN && std::abs(original_alpha) < VALUE_KNOWN_WIN)
        best_value = (best_value * (depth + sp.fail_draw) + original_alpha) / (depth + sp.fail_draw + 1);
    // It has no best move, since the one that failed least is noise. It stores none, so the entry keeps the move an
    // earlier search found (TranspositionTable::save)
    if (failed_low && (ss - 1)->on_pv) ss->on_pv = true;
    const bool alone = on_path_alone();
    if (alone) keep_by_line(failed_low ? MOVE_NONE : best_move_found, best_value, failed_low ? BOUND_UPPER : BOUND_EXACT);
    else
    TT.save(node_key, value_to_tt(best_value, ss->ply), pv_node || (sp.flag_keep && ss->on_pv) || turned(best_value, BOUND_LOWER), failed_low ? BOUND_UPPER : BOUND_EXACT, depth,
            failed_low ? MOVE_NONE : best_move_found, tt_store_eval, sp.trunk_store && on_trunk ? 0 : sp.tt_store_slack);
    if (left_out && !sp.test_holds && !sp.test_corrects) return best_value;   // it omits the hash move, so it teaches nothing

    // Where every move failed low, the opponent's move that led here held, and its own side's tables learn it. A
    // capture earns a fixed step. A quiet move earns more with the depth and with how much better it did than
    // expected: it came late among its node's searched moves, or the value here lies well below the static eval of
    // this node or of its own. At shallow depth it takes one of those to earn any. The rule is Stockfish's
    // (VoyagerOne, 2015, Michael Chaly, 2023, and Daniel Monroe, 2025)
    if (failed_low && prev_pc != NO_PIECE && (!left_out || sp.test_holds)) {
        if (prev_move.is_capture()) {
            const PieceType victim = prev_move.is_en_passant() ? PAWN : pos.captured_type();
            history_step(worker->capture_history[prev_pc][prev_move.to()][victim], HELD_CAPTURE);
        } else if (!prev_move.is_promotion()) {
            int weight = HELD_OFFSET + std::min(HELD_PLY * depth, HELD_PLY_MAX);
            if ((ss - 1)->move_count >= HELD_LATE_RANK) weight += HELD_LATE;
            if (!in_check && best_value <= eval - HELD_EVAL_GAP) weight += HELD_BELOW_EVAL;
            if (parent_eval_known && best_value <= -(ss - 1)->static_eval - HELD_PARENT_GAP) weight += HELD_BELOW_PARENT;
            const int gain = int(int64_t(std::clamp(HELD_BONUS_PLY * depth - HELD_BONUS_OFFSET, 0, HELD_BONUS_MAX))
                                 * std::max(0, weight) * sp.held_pct / 100);
            if (gain > 0)
                teach_quiet(worker, ss - 1, (ss - 1)->forced_ply_count > 0, prev_pc, prev_move,
                            gain * HELD_MAIN / 10000, gain * HELD_ONE_PLY / 10000, gain * HELD_TWO_PLY / 10000);
        }
    }

    // best_value is only an upper bound here: it proves the eval too high when below it and nothing when above. The best
    // move is only the least bad, so whether it captures says nothing
    if (best_value < eval && !alone) teach_eval(best_value, CORRECTION_NOISE_LOW);
    return best_value;
}

} // namespace

// The printed score and the win, draw and loss estimate come from an ordered logit fitted to 257,775 scored moves of
// our own 40+0.4 games (OpenBench test 1397, network gen1024y_01q). With u = ln(men / 32), the side to move wins at
// score x with chance 1/(1+exp((a-x)/b)) and loses with 1/(1+exp((a+x)/b)), where a and b are cubics in u. a is
// the score at which the side to move wins half its games, so a score is printed as 100 x / a, and +1.00 means a
// 50% chance to win at any material. Refit when the network changes.
struct WinModel {
    double a, b;
};

static WinModel win_model(const Position& pos) {
    const double u = std::log(std::clamp(popcount(pos.pieces()), 2, 32) / 32.0);
    return {245.2858 + u * (19.8695 + u * (146.9472 + u * -52.7374)),
            80.6861 + u * (121.7756 + u * (170.1977 + u * 43.7177))};
}

// Prints an info line whose numbers are those of now. hashfull is the hash table's use in permille (a sample of its
// clusters), time the milliseconds since the search began
static void print_info(const std::string& before, uint64_t node_count, const std::string& after) {
    const int time_ms = ms_since(search_start);
    std::string line = std::format("{} nodes {} nps {} hashfull {}", before, node_count,
                                   time_ms > 0 ? node_count * 1000 / time_ms : 0, TT.hashfull());
    if (tb::max_men()) line += std::format(" tbhits {}", tb_hits.load(std::memory_order_relaxed));
    safe_output(std::format("{} time {}{}\n", line, time_ms, after));
    line_since_hit = true;
}

// Prints the info line of a root move with its PV. lower_bound marks its score as one
static void uci_info(const Position& pos, int depth, Value score, Move move, int multipv = 1, bool lower_bound = false) {
    if (tb_root_shown && std::abs(score) < VALUE_MATE_IN_MAX_PLY) score = tb_root_value;

    // seldepth is the deepest ply this thread's iteration reached. In MultiPV mode every line names its index, the best
    // one too (UCI: "for the best move/pv add multipv 1 in the string"). With one line, none does
    std::string line = std::format("info depth {} seldepth {}", depth, std::max(sel_depth, depth));
    if (params.multi_pv > 1) line += std::format(" multipv {}", multipv);

    const char* const bound = lower_bound ? " lowerbound" : "";
    const WinModel wm = win_model(pos);
    if (std::abs(score) >= VALUE_MATE_IN_MAX_PLY) {
        // In moves. Root moves are searched at ply 0, so a mate found at ply p is p + 1 plies from the root position
        const int mate_in = score > 0 ? (VALUE_MATE - score + 2) / 2 : -(VALUE_MATE + score + 1) / 2;
        line += std::format(" score mate {}{}", mate_in, bound);
    } else {
        // The side to move's score on the fitted scale. Known wins and sure table results are printed as they are, far
        // above any fitted score
        line += std::format(" score cp {}{}", std::abs(score) < VALUE_KNOWN_WIN ? int(std::lround(100.0 * score / wm.a)) : score,
                            bound);
    }
    if (params.show_wdl) {
        const int win = int(std::lround(1000 / (1 + std::exp((wm.a - score) / wm.b))));
        const int loss = std::min(int(std::lround(1000 / (1 + std::exp((wm.a + score) / wm.b)))), 1000 - win);
        line += std::format(" wdl {} {} {}", win, 1000 - win - loss, loss);
    }

    // The rest of the PV comes from the hash table. The printed line stops at the first position where the game is over
    // by the 50-move rule, repetition or insufficient material: moves past it are what fastchess reports as "PV
    // continues after fifty-move rule". The walk itself runs on, because its probes refresh the entries' ages and
    // stopping it early would change later searches
    const bool whole = multipv == 1 && !lower_bound;   // a finished iteration's line, which the next one follows (follow_pv)
    if (whole) {
        std::fill(std::begin(followed_line), std::end(followed_line), MOVE_NONE);
        followed_line[0] = move;
    }
    std::string pv = std::format(" pv {}", move);
    static thread_local const std::unique_ptr<Position> walk = std::make_unique<Position>();
    walk->set_from(pos);
    Key seen[33] = {pos.key()};
    walk->do_move(move);
    bool over = walk->is_draw();
    for (int n = 1; n < int(std::size(seen)); ++n) {
        bool found;
        const Move next = TT.probe(walk->key(), found).move();
        if (!found || !walk->legal(next) || std::find(seen, seen + n, walk->key()) != seen + n) break;
        seen[n] = walk->key();
        if (whole) followed_line[n] = next;
        if (!over) pv += std::format(" {}", next);
        if (!walk->do_move(next)) break;
        over = over || walk->is_draw();
    }
    const uint64_t node_count = nodes.load(std::memory_order_relaxed);
    print_info(line, node_count, pv);
    if (multipv == 1) last_line = {line, pv, node_count};
}

// A ponder or infinite search ends on the GUI's word only (UCI: "do not exit
// the search in ponder mode, even if it's mate"). A reply ready early (the
// depth limit, a forced mate) waits here for ponderhit or stop.
// After a ponderhit an infinite search still waits for stop.
void hold_reply(const SearchBudget& request) {
    while (!g_stop_requested) {
        const bool own_clock = !ponder_mode.load(std::memory_order_acquire) || take_ponderhit();
        if (own_clock && !request.infinite) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// The line before the reply. A search that stops inside an iteration has spent nodes and time that no line has told, so it
// repeats the last line of the move that it plays with the numbers of now. A GUI and a match runner that keep the last line
// then know what the move took. And after a ponderhit without a line since: a GUI files the lines printed while pondering
// under the ponder search (python-chess, and so lichess-bot, drops them), so such a reply would show none
void report_end() {
    const uint64_t node_count = nodes.load(std::memory_order_relaxed);
    if (!last_line.before.empty() && (node_count != last_line.nodes || (hit_taken && !line_since_hit)))
        print_info(last_line.before, node_count, last_line.after);
}

// After the reply is released: a played move's clock becomes the record the
// next own move samples its lag from. A search not on the clock records
// untimed, so the next one takes no sample.
void finish_clock(const SearchBudget& request) {
    if (!pending_clock.valid)
        return;
    if (!request.ponder || hit_taken) {
        const int own = ms_since(clock_start);
        prev_clock = {pending_clock.time_left, pending_clock.inc, pending_clock.ply, own, pending_clock.timed, pending_clock.score};
    }
    pending_clock.valid = false;
    pending_clock.has_sample = false;
}

// The root moves of one iteration, in the order that the main thread and every helper search them: the previous
// iteration's best move, captures by MVV-LVA, promotions, and quiet moves by history. Returns the list's end
static ScoredMove* ordered_root_moves(const Position& pos, ScoredMove* moves, Move best_before, int depth) {
    ScoredMove* const end = generate_root_moves(pos, moves);
    const SPSAParams& sp = SPSAParams::get();
    for (ScoredMove* it = moves; it != end; ++it) {
        const Move m = it->move;
        const int led = worker->root_led[int(m.from())][int(m.to())];
        it->value = m == best_before ? 2000000
                  : sp.rival_first && led && depth - led <= sp.rival_age ? 1500000 + led
                  : m.is_capture() ? 1000000 + mvv_lva(pos, m)
                  : m.is_promotion() ? 900000 + m.promotion_type() * 10000
                                     : main_history(worker, pos.piece_on(m.from()), m);
    }
    // Stable, so equal scores keep the generation order: std::sort orders ties
    // differently in libc++ and libstdc++, and the trees would differ
    std::stable_sort(moves, end, [](const ScoredMove& a, const ScoredMove& b) { return a.value > b.value; });
    return end;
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
    // It ended above or (fell) below its window, and the next iteration asks how far, a ply deeper (root_skip)
    bool no_height = false, fell = false;
};

// One root iteration at `depth`: the aspiration loop around a root PVS, whose window opens around `last`, the score of
// the iteration before, from depth 4 on, and in full where that is no score (-VALUE_INFINITE) or a known win. The main
// thread and every helper run it, so a helper's hash entries are the ones the main thread probes for.
static RootIteration root_iteration(Position& pos, ScoredMove* moves, ScoredMove* end, int depth, Value last,
                                    bool may_skip = false) {
    RootIteration r;
    Value alpha = -VALUE_INFINITE, beta = VALUE_INFINITE;
    int delta = SPSAParams::get().aspiration_delta + SPSAParams::get().asp_follow * std::max(0, worker->score_step) / 100;
    if (depth >= 4 && std::abs(last) < VALUE_KNOWN_WIN) {
        alpha = last - delta;
        beta = last + delta;
    }
    int fail_high_streak = 0;
    iter_depth = depth;
    decided_game = depth >= 8 && last != -VALUE_INFINITE && std::abs(last) >= DECIDED_GAME;
    sel_depth = 0;
    while (true) {
        r.aspiration_attempts++;
        r.best_value = -VALUE_INFINITE;
        r.best_move = MOVE_NONE;
        // Repeated fail-highs re-search one ply shallower per streak, up to three:
        // the position is clearly winning, only the exact height of the
        // bound is in question, and proving it at full depth is waste.
        // Never below depth 1 (the depth-1 iteration itself searches the root's children at depth 0)
        // repeat_high takes so many plies more off each of them, the first one too
        const int full_depth = std::max(depth - 1 - std::clamp(fail_high_streak - 1, 0, SPSAParams::get().root_streak)
                                            - (fail_high_streak > 0 ? SPSAParams::get().repeat_high : 0), std::min(depth - 1, 1));

        // The nodes at ply 0 read the cutoffs of ply 1, which every other node clears two plies down
        worker->stack[2].cutoff_count = 0;
        worker->stack[0].entered = full_depth + 1;   // the way to a node begins here (trunk_less)

        // Each move's gap is measured from the best of these moves by their last searches
        const auto last_value = [](Move m) -> int16_t& { return worker->root_value[int(m.from())][int(m.to())]; };
        const auto led_at = [](Move m) -> int16_t& { return worker->root_led[int(m.from())][int(m.to())]; };
        int last_best = -VALUE_INFINITE;
        for (const ScoredMove* it = moves; it != end; ++it) last_best = std::max(last_best, int(last_value(it->move)));

        int moves_searched = 0;
        Value best_alpha = alpha;   // the PVS window's, raised by the moves, where alpha stays the aspiration window's
        for (ScoredMove* it = moves; it != end; ++it) {
            if (check_time()) break;

            // The root's stack entry holds the move it searches, as every
            // node's entry holds its move, for the replies' histories
            note_move(worker, &worker->stack[0], pos.is_check(), it->move, pos.piece_on(it->move.from()));
            worker->stack[0].move_count = moves_searched + 1;
            if (!pos.do_move(it->move)) continue;
            const uint64_t nodes_before = nodes.load(std::memory_order_relaxed);
            const auto search_child = [&](Value low, Value high, int child_depth, bool cut_node) -> Value {
                return -search_worker(pos, worker->stack + 1, -high, -low, child_depth, cut_node);
            };

            // PVS: every move but the first gets a zero-window scout first. A late one is searched shallower, by what
            // its rank takes off at any PV node (the move loop's sum), and again in full where it beats alpha.
            // Stockfish reduces at its root too. The gap is ours: a move that ended within 20 of the best one last time
            // beats it in 0.8 of 100 cases, one that ended 40 and more behind in 0.1, so it goes up to a ply shallower
            Value value = VALUE_ZERO, bar = best_alpha;
            if (moves_searched > 0) {
                const int rank = moves_searched + 1;
                const int gap = last_best - last_value(it->move);
                const SPSAParams& sp = SPSAParams::get();
                const int led = led_at(it->move);
                const bool rival = led && depth - led <= sp.rival_age;
                if (rival && best_alpha > alpha) bar = std::max(alpha, Value(best_alpha - sp.rival_margin));
                const int reduction = (log_table[std::min(depth, 255)] * log_table[std::min(rank, 255)] + RANK_OFFSET - RANK_PV_NODE
                                       + RANK_ON_PV + LMR_OFFSET - LMR_ON_PV - LMR_RANK * rank
                                       + std::clamp((gap - 30) * 10, -300, LMR_PLY) * sp.root_gap / 100) * sp.root_pct / 100
                                    - (rival ? sp.rival_less : 0);
                const int first_depth = std::min(full_depth, std::max(1, full_depth - reduction / LMR_PLY) + 1);
                worker->stack[0].reduction = full_depth - first_depth;   // the reply's hindsight rule reads it
                value = search_child(bar, bar + 1, first_depth, true);
                worker->stack[0].reduction = 0;
                if (first_depth < full_depth && value > bar) {
                    worker->stack[1].re_search = true;
                    value = search_child(bar, bar + 1, full_depth, true);
                    worker->stack[1].re_search = false;
                }
            }
            if (moves_searched == 0 || (value > bar && (value < beta || SPSAParams::get().open_root)))
                value = search_child(best_alpha, beta, full_depth, false);

            pos.undo_move(it->move);
            if (stop.load(std::memory_order_relaxed)) break;   // a stopped search's value is not used
            ++moves_searched;
            // The promotions of a pawn share an entry, which is the queen's
            if (!it->move.is_promotion() || it->move.promotion_type() == QUEEN) last_value(it->move) = int16_t(value);

            if (value > r.best_value) {
                r.best_value = value;
                r.best_move = it->move;
                r.nodes_on_best = nodes.load(std::memory_order_relaxed) - nodes_before;
            }
            best_alpha = std::max(best_alpha, value);
            if (value >= beta) break;
            // Where the first move falls out of the window, its score is found before the others are asked (root_first)
            if (SPSAParams::get().root_first && moves_searched == 1 && value <= alpha && alpha > -VALUE_INFINITE) break;
        }

        // Where the clock ran out, a move that beat this attempt's alpha in a
        // finished search is proven better than the previous best
        if (stop.load(std::memory_order_relaxed)) {
            if (r.best_value > alpha) {
                r.proven_move = r.best_move;
                r.proven_value = r.best_value;
            }
            break;
        }

        // A score equal to alpha is an upper bound (fail-hard returns land
        // exactly on the bound), so it fails low as well
        if (r.best_value <= alpha && alpha > -VALUE_INFINITE) {
            if (may_skip && SPSAParams::get().root_skip_low && std::abs(r.best_value) < VALUE_KNOWN_WIN) {
                r.best_move = moves->move;   // the move that led stays
                r.no_height = r.fell = true;
                break;
            }
            // Fail low: widen downward and pull beta halfway down, but not below
            // the old alpha, since the fail-low refuted nothing above it
            fail_high_streak = 0;
            const Value old_alpha = alpha;
            alpha = std::max(-VALUE_INFINITE, r.best_value - delta);
            if (SPSAParams::get().root_first != 2) beta = std::max((alpha + beta) / 2, old_alpha);
        } else if (r.best_value >= beta) {
            // Fail high: raise beta only, and the move that failed high leads the re-search
            fail_high_streak++;
            led_at(r.best_move) = int16_t(depth);
            r.proven_move = r.best_move;
            r.proven_value = r.best_value;
            ScoredMove* const best = std::find_if(moves, end, [&](const ScoredMove& sm) { return sm.move == r.best_move; });
            std::rotate(moves, best, best + 1);
            if (may_skip && SPSAParams::get().root_skip && std::abs(r.best_value) < VALUE_KNOWN_WIN) {
                r.no_height = true;
                break;
            }
            beta = std::min(VALUE_INFINITE, r.best_value + delta);
        } else {
            if (r.best_move) led_at(r.best_move) = int16_t(depth);
            break;   // the score stands inside the window
        }
        delta += std::max(1, delta / 2);
        if (r.aspiration_attempts == SPSAParams::get().asp_open) {
            alpha = -VALUE_INFINITE;
            beta = VALUE_INFINITE;
        }
    }
    if (!stop.load(std::memory_order_relaxed) && std::abs(last) < VALUE_KNOWN_WIN) {
        const int step = std::min(200, std::abs(int(r.best_value) - int(last)));
        worker->score_step = worker->score_step < 0 ? step : (2 * worker->score_step + step) / 3;
    }
    return r;
}

// The moves of the game that led to the root, the newest at the end, each with what the entry of the node that makes a move
// keeps of it (Stack). Written before the helper threads start
struct PlayedMove {
    Move move;
    Piece piece;
    bool in_check;   // whether it answered a check
    Value static_eval;
};
static std::vector<PlayedMove> played;

// Plays the request's last moves from pos to the root
static void play_to_root(Position& pos) {
    played.clear();
    for (const Move m : budget.last_moves) {
        const Value eval = entry_eval(pos, played.size() < 2 ? nullptr : &played[played.size() - 2].static_eval);
        played.push_back({m, pos.piece_on(m.from()), pos.is_check(), eval});
        pos.do_move(m);
    }
}

// Takes a part of what the searches before have taught a worker's tables (hist_keep, odds_keep, corr_keep)
static void fade_memory(SearchWorker* w) {
    const SPSAParams& sp = SPSAParams::get();
    const auto fade = [](int16_t* entries, size_t count, int percent) {
        for (size_t i = 0; i < count; ++i) entries[i] = int16_t(entries[i] * percent / 100);
    };
    const auto fade_odds = [](int16_t* entries, size_t count, int percent) {   // the low four bits count an entry's lessons
        for (size_t i = 0; i < count; ++i) entries[i] = int16_t((entries[i] >> 4) * percent / 100 * 16 + (entries[i] & 15));
    };
    constexpr size_t REPLIES = 2 * 6 * 64;   // the entries of a row's two histories, and of its two tables of log odds
    if (sp.hist_keep != 100) {
        fade(&w->history[0][0][0], sizeof(w->history) / 2, sp.hist_keep);
        fade(&w->capture_history[0][0][0], sizeof(w->capture_history) / 2, sp.hist_keep);
        for (size_t i = 0; i < w->replies.size(); ++i) fade(&w->replies[i].one_ply[0][0], REPLIES, sp.hist_keep);
    }
    if (sp.odds_keep != 100) {
        fade_odds(&w->move_odds[0][0][0], sizeof(w->move_odds) / 2, sp.odds_keep);
        for (size_t i = 0; i < w->replies.size(); ++i) fade_odds(&w->replies[i].one_ply_odds[0][0], REPLIES, sp.odds_keep);
        for (auto* table : {&w->pawn_odds, &w->own_odds})
            for (size_t i = 0; i < table->size(); ++i) fade_odds(&(*table)[i][0][0], 12 * 64, sp.odds_keep);
    }
    if (sp.corr_keep != 100)
        for (CorrectionTable& table : w->corrections)
            for (auto& side : table.data)
                for (uint32_t& entry : side)
                    entry = uint32_t((int32_t(entry) >> 16) * sp.corr_keep / 100) << 16 | (entry & 0xFFFF);
}

// Readies this thread to search pos with a worker, which persists across searches: its tables keep all they know but
// what they learned near the last root
static void begin_worker_search(SearchWorker* w, const Position& pos) {
    worker = w;
    local_nodes = last_reported_nodes = 0;
    std::memset(w->low_ply_odds, 0, sizeof(w->low_ply_odds));
    std::memset(w->root_value, 0x80, sizeof(w->root_value));   // below any value
    std::memset(w->root_led, 0, sizeof(w->root_led));
    w->score_step = -1;
    w->stack[0].on_pv = w->stack[0].follows = true;
    std::fill(std::begin(followed_line), std::end(followed_line), MOVE_NONE);
    for (int i = 0; i < int(std::size(w->stack_room)); ++i) {
        Stack& entry = w->stack_room[i];
        entry.ply = i - SearchWorker::BEFORE_ROOT - 1;
        entry.current_move = MOVE_NONE;
        entry.moved_piece = NO_PIECE;
        entry.replies = &no_replies;
        entry.forced_ply_count = 0;
    }
    // The game's last moves stand before the root as the moves of any line do before a node, so the nodes near the root
    // know what led to them and whether they improve
    Stack* ss = w->stack - played.size();
    for (const PlayedMove& m : played) {
        ss->static_eval = m.static_eval;
        ss->forced_ply_count = m.in_check ? (ss - 2)->forced_ply_count + 1 : 0;
        note_move(w, ss++, m.in_check, m.move, m.piece);
    }
    ss->static_eval = entry_eval(pos, played.size() < 2 ? nullptr : &(ss - 2)->static_eval);
    ss->forced_ply_count = pos.is_check() ? (ss - 2)->forced_ply_count + 1 : 0;
    // Where none was played the other side is taken to have thought of its position as we do of this one
    if (played.empty()) (ss - 1)->static_eval = -ss->static_eval;
    for (int back = 0; back <= int(played.size()) + 1; ++back) (ss - back)->told_eval = (ss - back)->static_eval;
}

// The last iteration the search may start: "go depth", else MAX_PLY. "go mate
// N" sets no depth: a selective search's nominal depth does not bound the
// mates it can prove, so it searches until an iteration proves a mate in N
// or the GUI stops it.
static int depth_limit() { return budget.max_depth ? budget.max_depth : MAX_PLY; }

// Lazy SMP helper: the main thread's iterative deepening without its clock
// decisions or output. A helper never starts an iteration below the main
// thread's depth (that tree is in the hash table already). Odd-numbered helpers
// run one ply ahead of it, even ones at its depth.
static void helper_thread_func(Position& pos_copy, int thread_id) {
    // Seed this thread's NNUE accumulator (each thread has its own, which holds its last search's positions).
    if (nnue::loaded()) nnue::refresh(pos_copy);
    begin_worker_search(helper_workers[thread_id], pos_copy);

    // The root's own hash entry is stored by the main thread alone, whose move is played (search)
    RootIteration last;
    for (int d = 1; d <= depth_limit() && !stop.load(std::memory_order_relaxed);
         d = std::max(d + 1, main_depth.load(std::memory_order_relaxed) + (thread_id & 1))) {
        ScoredMove moves[MAX_MOVES];
        ScoredMove* const end = ordered_root_moves(pos_copy, moves, last.best_move, d);
        last = root_iteration(pos_copy, moves, end, d, last.best_value);
    }
    report_nodes();
}

// Root search with iterative deepening
Move search(Position& pos, const SearchBudget& request) {
    budget = request;
    // The stop flags are the caller's to clear (handle_go, bench) before the
    // search starts: clearing them here would lose a "stop" sent right after "go".
    depth1_done.store(false, std::memory_order_relaxed);
    nodes = 0;
    tb_hits = 0;

    // Track search start time for time management. While pondering the own
    // clock has not started, and take_ponderhit() starts it.
    search_start = std::chrono::steady_clock::now();
    clock_start = search_start;
    hit_taken = false;
    last_line = {};

    if (!main_search_worker) main_search_worker = new_worker();
    worker = main_search_worker;   // the evals of the last moves come from its tables
    play_to_root(pos);
    pos.mark_root();
    root_side.store(int(pos.side_to_move()), std::memory_order_relaxed);

    ScoredMove initial_moves[MAX_MOVES];
    ScoredMove* initial_end = generate<MOVES_LEGAL>(pos, initial_moves);
    if (initial_moves == initial_end) {
        const bool mated = pos.is_check();
        const char* const wdl = !params.show_wdl ? "" : mated ? " wdl 0 0 1000" : " wdl 0 1000 0";
        safe_output(std::format("info depth 1 score {} 0{} nodes 0 nps 0\n", mated ? "mate" : "cp", wdl));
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
        const Value size = std::abs(best_rank) >= TB_SURE ? VALUE_TB - 1 : PAWN_VALUE / 2;
        tb_root_value = best_rank > 0 ? size : best_rank < 0 ? -size : VALUE_DRAW;
    }
    // A forced reply gains nothing from thought
    const bool single_reply = (tb_root_count >= 0 ? tb_root_count : int(initial_end - initial_moves)) == 1;
    past_soft_limit = false;

    // Age TT authority: each new "go" discounts entries from earlier searches
    SPSAParams::get().set_groups();
    TT.ensure_allocated();
    TT.begin_search();
    TT.age_step = SPSAParams::get().age_step;

    fade_memory(main_search_worker);
    begin_worker_search(main_search_worker, pos);

    // Time management comes before the helpers are spawned: check_time() polls
    // max_time on every node, so every worker must start with this search's
    // budget, not the previous one's.
    note_clock(pos, budget);
    if (budget.on_clock()) set_time_budget(pos);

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
        const auto copy = std::make_shared<Position>();
        copy->set_from(pos);
        thread->run([copy, i] { helper_thread_func(*copy, i); });
    }

    Move best_move = MOVE_NONE;
    // What the stop rule knows of the last finished iteration: its result, its nodes, its time and for how many iterations
    // its best move has held
    RootIteration last;
    uint64_t last_nodes = 0;
    int last_ms = 0, stability = 0;
    // Its score as it is printed, held to 3.00 either way: more time gains nothing beyond it, and a mate or a table win must
    // not seem to lose its worth with every man that is taken
    const auto printed = [full_point = win_model(pos).a](Value v) {
        if (tb_root_shown && std::abs(v) < VALUE_MATE_IN_MAX_PLY) v = tb_root_value;
        return std::clamp(v / full_point, -3.0, 3.0);
    };
    // And the one that the own last move's search ended with, where there was one on this game's clock
    const std::optional<double> score_before =
        prev_clock.timed && prev_clock.ply + 2 == pos.game_ply() ? prev_clock.score : std::nullopt;

    for (int depth = 1; depth <= depth_limit(); ++depth) {
        // The stop rule, before a new iteration. While pondering its limit is
        // computed (a ponderhit applies it, check_time()) but nothing stops the
        // search. The limit is on thinking time, pondering included, and the
        // hard limit on the own clock, from the ponderhit.
        const bool pondering = ponder_mode.load(std::memory_order_relaxed);
        if (budget.on_clock() && depth > 1) {
            const auto now = std::chrono::steady_clock::now();
            // A forced reply moves at once, and an iteration that would end past
            // the hard limit even if it took no longer than the last one is not
            // started (it would be cut off there and its result thrown away)
            if (!pondering && (single_reply || int64_t(ms_between(clock_start, now)) + last_ms > max_time)) break;
            // The soft limit follows the square root of what doubling the time
            // gains as the best move holds (moves scored by Stockfish 19).
            // Beyond 400 cp it gains nothing. In 64 bits, as the budget is: the
            // factors take a clock near the int range past it.
            static constexpr int STABILITY_PCT[] = {240, 170, 140, 105, 90, 90, 50};
            int64_t soft_limit = int64_t(ideal_time) * STABILITY_PCT[std::min(stability, 6)] / 100;
            if (std::abs(last.best_value) > 4 * PAWN_VALUE) soft_limit /= 2;
            // Less where the best move took more than 80% of the nodes (an easy
            // position, first asked in Koivisto), more where the score has fallen
            // since the own last move, and more where the window was widened again
            // and again (the top moves are close)
            if (last_nodes > 0 && last.nodes_on_best * 100 / last_nodes > 80) soft_limit = soft_limit * 3 / 4;
            if (score_before) soft_limit = soft_limit * time_after_fall(*score_before - printed(last.best_value)) / 100;
            if (last.aspiration_attempts >= 4) soft_limit = soft_limit * 3 / 2;
            soft_limit = std::min<int64_t>(soft_limit, max_time);   // so that pondering never makes it more than a move is worth
            past_soft_limit = single_reply || ms_between(search_start, now) > soft_limit;
            if (!pondering && past_soft_limit) break;
        }
        // Movetime: no iteration starts past 70% of the budget, but only once
        // depth 1 has finished, or a tiny budget would play an unsearched move.
        if (budget.move_time_ms && depth > 1 && !pondering && ms_since(clock_start) >= int64_t(budget.move_time_ms) * 7 / 10)
            break;
        if (check_time()) break;

        const int began_ms = ms_since(search_start);
        const uint64_t nodes_before = nodes.load(std::memory_order_relaxed);
        main_depth.store(depth, std::memory_order_relaxed);   // the helpers keep up with it (helper_thread_func)
        ScoredMove moves[MAX_MOVES];
        ScoredMove* const end = ordered_root_moves(pos, moves, best_move, depth);
        const RootIteration iter = root_iteration(pos, moves, end, depth, last.best_value,
                                                  !last.no_height && depth >= SPSAParams::get().root_skip_from && params.multi_pv == 1);
        if (stop.load(std::memory_order_relaxed)) {
            // Unfinished, but a move that it has proven better is played all the
            // same. The last line printed is the previous iteration's, so one
            // that starts with this move follows it, its score a lower bound.
            if (iter.proven_move && iter.proven_move != best_move) {
                best_move = iter.proven_move;
                last.best_value = iter.proven_value;   // what the own next move compares its score with
                report_nodes();
                uci_info(pos, depth, iter.proven_value, best_move, 1, true);
            }
            break;
        }
        if (!iter.best_move) break;   // the state stack is full and no move can be made
        check_time();   // the iteration has finished, so its result stands even if the time is over

        stability = iter.best_move == best_move ? stability + 1 : 0;
        last_nodes = nodes.load(std::memory_order_relaxed) - nodes_before;
        last = iter;
        best_move = iter.best_move;
        depth1_done.store(true, std::memory_order_relaxed);
        // An entry speaks for all moves of the position, so none is stored where "go searchmoves" left some out. The root's
        // moves are searched at ply 0, so the root itself stands at ply -1, and its mate is stored by the distance from there
        if (!stop.load(std::memory_order_relaxed) && budget.search_moves.empty())
            TT.save(pos.key(), value_to_tt(iter.best_value, -1), true, iter.fell ? BOUND_UPPER : iter.no_height ? BOUND_LOWER : BOUND_EXACT,
                    depth, best_move, VALUE_INFINITE);

        // The lines found lead the list, each with its score. With MultiPV,
        // lines 2..N are the same root search over the moves no
        // earlier line took, each with a full window, so each is the best of
        // the rest. The stop rule reads the first line alone, as with one line.
        // A stop inside these lines keeps the lines already found.
        int lines = 0;
        const auto add_line = [&](const RootIteration& line) {
            std::swap(moves[lines], *std::find_if(moves + lines, end, [&](const ScoredMove& sm) { return sm.move == line.best_move; }));
            moves[lines++].value = line.best_value;
        };
        add_line(iter);
        while (lines < std::min(params.multi_pv, int(end - moves)) && !stop.load(std::memory_order_relaxed)) {
            const RootIteration line = root_iteration(pos, moves + lines, end, depth, -VALUE_INFINITE);
            if (stop.load(std::memory_order_relaxed)) break;
            add_line(line);
        }
        report_nodes();
        last_ms = ms_since(search_start) - began_ms;
        for (int i = 0; i < lines; ++i) uci_info(pos, depth, moves[i].value, moves[i].move, i + 1);

        // "go mate N": a finished iteration proved a mate in N moves or fewer
        if (budget.mate && iter.best_value >= VALUE_MATE_IN_MAX_PLY && (VALUE_MATE - iter.best_value + 2) / 2 <= budget.mate) break;
    }

    // Stopped before the first iteration ended
    if (!best_move) best_move = tb_root_count > 0 ? tb_root_moves[0] : initial_moves[0].move;

    // The score for the next own move. A forced reply is played after a glance, so the score before it stays
    pending_clock.score = last.best_move && !single_reply ? std::optional(printed(last.best_value)) : score_before;

    stop.store(true, std::memory_order_relaxed);   // for the helpers
    for (const auto& thread : helper_threads) thread->wait();
    return best_move;
}

void clear_learned() {
    TT.clear();
    // Every worker persists across searches, the main one and the helpers'
    std::vector<SearchWorker*> workers = helper_workers;
    workers.push_back(main_search_worker);
    for (SearchWorker* w : workers) {
        if (!w) continue;
        std::memset(w->history, 0, sizeof(w->history));
        std::memset(w->capture_history, 0, sizeof(w->capture_history));
        std::memset(w->replies.data(), 0, w->replies.size() * sizeof(ReplyRows));
        std::memset(w->pawn_odds.data(), 0, w->pawn_odds.size() * sizeof(PieceToHistory));
        std::memset(w->own_odds.data(), 0, w->own_odds.size() * sizeof(PieceToHistory));
        std::memset(w->move_odds, 0, sizeof(w->move_odds));
        w->node_odds = NodeOdds();
        std::memset(w->corrections, 0, sizeof(w->corrections));
        std::memset(w->pair_corrections.data(), 0, w->pair_corrections.size() * sizeof(PairTable));
        std::memset(w->yardstick.data(), 0, w->yardstick.size() * sizeof(int16_t));
        std::fill_n(w->line_bounds.data(), LINE_BOUNDS, LineBound{});
        std::memset(w->eval_cache, 0, sizeof(w->eval_cache));   // its evals may be another network's
    }
}

void clear_clock_lag() {
    prev_clock = {};
    pending_clock = {};
    lag_ms = 0;
}

} // namespace luminex
