#pragma once

#include "movegen.h"
#include "tt.h"

// =====================================================================================================================
// Search
// =====================================================================================================================

#include <atomic>
#include <cstdint>
#include <vector>

namespace luminex {

// How quiet moves did after one earlier move, by the type of the piece that moves and its destination. Each table is of
// one side's moves, so it needs no colour
struct ReplyRows {
    // In points, for the reduction
    int16_t one_ply[6][64];       // the other side's answers to it
    int16_t two_ply[6][64];       // its own side's moves two, four and six plies after it
    // In log odds, for the order and for pruning
    int16_t one_ply_odds[6][64];  // the other side's moves one and three plies after it
    int16_t two_ply_odds[6][64];  // its own side's moves two, four and six plies after it
};

// What speaks for a quiet move: its entry in each of the tables that hold log odds. Where the line has no such move it is
// an entry that always holds 0 (no_replies), so that a sum has nothing to ask
struct Voices {
    // Main, the replies one, two, three, four and six plies back, pawns, low-ply, our own pieces. Behind them those of
    // ideas-own that are on, both kings' and the material's
    static constexpr int COUNT = 11, ALWAYS = 9;
    int16_t* entry[COUNT] = {};
    int count = ALWAYS;
    bool speaks = false;   // whether they are current_move's and the next node's static eval may teach them
    bool apart = false;    // whether no two of them can be the same entry (rows_apart)

    int sum() const {
        int s = 0;
        for (int i = 0; i < ALWAYS; ++i) s += *entry[i];
        for (int i = ALWAYS; i < count; ++i) s += *entry[i];
        return s;
    }
};

// Search stack
class Stack {
public:
    int ply = 0;
    Move current_move = MOVE_NONE;
    Move excluded_move = MOVE_NONE;
    Piece moved_piece = NO_PIECE;
    ReplyRows* replies = nullptr;  // what is known of the moves after current_move, zeros after a pass and after none
    Value static_eval = VALUE_ZERO;
    int move_count = 0;  // the place of current_move among the moves searched here
    int reduction = 0;  // the plies LMR took off current_move, below 0 where it added some (for hindsight adjustment)
    int cutoff_count = 0;  // cutoffs at this ply since the node two plies up was entered, which clears the count
    int null_cuts = 0;  // null moves that cut at this ply since the node one ply up was entered, which clears the count
    // For the switches of ideas-own (params.h). Counted and cleared as null_cuts: the null moves that did not cut, and the
    // nodes that reverse futility ended
    int null_fails = 0, rfp_cuts = 0;
    // The squares that the opponent attacks here (ThreatMain), what is known of the moves after current_move by its squares
    // (ReplySquares), and the rows that the node finds by both kings (KingZones), by the material (MaterialOdds) and by where
    // our king and pieces stand, of captures (TakeOwn) and of quiet moves (OwnHistory). None where the switch is off
    Bitboard attacked = 0;
    int16_t* squares_row = nullptr;
    int16_t* zone_row = nullptr;
    int16_t* material_row = nullptr;
    int16_t* take_row = nullptr;
    int16_t* own_history_row = nullptr;
    static constexpr int NO_GAIN = -1000000;
    int best_gain = NO_GAIN;  // the most that a reduced move of this node has changed the static eval in our favour
    int forced_ply_count = 0;  // Consecutive plies in forcing sequence (checks/low mobility)
    bool improving = false;
    // Set by the parent only around the zero-window re-search after a reduced fail-high, which takes no internal
    // iterative reduction
    bool re_search = false;
    // Set by the node only around the searches it runs at this same entry, the null move's verification and internal
    // iterative deepening, which must not teach the opponent's move its eval change again
    bool revisit = false;
    // ParentScore of ideas-engines, B: what the histories say of current_move, in the units of the reductions, 0 where the
    // switch is off and after a pass. FirstRefuted: whether it is a quiet move that the node tried first, or right after its
    // hash move
    int record = 0;
    bool first_guess = false;
    bool by_probcut = false;   // KeepProb: set by the parent around the search below ProbCut's capture
    bool near_only = false;    // FarDeep: the replies three, four and six plies back stay silent at this node (own_row_of)
    Bitboard guarded = 0;   // TakeDefended: the squares that the other side attacks at this node, none where the switch is off
    Voices voices;   // of the quiet move that the node looks at
};

// What one "go" asks of the search. The clock is the side to move's own (the
// UCI reader takes wtime/winc or btime/binc for it, and the search never needs the
// opponent's). Every limit that is set can end the search, the first reached
// winning. With none, the time manager spends the clock.
struct SearchBudget {
    int clock_ms = 0;        // our remaining time ("wtime" or "btime")
    int increment_ms = 0;    // our increment ("winc" or "binc")
    int moves_to_go = 0;     // moves to the next time control, 0 = none
    int move_time_ms = 0;    // "movetime": think this long
    int max_depth = 0;       // "depth": stop after this iteration
    uint64_t max_nodes = 0;  // "nodes": stop after this many nodes
    bool infinite = false;   // "infinite": only "stop" ends the search
    bool ponder = false;     // "ponder": on the opponent's time until ponderhit
    // "mate": stop once a finished iteration proves a mate in this many moves
    // or fewer for the side to move. It sets no clock and no depth of its
    // own, so without another limit only "stop" ends a search with no mate.
    int mate = 0;
    // "searchmoves": the only root moves searched; empty: every legal move
    std::vector<Move> search_moves;

    // No fixed limit: the time manager decides when to stop. A "mate" search
    // keeps the clock when the side to move has one, and without one it runs
    // to the mate or "stop".
    bool on_clock() const {
        return !move_time_ms && !max_depth && !max_nodes && !infinite && (!mate || clock_ms > 0);
    }
};

struct SearchParams {
    int contempt = 0;
    int multi_pv = 1;
    bool show_wdl = false;      // UCI "UCI_ShowWDL": append wdl W D L to info
    int move_overhead_ms = 30;  // UCI "Move Overhead": latency safety margin (ms)
    // UCI "TimeSchedule", sudden death with an increment: 0 = a reserve that
    // scales with the increment and the clock above it spread over 30 moves.
    // 1 and 2 = schedules solved by dynamic programming over SPRT game lengths
    // (1: every move worth the same, and 2, the default: early moves worth more).
    // 1 and 2 also move at once with a single legal reply and never start an
    // iteration that cannot finish before the hard limit.
    int time_schedule = 2;
    // UCI "TimeStability": 0 = fixed soft-limit factors for best-move
    // stability, and 1, the default = factors measured on recorded searches (more
    // time right after the best move changes, much less once it has held or
    // the game is decided)
    int time_stability = 1;
    // UCI "TimeZeroInc", sudden death without an increment: 0 = the reserve
    // formula of TimeSchedule 0, and 1, the default = the clock above a reserve
    // (1 s, or 30 move overheads) spread over the value-weighted horizon
    // (value_horizon() in search.cpp)
    int time_zero_inc = 1;
    // UCI "TimeMovesToGo", controls with moves to go: 0 = time_left /
    // movestogo, and 1, the default = the clock above a small reserve spread over
    // the value-weighted horizon to the last move before the next control
    int time_moves_to_go = 1;
    // UCI "TimeLag", sudden death without an increment: 1 = the schedule also
    // pays for what the clock loses on each move beyond the engine's own
    // thinking (the connection's lag, measured from the clock: lag_estimate()
    // in search.cpp), the default, and 0 = it does not. Without measurable lag the
    // two give the same budgets.
    int time_lag = 1;
    // UCI "SyzygyProbeDepth": the endgame tables are probed at this depth and
    // above when a node has as many men as the largest table, and with fewer men,
    // at every depth. UCI "SyzygyProbeLimit": nodes with more men are never
    // probed.
    int tb_probe_depth = 1;
    int tb_probe_limit = 7;
};

// A count of the search's statistics. Counting writes memory at about 120 places, most of them on every node, so only a
// build with -DLUMINEX_STATS_BUILD counts (LUMINEX_SEARCH_STATS=1 then prints the counts after each search). In any
// other build a count is nothing and reads 0.
#ifdef LUMINEX_STATS_BUILD
using StatCount = int64_t;
#else
struct StatCount {
    constexpr StatCount(int64_t = 0) {}
    constexpr void operator++(int) {}
    constexpr void operator+=(int64_t) {}
    constexpr operator int64_t() const { return 0; }
};
#endif

// Search statistics for debugging
struct SearchStats {
    // Node counts
    StatCount main_nodes = 0;
    StatCount qs_nodes = 0;

    // TT stats
    StatCount tt_probes = 0;
    StatCount tt_hits = 0;
    StatCount tt_cutoffs = 0;
    StatCount tt_hit_but_shallow = 0;  // TT hit but depth < current, no cutoff

    // Eval cache stats
    StatCount eval_cache_hits_main = 0;
    StatCount eval_cache_misses_main = 0;
    StatCount eval_cache_hits_qs = 0;
    StatCount eval_cache_misses_qs = 0;

    // Qsearch depth stats
    StatCount qs_stand_pat_cutoffs = 0;   // eval >= beta, no captures searched
    StatCount qs_delta_prunes = 0;        // delta pruning cutoffs
    StatCount qs_cap_searched = 0;        // nodes where at least 1 capture was searched
    StatCount qs_cap_cutoffs = 0;         // nodes where a capture caused cutoff
    StatCount qs_no_moves = 0;            // nodes with no legal captures (all pruned or none)

    // Pruning stats
    StatCount null_move_prunes = 0;
    StatCount futility_prunes = 0;
    StatCount rev_futility_prunes = 0;
    StatCount razoring_prunes = 0;
    StatCount probcut_prunes = 0;
    StatCount delta_prunes_qs = 0;
    StatCount lmp_prunes = 0;
    StatCount history_prunes = 0;

    // LMR stats
    StatCount lmr_total = 0;
    StatCount lmr_researches = 0;

    // Extension stats
    StatCount singular_extensions = 0;
    StatCount check_extensions = 0;
    StatCount recapture_extensions = 0;

    // Move ordering stats
    StatCount captures_generated = 0;
    StatCount captures_searched = 0;
    StatCount quiets_generated = 0;
    StatCount quiets_searched = 0;
    StatCount first_move_cutoffs = 0;    // Cutoff on first non-TT move searched
    StatCount iir_reductions = 0;

    // PMG phase statistics
    StatCount pmg_tt_cutoffs = 0;      // TT move caused cutoff
    StatCount pmg_capture_cutoffs = 0; // Capture caused cutoff (quiets never generated)
    StatCount pmg_quiet_generated = 0; // Had to generate quiet moves
    StatCount pmg_quiet_cutoffs = 0;   // Quiet move caused cutoff
};

extern thread_local SearchStats g_stats;

class Position;
class TranspositionTable;

// Root search
Move search(Position& pos, const SearchBudget& request);

// Correction history: clear on new game
void clear_correction_history();

// Search history: clear on new game
void clear_search_history();

// The clock's lag measurement: clear on new game
void clear_clock_lag();

// Endgame tables: our reader of the Syzygy format (search.cpp)
namespace tb {
// Opens the tables in paths: directories separated by `;` on Windows and `:` elsewhere, while "" or "<empty>"
// closes them all. Returns the files found. Never during a search.
int init(const std::string& paths);
// The most men of any table found (0: no tables)
int max_men();
// The value of pos for the side to move under the 50-move rule, its 50-move counter taken as zero: 2 a win,
// 1 a win the rule draws, 0 a draw, -1 a loss the rule saves, -2 a loss. ok: false when a table it needs is
// missing. pos has no castling rights and at most max_men() men. It is changed and restored.
int probe_wdl(Position& pos, bool& ok);
// The plies to the next capture or pawn move on the line that keeps pos's value, signed as its WDL: 1 to 100 a
// win, more than 100 a win the 50-move rule draws, and 0 a draw (python-chess's DTZ50'', one ply of rounding).
int probe_dtz(Position& pos, bool& ok);
}

// UCI info output, and lower_bound marks the score as a lower bound
void uci_info(const Position& pos, int depth, Value score, uint64_t nodes, int time,
              int multipv = 1, Move seed_move = MOVE_NONE, bool lower_bound = false);

// Search globals
extern SearchParams params;
extern std::atomic<uint64_t> nodes;
extern std::atomic<bool> stop;
extern int root_depth;
extern Value root_score;
extern int num_threads;
extern std::atomic<bool> ponder_mode;
extern std::atomic<bool> ponderhit_received;

// Called by the search thread once the reply (bestmove) is ready, in this
// order: a ponder or infinite search's reply waits for ponderhit or stop. Then
// a played move's clock is recorded for the next own move's lag sample.
void hold_reply(const SearchBudget& request);
void finish_clock(const SearchBudget& request);
// After hold_reply, for a search's reply (not a book move's): the line a
// reply after a ponderhit needs when none was printed since the hit.
void report_after_hit(const Position& root);

} // namespace luminex
