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
    int16_t two_ply_odds[6][64];  // its own side's moves two and four plies after it
};

// What speaks for a quiet move: its entry in each of the tables that hold log odds. Where the line has no such move it is
// an entry that always holds 0 (no_replies), so that a sum has nothing to ask
struct Voices {
    static constexpr int COUNT = 8;   // main, the replies one, two, three and four plies back, pawns, our pieces, low-ply
    int16_t* entry[COUNT] = {};
    bool speaks = false;   // whether they are current_move's and the next node's static eval may teach them
    bool apart = false;    // whether no two of them can be the same entry (rows_apart)

    int sum() const {
        int s = 0;
        for (const int16_t* e : entry) s += *e;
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
    Value told_eval = VALUE_ZERO;   // the same, or the hash value where its bound says more (improve_hash)
    int move_count = 0;  // the place of current_move among the moves searched here
    int reduction = 0;  // the plies LMR took off current_move, below 0 where it added some (for hindsight adjustment)
    int cutoff_count = 0;  // cutoffs at this ply since the node two plies up was entered, which clears the count
    int forced_ply_count = 0;  // Consecutive plies in forcing sequence (checks/low mobility)
    bool improving = false;
    // Set by the parent only around the zero-window re-search after a reduced fail-high, which takes no internal
    // iterative reduction
    bool re_search = false;
    // Set by the node only around the null move's verification, a search that it runs at this same entry, which must not
    // teach the opponent's move its eval change again nor end on the eval that allowed the pass
    bool revisit = false;
    bool on_pv = false;   // whether the node or an earlier visit to its position was on the PV (flag_keep)
    bool follows = false;   // whether the line so far is that of the last finished iteration (follow_pv)
    int entered = 0;   // the depth that the node was entered with
    int lost = 0;      // the plies that the way to the node has lost so far, beside the one that every move takes (trunk_less)
    // The ply of the earliest position of the line on whose repetition the node's value hangs, NO_PLY for none (path_from)
    static constexpr int NO_PLY = 1000;
    int hangs = NO_PLY;
    int carry = 0;   // what the rounding of the last reduction on the line left, in 1024ths of a ply, less half a ply (carry)
    Voices voices;   // of the quiet move that the node looks at
};

// So many of the game's last moves stand before the root in a line, since a child of the root looks at the moves up to six
// plies back, the root's among them
inline constexpr int PLAYED_MOVES = 5;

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
    // The game's last moves, PLAYED_MOVES at the most and the newest at the end. The search gets the position before them and
    // plays them to the root itself
    std::vector<Move> last_moves;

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
    // UCI "SyzygyProbeDepth": the endgame tables are probed at this depth and
    // above when a node has as many men as the largest table, and with fewer men,
    // at every depth. UCI "SyzygyProbeLimit": nodes with more men are never
    // probed.
    int tb_probe_depth = 1;
    int tb_probe_limit = 7;
};

// Root search. It leaves pos at the root, behind the request's last moves
Move search(Position& pos, const SearchBudget& request);

// Forgets what the searches so far have learned: the hash table, the histories, the corrections and the kept evals. For a
// new game, and where the evaluation changes
void clear_learned();

// The clock's lag measurement: clear on new game
void clear_clock_lag();

// Endgame tables: our reader of the Syzygy format (tbprobe.cpp)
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

// Search globals
extern SearchParams params;
extern std::atomic<uint64_t> nodes;
extern std::atomic<bool> stop;
extern int num_threads;
extern std::atomic<bool> ponder_mode;
extern std::atomic<bool> ponderhit_received;

// Called by the search thread once the reply (bestmove) is ready, in this
// order: a ponder or infinite search's reply waits for ponderhit or stop. Then
// a played move's clock is recorded for the next own move's lag sample.
void hold_reply(const SearchBudget& request);
void finish_clock(const SearchBudget& request);
// After hold_reply: a last line where the search has done more than its lines
// tell, or has printed none since a ponderhit.
void report_end();

} // namespace luminex
