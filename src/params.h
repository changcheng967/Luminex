#pragma once

#include "types.h"

#include <cstdio>
#include <string>

namespace luminex {

// =====================================================================================================================
// The move loop's constants
// =====================================================================================================================

// What the move loop and the history tables run on, one constant a line, grouped by rule. Evals and exchanges are in
// centipawns, histories in points (at most 16368 either way), the tables that order and prune the quiet moves in log
// odds, and reductions in 1024ths of a ply. A node is on the PV when it is a PV node or its hash entry came from one.
// search.cpp explains each rule where it acts.

// Reverse futility: what is taken off its margin, which stands with the options at the end of this file
inline constexpr int RFP_UNSEEN = 16;             // for each ply of depth where there is no hash entry, centipawns
inline constexpr int RFP_LAST_CUT = 24;           // at depth 1 where the node is expected to cut, centipawns
// And for the doubt of the correction, which is the usual size of its error in centipawns
inline constexpr int DOUBT_USUAL = 33;            // the doubt for which nothing is taken off, centipawns
inline constexpr int DOUBT_WEIGHT = 3;            // what each centipawn beyond it takes off, centipawns
inline constexpr int DOUBT_MIN = -20, DOUBT_MAX = 40;   // the least and the most that gives, centipawns

// The null move: what each one that cut beside the node, under the same parent, takes off its bar
inline constexpr int NULL_CUT_BAR = 39;           // centipawns

// The rank reduction: what a move's rank among the node's legal moves and the node itself ask for. Pruning judges a
// move at the depth it leaves, and the whole reduction starts from it
inline constexpr int RANK_LOG = 2244;             // factor of the logarithms of depth and rank, hundredths
inline constexpr int RANK_OFFSET = 897;           // added for every move, 1024ths of a ply
inline constexpr int RANK_NOT_IMPROVING = 193;    // part of the logarithms' product added when not improving, 512ths
inline constexpr int RANK_PV_NODE = 532;          // taken off at a PV node, 1024ths of a ply
inline constexpr int RANK_ON_PV = 958;            // added on the PV, 1024ths of a ply

// The late move count: no quiet move is searched once the node has met this many legal moves and the square of its
// depth more, or half of that when it is not improving
inline constexpr int LATE_COUNT = 4;              // moves
inline constexpr int LATE_COUNT_NEAR = 125;       // the part of that number that counts at depths 1 and 2, percent
inline constexpr int LATE_COUNT_DEEP = 75;        // and from depth 3 on, percent

// Pruning a quiet move by its log odds, by futility and by exchange
inline constexpr int QUIET_ODDS_FLOOR = 1000;     // how far below 0 they may lie at depth 0, thousandths of a unit
inline constexpr int QUIET_ODDS_FLOOR_PLY = 1000; // more of it for each ply of depth, thousandths of a unit
inline constexpr int QUIET_ODDS = 166;            // weight of them in the depth it is judged at, percent
inline constexpr int QUIET_ODDS_OFFSET = 3500;    // added to that, points of the tables
inline constexpr int QUIET_ODDS_PLY = 3399;       // the points that move that depth by a ply
inline constexpr int QUIET_ODDS_CURVE = 6;        // more of them, times the depth's distances from 8 and from 9
inline constexpr int QUIET_ODDS_DEPTH_MAX = 16;   // they grow no further from this depth on, plies
inline constexpr int QUIET_FUT_DEPTH = 12;        // futility acts below this depth, plies
inline constexpr int QUIET_FUT_BASE = 119;        // futility's margin at depth 0, centipawns
inline constexpr int QUIET_FUT_PLY = 88;          // more of it for each ply, centipawns
inline constexpr int QUIET_FUT_ABOVE = 67;        // more of it where the eval beats alpha, centipawns
inline constexpr int QUIET_FUT_SHORT = 30;        // how far below alpha the two must stay together, centipawns
inline constexpr int QUIET_EXCHANGE = 10;         // what it may lose by exchange, centipawns a squared ply

// Pruning a capture by futility, and a capture or a quiet check by exchange
inline constexpr int CAPTURE_FUT_DEPTH = 8;       // futility acts below this depth, plies
inline constexpr int CAPTURE_FUT_BASE = 183;      // futility's margin at depth 0, centipawns
inline constexpr int CAPTURE_FUT_PLY = 186;       // more of it for each ply, centipawns
inline constexpr int CAPTURE_FUT_HIST = 60;       // more of it for 1024 points of capture history, centipawns
inline constexpr int CAPTURE_FUT_VICTIM[6] = {163, 610, 645, 997, 1983, 0};   // and for the victim, centipawns of eval
inline constexpr int CAPTURE_EXCHANGE = 79;       // what it may lose by exchange, centipawns a ply of depth
inline constexpr int CAPTURE_EXCHANGE_HIST = 9;   // more of that for 1024 points of capture history, centipawns

// The whole reduction, on top of the rank reduction, in 1024ths of a ply where the line gives no unit
inline constexpr int LMR_OFFSET = 47;             // added for every move
inline constexpr int LMR_RANK = 32;               // taken off for each legal move met, the move itself included
inline constexpr int LMR_CORRECTION = 195;        // taken off for each centipawn of the eval's correction, hundredths
inline constexpr int LMR_ON_PV = 1968;            // taken off on the PV
inline constexpr int LMR_PV_NODE = 0;             // taken off there too at a PV node itself
inline constexpr int LMR_HASH_ABOVE = 889;        // taken off there too where the hash value beats alpha
inline constexpr int LMR_HASH_DEEP = 834;         // taken off there too where the entry is as deep as the node
inline constexpr int LMR_HASH_DEEP_CUT = 1077;    // and more of that at a cut node
inline constexpr int LMR_CUT = 2712;              // added at a cut node
inline constexpr int LMR_CUT_NO_HASH = 877;       // added at a cut node without a hash move
inline constexpr int LMR_HASH_CAPTURE = 1057;     // added when the hash move is a capture
inline constexpr int LMR_CUTOFFS_2 = 257;         // added once two nodes at the child's ply have cut
inline constexpr int LMR_CUTOFFS_3 = 408;         // added there too once three have
inline constexpr int LMR_CUTOFFS_ALL = 368;       // added there too at an all node
inline constexpr int LMR_HASH_MOVE = 1909;        // taken off for the hash move where fewer have
inline constexpr int LMR_MAIN = 103;              // taken off for 1024 points of a quiet move's main history
inline constexpr int LMR_ONE_PLY = 223;           // and of its one-ply reply history
inline constexpr int LMR_TWO_PLY = 208;           // and of its two-ply reply history
inline constexpr int LMR_CAPTURE_HIST = 68;       // taken off for 1024 points of a capture's history
inline constexpr int LMR_HISTORY = 100;           // weight of those four, percent
inline constexpr int LMR_VICTIM[6] = {166, 622, 657, 1016, 2021, 0};   // taken off for the piece a capture takes
inline constexpr int LMR_VICTIM_WEIGHT = 100;     // weight of that, percent
inline constexpr int LMR_ALPHA_GAP = 984;         // added for each centipawn the eval lies below alpha, hundredths
inline constexpr int LMR_GAP_MIN = -50, LMR_GAP_MAX = 75;   // that gap counts between these, centipawns
inline constexpr int LMR_UNREST = 4;              // taken off for each centipawn from the move's last value to its eval
inline constexpr int LMR_UNREST_USUAL = 80;       // beyond so many
inline constexpr int LMR_UNREST_MIN = -256, LMR_UNREST_MAX = 768;   // the least and the most that gives
inline constexpr int LMR_ALL_NODE = 268;          // an all node adds the sum times this over the divisor that follows
inline constexpr int LMR_ALL_PLY = 256;           // that divisor for each ply of depth
inline constexpr int LMR_ALL_OFFSET = 286;        // and what is added to it
inline constexpr int LMR_DEEPER = 2;              // the most a move is searched deeper, plies
inline constexpr int LMR_FIRST = 5114;            // the sum above which a non-PV node's first move loses a ply
inline constexpr int LMR_FIRST_SECOND = 195;      // how much further up it loses a second one
inline constexpr int LMR_FIRST_NO_HASH = 1244;    // added to that sum without a hash move

// The search again after a reduced move beat alpha
inline constexpr int RESEARCH_DEEPER = 45;        // a ply deeper from this far above the best, centipawns
inline constexpr int RESEARCH_SHALLOWER = 7;      // a ply shallower up to this far above it, centipawns

// A PV node after a move raised alpha
inline constexpr int RAISED_PLIES = 2;            // what its other moves lose, plies
inline constexpr int RAISED_MIN_DEPTH = 4;        // from this depth on, plies
inline constexpr int RAISED_MAX_DEPTH = 12;       // and below this one, plies

// How the histories learn from a cutoff. The base of the bonus and of the penalty, before each table's own weight
inline constexpr int BONUS_PLY = 133;             // bonus for each ply of depth, points
inline constexpr int BONUS_OFFSET = 85;           // taken off it, points
inline constexpr int BONUS_MAX = 1379;            // the most the two give, points
inline constexpr int BONUS_HASH_MOVE = 378;       // added when the hash move cut, points
inline constexpr int BONUS_CLEAR = 60;            // a cutoff this far above beta counts as a ply deeper, centipawns
inline constexpr int BONUS_FAILED = 256;          // one part in this many more for each move that failed before
inline constexpr int PENALTY_PLY = 968;           // penalty for each ply of depth, points
inline constexpr int PENALTY_OFFSET = 235;        // taken off it, points
inline constexpr int PENALTY_MAX = 2244;          // the most the two give, points
// What each table takes of the two
inline constexpr int BONUS_MAIN = 201;            // main history, percent of the bonus
inline constexpr int BONUS_ONE_PLY = 29;          // one-ply reply table, percent of the bonus
inline constexpr int BONUS_ONE_PLY_OFFSET = 40;   // added there, points
inline constexpr int BONUS_TWO_PLY = 20;          // two-ply reply table, percent of the bonus
inline constexpr int BONUS_CAPTURE = 213;         // capture history, percent of the bonus
inline constexpr int PENALTY_MAIN = 277;          // main history, percent of the penalty
inline constexpr int PENALTY_FADE = 90;           // what each failed quiet move keeps of the last one's, percent
inline constexpr int PENALTY_ONE_PLY = 145;       // one-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_TWO_PLY = 98;        // two-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_CAPTURE = 206;       // capture history, percent of the penalty
inline constexpr int REPLY_STEP = 123;            // weight of every step of the two reply tables here, percent
// The replies four and six plies after a move take these parts of every step of the two-ply reply table
inline constexpr int REPLY_FOUR_PLY = 257;        // of REPLY_PARTS
inline constexpr int REPLY_SIX_PLY = 203;         // of REPLY_PARTS
inline constexpr int REPLY_PARTS = 345;           // the parts of the whole step
// From a cutoff by the hash entry
inline constexpr int HASH_CUT_BONUS = 324;        // main history, points a ply of depth
inline constexpr int HASH_CUT_REPLY = 7;          // the reply tables take one part in this many of it

// From the change of the static eval a quiet move made
inline constexpr int EVAL_CHANGE_CP = 29;         // for each centipawn of the change, points
inline constexpr int EVAL_CHANGE_OFFSET = 1367;   // added to it, points
inline constexpr int EVAL_CHANGE_WEIGHT = 512;    // weight of the two, 1024ths
inline constexpr int EVAL_CHANGE_MIN = -149, EVAL_CHANGE_MAX = 138;   // the change counts between these, centipawns

// For the opponent's move that led to a node where every move failed low. Its weight:
inline constexpr int HELD_OFFSET = -235;          // to start with
inline constexpr int HELD_PLY = 59;               // for each ply of depth
inline constexpr int HELD_PLY_MAX = 431;          // the most that gives
inline constexpr int HELD_LATE = 200;             // when it was its node's HELD_LATE_RANK-th searched move or later
inline constexpr int HELD_LATE_RANK = 9;          // moves
inline constexpr int HELD_BELOW_EVAL = 152;       // when the value lies HELD_EVAL_GAP below the node's eval
inline constexpr int HELD_EVAL_GAP = 87;          // centipawns
inline constexpr int HELD_BELOW_PARENT = 153;     // when it lies HELD_PARENT_GAP below the parent's, seen from here
inline constexpr int HELD_PARENT_GAP = 50;        // centipawns
// What the weight multiplies, and what each table takes of the product
inline constexpr int HELD_BONUS_PLY = 148;        // for each ply of depth
inline constexpr int HELD_BONUS_OFFSET = 83;      // taken off it
inline constexpr int HELD_BONUS_MAX = 1217;       // the most the two give
inline constexpr int HELD_MAIN = 147;             // main history, points for 10000 of the product
inline constexpr int HELD_ONE_PLY = 71;           // one-ply reply table, points for 10000 of it
inline constexpr int HELD_TWO_PLY = 49;           // two-ply reply table, points for 10000 of it
inline constexpr int HELD_STEP = 100;             // weight of the three, percent
inline constexpr int HELD_CAPTURE = 1300;         // capture history when that move was a capture, points

// The tables that order and prune the quiet moves: what they hold and how they learn, all by one rule (search.cpp explains
// it above teach_voices)
inline constexpr int ODDS = 7040;                 // points of an entry for one unit of the log odds
inline constexpr int ODDS_LIMIT = 4545;           // no entry goes further than this from 0, thousandths of a unit
// How far an entry of each table moves for a whole error, thousandths of a unit: main, the replies one, two, three, four
// and six plies back, pawns, low-ply, our own pieces, and for ideas-own both kings and the material
inline constexpr int LESSON_RATE[11] = {25, 110, 80, 80, 50, 40, 70, 70, 70, 60, 60};
inline constexpr int LESSON_EARLY = 350;          // the first lesson of an entry weighs up to this much more, percent
inline constexpr int LESSON_EARLY_FADE = 5;       // that part is down to a half after so many, lessons
inline constexpr int LESSON_PLY = 5;              // a lesson weighs more by this for each ply of depth, percent
inline constexpr int LESSON_PLY_MAX = 40;         // up to so many, plies
inline constexpr int LESSON_SUCCESS = 120;        // weight of a move that beat alpha, percent
inline constexpr int LESSON_LEAST = 100;          // an error below this teaches the moves' tables nothing, thousandths
inline constexpr int LESSON_NODE = 25;            // how far the node's small tables move, thousandths of a unit
inline constexpr int NODE_START = -1500;          // what the first of them starts from, thousandths of a unit
// The lesson of the static eval: by its change a move is as good as one with this chance
inline constexpr int LESSON_EVAL = 90;            // weight of the lesson, percent
inline constexpr int LESSON_EVAL_UNIT = 60;       // change of the eval for one unit of the log odds, centipawns
inline constexpr int LESSON_EVAL_OFFSET = 88;     // added to it, centipawns

// The order of the quiet moves. What it adds to their log odds for the move itself: the worth of a piece that leaves the
// attack of a lesser one, taken off for one that enters it, a fixed amount for a direct check, and the static eval
inline constexpr int ORDER_LESSER[6] = {0, 790, 830, 1290, 2560, 0};   // thousandths of a unit, pawn to king
inline constexpr int ORDER_CHECK = 1010;          // for one that loses at most ORDER_CHECK_LOSS, thousandths of a unit
inline constexpr int ORDER_CHECK_LOSS = 30;       // by exchange, centipawns
inline constexpr int ORDER_EVAL_CP = 70;          // for a centipawn that the move adds to the eval, points of an entry
// A capture that loses more than this by exchange comes after the quiet moves whose score is at least ORDER_LAST
inline constexpr int CAPTURE_LOSS[6] = {32, 121, 128, 198, 395, 0};   // by the piece it takes, centipawns
inline constexpr int CAPTURE_LOSS_HIST = 15;      // more of it for 1024 points of capture history, centipawns
inline constexpr int ORDER_LAST = -5600;          // points of an entry
// In check, where qsearch orders its evasions, the main history and beside it
inline constexpr int EVASION_ONE_PLY = 209;       // weight of the one-ply reply table, percent
inline constexpr int EVASION_TWO_PLY = 209;       // weight of the two-ply reply table, percent

// The correction history (search.cpp explains it above teach_correction)
inline constexpr int CORRECTION_TABLE_MAX = 64;   // the most one of its six tables adds to an eval, centipawns
inline constexpr int CORRECTION_LESSON_MAX = 200; // the most of a miss that a lesson takes, centipawns
inline constexpr int CORRECTION_NEW = 350;        // the variance of an entry never taught, square centipawns
inline constexpr int CORRECTION_NOISE_CUT = 600;  // the variance of what a cut says, square centipawns
inline constexpr int CORRECTION_NOISE_LOW = 850;  // of what a node that failed low says
inline constexpr int CORRECTION_NOISE_TAKE = 12000; // of what a cut by a capture says
inline constexpr int CORRECTION_DRIFT = 5;        // what a lesson adds to an entry's variance, 16ths of a square centipawn
inline constexpr int CORRECTION_LEAK = 150;       // what an entry gives back of its value beside a lesson's miss, percent

} // namespace luminex

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants. Each field is also a UCI spin option (see
// uci.cpp), so OpenBench SPSA can tune it directly. A spsa_params.txt in the
// working directory (the first 6 integers, one per line, in field order) is
// read once at startup. UCI options set afterwards take precedence.
struct SPSAParams {
    // Null-move pruning reduction base: R = nmp_base + the depth and eval terms below
    int nmp_base         = 7;
    // Razoring: prune if eval + razor_base + depth^2 * razor_coeff < alpha
    int razor_base       = 285;
    int razor_coeff      = 57;
    // Reverse futility (static null move): prune if eval - rev_fut_coeff * depth >= beta
    int rev_fut_coeff    = 69;
    // Aspiration window initial half-size
    int aspiration_delta = 49;
    // Singular extension margin: sBeta = tt_value - depth * _singular_margin / 320
    int _singular_margin = 255;

    static constexpr int COUNT = 6;  // fields read from and written to spsa_params.txt

    // Reverse futility: extra margin when neither side's eval trend helps us
    int rfp_not_improving = 26;
    // ProbCut: rbeta = beta + probcut_margin
    int probcut_margin   = 173;
    // Null-move R: the depth term is depth * 100 / nmp_depth_div, the eval
    // term min((eval - beta) / nmp_eval_div, 3)
    int nmp_depth_div    = 239;
    int nmp_eval_div     = 214;
    // Double singular extension when the verification fails by more than
    // depth * dext_margin / 16
    int dext_margin      = 16;
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0)
    int qs_see_coeff     = 30;

    // Null-move pruning at depth <= nmp_shallow_depth needs the static eval
    // at least nmp_shallow_margin above beta (deeper: at beta)
    int nmp_shallow_margin = 57;
    int nmp_shallow_depth  = 5;

    // A main-search result replaces a same-key entry when its depth plus
    // this reaches the entry's (0 keeps only results as deep or deeper, and a
    // shallower search of the same position then loses its best move)
    int tt_store_slack = 7;
    // No extension once a path is this many quarters of the iteration's
    // depth long (0 = no cap): a line of checks and singular extensions
    // could otherwise keep the depth from falling
    int ext_path_cap = 10;
    // With both queens on the board: reverse futility's margin and ProbCut's, in centipawns (negative: tighter,
    // positive: a higher bar)
    int queens_rfp = -24, queens_pc = 83;

    // -----------------------------------------------------------------------------------------------------------------
    // THE BLOCK OF ideas-own (tests only, never merged as it is)
    // -----------------------------------------------------------------------------------------------------------------
    // Each is one small idea of our own, off at 0, and with all of them at 0 the search is the one without this block. On at
    // 50 and above, and where a line says "or" the other way round at -50 and below (own_side). search.cpp explains each
    // one where it acts, by its name
    //
    // The late move count: a quarter longer at expected all nodes, or shorter. A quarter shorter at expected cut nodes, or
    // longer. A quarter shorter where the position has no hash entry, or longer. Longer the further the eval stands above
    // alpha and shorter below it, or the other way. Longer in endings and shorter with many men, or the other way. Longer
    // where the opponent's last move has not helped him and shorter where it has, or the other way
    int count_all = 0, count_cut = 0, count_unseen = 0, count_gap = 0, count_phase = 0, count_worse = 0;
    // Its places: a quiet check takes none, a capture put back for its exchange takes none, a capture that is dropped none
    int check_no_place = 0, loser_no_place = 0, drop_no_place = 0;
    // Restless moves and nodes, whose last search ended far from their static eval. A restless move that the count drops is
    // searched all the same, and one that futility drops has a wider margin. At a restless node all moves are reduced less,
    // or more. The null move's bar is higher, or lower. Reverse futility's margin is wider, or tighter. The margin of the
    // singular test is larger, or smaller. The late move count is longer, or shorter
    int unrest_keeps = 0, unrest_fut = 0, unrest_lmr = 0, unrest_null = 0, unrest_rfp = 0, unrest_sing = 0, unrest_count = 0;
    // Positions that the search knows little of, by an unsure correction of the eval (doubt) or for want of a hash entry
    // (unseen). The null move's bar is lower by each of the two, or higher. Razoring's margin smaller by both, or larger.
    // The futility margin of quiet moves smaller at a position never seen, or larger. The late move count shorter where the
    // correction is unsure, or longer. The reduction larger at a position never seen, or smaller, and the same for a move
    // to one. The margin of the singular test larger where the correction is unsure, or smaller. ProbCut's bar lower by
    // each of the two, or higher
    int doubt_null = 0, unseen_null = 0, unsure_razor = 0, unseen_fut = 0, doubt_count = 0, unseen_lmr = 0, child_unseen = 0,
        doubt_sing = 0, doubt_prob = 0, unseen_prob = 0;
    // The singular test: from depth 4 on, or from depth 6. Its hash entry may be five plies short, or three. Its margin is
    // larger at low depth, or smaller. No second and third ply below depth 7. It goes a ply deeper, or a ply less deep
    int sing_from = 0, sing_slack = 0, sing_low_wide = 0, sing_once = 0, sing_half = 0;
    // Want of a hash move: a ply less from depth 3 on, or from depth 5, and two plies less at deep cut nodes. ProbCut: none
    // with a quiet hash move, the small one from the hash entry before the null move, the search below the capture a ply
    // deeper, or a ply less deep
    int iir_from = 0, iir_two = 0, quiet_no_pc = 0, small_first = 0, prob_second = 0;
    // What the neighbours did: null moves that failed beside this node raise its bar, or lower it, and nodes that reverse
    // futility cut beside it make its margin smaller, or larger. A value drawn toward beta after a pass and by ProbCut, and
    // toward alpha where every move failed low
    int null_fails = 0, rfp_beside = 0, null_draw = 0, prob_draw = 0, low_draw = 0;
    // A move that takes back our last one comes later, or sooner, and is reduced more, or less. The same for any move of the
    // piece that we moved last
    int back_order = 0, back_lmr = 0, twice_order = 0, twice_lmr = 0;
    // Lessons for the tables that order and prune the quiet moves. A second search that takes a find back weighs almost
    // double, or teaches nothing. A find weighs more the later the move stood, or less. A lesson of an expected cut node
    // weighs more and one of an all node less, or the other way. The root's own moves teach. The best line teaches when an
    // iteration ends. A quiet check that cuts in the captures search teaches. The lesson of the static eval weighs more the
    // deeper the node, or less
    int taken_back = 0, late_find = 0, label_lesson = 0, root_teaches = 0, pv_teaches = 0, qs_check_teaches = 0,
        eval_lesson_deep = 0;
    // More places to learn in. Two more tables of the quiet moves, by the parts of the board that both kings are in and by
    // the pieces that both sides have left. The replies to the last move told apart by its two squares in place of its
    // piece. The main history of the reductions told apart by whether the opponent attacks the two squares. A second main
    // history there and a second capture history, both told apart by where our king and pieces stand. A sixth small table of
    // what the node says of a quiet move, by how restless its hash entry shows it and by the men on the board
    int king_zones = 0, material_odds = 0, reply_squares = 0, threat_main = 0, own_history = 0, take_own = 0, node_state = 0;
    // The correction history: one more table by the material, two more by the halves of the pawn board. The low-ply table
    // speaks to ply 5. The losing captures come in the order of what they lose. In the order of the quiet moves the value of
    // a child's last search counts in place of its static eval
    int corr_material = 0, corr_halves = 0, low_ply_five = 0, loser_order = 0, order_value = 0;
    // The captures search: no quiet checks far from the root, none in answer to a null move. A cutoff says the value halfway
    // to beta. Its margin smaller where the correction of the eval is unsure, or larger
    int far_no_checks = 0, pass_no_checks = 0, qs_cut_half = 0, doubt_qs = 0;
    // The late move count again: longer with a quiet hash move and shorter with one that takes something, or the other way.
    // Longer near the root and shorter far from it, or the other way. Longer on the PV, or shorter. Longer while the best
    // move so far falls short of alpha by little, or shorter
    int count_hash = 0, count_root = 0, count_pv = 0, count_near = 0;
    // Reductions: more where the correction is unsure, or less. Less where the opponent's last move has not helped him, or
    // more. More with many men on the board and less with few, or the other way. Less in check, or more. More after a hash
    // move that was to cut and did not, or less. More for a quiet move right after the opponent took something, or less. Less
    // for a piece that leaves the attack of a lesser one, or more. Less for a capture of the piece that has just moved, or
    // more. Half a ply less at the root, or more. In the rank of a quiet move the captures before it count half
    int doubt_lmr = 0, worse_lmr = 0, phase_lmr = 0, in_check_lmr = 0, hash_fell = 0, after_take = 0, escape_lmr = 0,
        answer_lmr = 0, root_lmr = 0, quiet_rank = 0;
    // Margins of the quiet moves: futility and the exchange test laxer at expected all nodes and stricter at cut nodes, or the
    // other way. The futility margin smaller where the correction is unsure, or larger, and the same for a move to a position
    // never seen
    int fut_label = 0, see_label = 0, doubt_fut = 0, child_new_fut = 0;
    // Reverse futility tighter the later the opponent's move stood among his own, or wider. Wider right after he took
    // something, or tighter. None where the hash move is quiet. The null move's bar higher where a lesser piece attacks one
    // of ours, or lower. ProbCut tries the captures by their worth, and the one that cuts earns in its history. Where the
    // rivals of the singular test come close to beta too, the node goes a ply less deep
    int rfp_late = 0, rfp_take = 0, quiet_no_rfp = 0, hang_null = 0, prob_order = 0, prob_teaches = 0, rivals_shallow = 0;
    // An entry with nothing but a static eval counts as none in reverse futility. The null move's verification with few
    // pieces is a real search. The hash table is asked for the depth with the ply that a record gain gives back. Three
    // captures at the first ply of the captures search. The second quiet move that is dropped ends the list, not the first.
    // A quiet check may lose half as much by exchange, or half as much again. A singular test and a verification do not lose
    // a ply by hindsight a second time. A cutoff teaches the correction from the value found, not from the one drawn to beta
    int bare_entry = 0, verify_real = 0, ask_gain = 0, qs_three = 0, ends_second = 0, check_see = 0, hind_once = 0,
        raw_miss = 0;
    // The rules that won in TEST 1014, a step further. What a restless move has taken off its reduction: more where its last
    // search found it better than it looks and less where worse, or the other way. Half for a capture, or half as much
    // again. Half where that search was a captures search, or half as much again. A reduced move that leaves its side far
    // worse than the best one so far loses a ply. Reverse futility tighter at cut nodes at the last ply but one too. A good
    // capture may lose more at cut nodes, or less. The captures search's margin smaller at a position never seen, or larger
    int unrest_sign = 0, unrest_takes = 0, unrest_from_qs = 0, record_loss = 0, rfp_cut_two = 0, take_bar_label = 0,
        unseen_qs = 0;
    // One switch takes out together the small rules that TEST 1014 found worth nothing: fresh evals in the order of the
    // quiet moves, the replies six plies back, deepening for a hash move on the PV, delta pruning, checks first among the
    // captures, the shuffling test, the raw eval at the captures search's last ply, its quiet checks at the first
    int small_out = 0;

    // Load from file (COUNT ints, one per line, in field order). Returns true if loaded.
    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        int* p[COUNT] = {&nmp_base, &razor_base, &razor_coeff,
                         &rev_fut_coeff, &aspiration_delta, &_singular_margin};
        int v[COUNT];
        for (int i = 0; i < COUNT; ++i)
            if (std::fscanf(f, "%d", &v[i]) != 1) { std::fclose(f); return false; }
        std::fclose(f);
        for (int i = 0; i < COUNT; ++i) *p[i] = v[i];
        return true;
    }

    // Save to file (for SPSA loop to write perturbed values)
    void save(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "%d\n%d\n%d\n%d\n%d\n%d\n",
                     nmp_base, razor_base, razor_coeff,
                     rev_fut_coeff, aspiration_delta, _singular_margin);
        std::fclose(f);
    }

    static SPSAParams& get() {
        static SPSAParams instance;
        return instance;
    }
};

// The UCI spin options, one per field. uci.cpp prints them and clamps values
// set through them to [min, max], which also keeps every divisor above zero.
struct SPSAOption {
    const char* name;
    int SPSAParams::* field;
    int min, max;
};

inline constexpr SPSAOption SPSA_OPTIONS[] = {
    {"NmpBase",         &SPSAParams::nmp_base,            2,     9},
    {"RazorBase",       &SPSAParams::razor_base,        150,   500},
    {"RazorCoeff",      &SPSAParams::razor_coeff,        30,   120},
    {"RfpCoeff",        &SPSAParams::rev_fut_coeff,      30,   160},
    {"AspirationDelta", &SPSAParams::aspiration_delta,   20,   100},
    {"SingularMargin",  &SPSAParams::_singular_margin,  100,   400},
    {"RfpNotImproving", &SPSAParams::rfp_not_improving,   0,   100},
    {"ProbcutMargin",   &SPSAParams::probcut_margin,     50,   400},
    {"NmpDepthDiv",     &SPSAParams::nmp_depth_div,     150,   800},
    {"NmpEvalDiv",      &SPSAParams::nmp_eval_div,       50,   600},
    {"DoubleExtMargin", &SPSAParams::dext_margin,         0,    64},
    {"QsSeeCoeff",      &SPSAParams::qs_see_coeff,        0,   200},
    {"NmpShallowMargin", &SPSAParams::nmp_shallow_margin, 0,  300},
    {"NmpShallowDepth", &SPSAParams::nmp_shallow_depth,   0,   12},
    {"TtStoreSlack",    &SPSAParams::tt_store_slack,      0,     8},
    {"ExtPathCap",      &SPSAParams::ext_path_cap,        0,    16},
    {"QueensRfp",       &SPSAParams::queens_rfp,       -200,   200},
    {"QueensProbcut",   &SPSAParams::queens_pc,        -200,   200},
    // The block of ideas-own
    {"CountAll",        &SPSAParams::count_all,        -100,   100},
    {"CountCut",        &SPSAParams::count_cut,        -100,   100},
    {"CountUnseen",     &SPSAParams::count_unseen,     -100,   100},
    {"CountGap",        &SPSAParams::count_gap,        -100,   100},
    {"CountPhase",      &SPSAParams::count_phase,      -100,   100},
    {"CountWorse",      &SPSAParams::count_worse,      -100,   100},
    {"CheckNoPlace",    &SPSAParams::check_no_place,   -100,   100},
    {"LoserNoPlace",    &SPSAParams::loser_no_place,   -100,   100},
    {"DropNoPlace",     &SPSAParams::drop_no_place,    -100,   100},
    {"UnrestKeeps",     &SPSAParams::unrest_keeps,     -100,   100},
    {"UnrestFut",       &SPSAParams::unrest_fut,       -100,   100},
    {"UnrestLmr",       &SPSAParams::unrest_lmr,       -100,   100},
    {"UnrestNull",      &SPSAParams::unrest_null,      -100,   100},
    {"UnrestRfp",       &SPSAParams::unrest_rfp,       -100,   100},
    {"UnrestSing",      &SPSAParams::unrest_sing,      -100,   100},
    {"UnrestCount",     &SPSAParams::unrest_count,     -100,   100},
    {"DoubtNull",       &SPSAParams::doubt_null,       -100,   100},
    {"UnseenNull",      &SPSAParams::unseen_null,      -100,   100},
    {"UnsureRazor",     &SPSAParams::unsure_razor,     -100,   100},
    {"UnseenFut",       &SPSAParams::unseen_fut,       -100,   100},
    {"DoubtCount",      &SPSAParams::doubt_count,      -100,   100},
    {"UnseenLmr",       &SPSAParams::unseen_lmr,       -100,   100},
    {"ChildUnseen",     &SPSAParams::child_unseen,     -100,   100},
    {"DoubtSing",       &SPSAParams::doubt_sing,       -100,   100},
    {"DoubtProb",       &SPSAParams::doubt_prob,       -100,   100},
    {"UnseenProb",      &SPSAParams::unseen_prob,      -100,   100},
    {"SingFrom",        &SPSAParams::sing_from,        -100,   100},
    {"SingSlack",       &SPSAParams::sing_slack,       -100,   100},
    {"SingLowWide",     &SPSAParams::sing_low_wide,    -100,   100},
    {"SingOnce",        &SPSAParams::sing_once,        -100,   100},
    {"SingHalf",        &SPSAParams::sing_half,        -100,   100},
    {"IirFrom",         &SPSAParams::iir_from,         -100,   100},
    {"IirTwo",          &SPSAParams::iir_two,          -100,   100},
    {"QuietNoPc",       &SPSAParams::quiet_no_pc,      -100,   100},
    {"SmallFirst",      &SPSAParams::small_first,      -100,   100},
    {"ProbSecond",      &SPSAParams::prob_second,      -100,   100},
    {"NullFails",       &SPSAParams::null_fails,       -100,   100},
    {"RfpBeside",       &SPSAParams::rfp_beside,       -100,   100},
    {"NullDraw",        &SPSAParams::null_draw,        -100,   100},
    {"ProbDraw",        &SPSAParams::prob_draw,        -100,   100},
    {"LowDraw",         &SPSAParams::low_draw,         -100,   100},
    {"BackOrder",       &SPSAParams::back_order,       -100,   100},
    {"BackLmr",         &SPSAParams::back_lmr,         -100,   100},
    {"TwiceOrder",      &SPSAParams::twice_order,      -100,   100},
    {"TwiceLmr",        &SPSAParams::twice_lmr,        -100,   100},
    {"TakenBack",       &SPSAParams::taken_back,       -100,   100},
    {"LateFind",        &SPSAParams::late_find,        -100,   100},
    {"LabelLesson",     &SPSAParams::label_lesson,     -100,   100},
    {"RootTeaches",     &SPSAParams::root_teaches,     -100,   100},
    {"PvTeaches",       &SPSAParams::pv_teaches,       -100,   100},
    {"QsCheckTeaches",  &SPSAParams::qs_check_teaches, -100,   100},
    {"EvalLessonDeep",  &SPSAParams::eval_lesson_deep, -100,   100},
    {"KingZones",       &SPSAParams::king_zones,       -100,   100},
    {"MaterialOdds",    &SPSAParams::material_odds,    -100,   100},
    {"ReplySquares",    &SPSAParams::reply_squares,    -100,   100},
    {"ThreatMain",      &SPSAParams::threat_main,      -100,   100},
    {"OwnHistory",      &SPSAParams::own_history,      -100,   100},
    {"TakeOwn",         &SPSAParams::take_own,         -100,   100},
    {"NodeState",       &SPSAParams::node_state,       -100,   100},
    {"CorrMaterial",    &SPSAParams::corr_material,    -100,   100},
    {"CorrHalves",      &SPSAParams::corr_halves,      -100,   100},
    {"LowPlyFive",      &SPSAParams::low_ply_five,     -100,   100},
    {"LoserOrder",      &SPSAParams::loser_order,      -100,   100},
    {"OrderValue",      &SPSAParams::order_value,      -100,   100},
    {"FarNoChecks",     &SPSAParams::far_no_checks,    -100,   100},
    {"PassNoChecks",    &SPSAParams::pass_no_checks,   -100,   100},
    {"QsCutHalf",       &SPSAParams::qs_cut_half,      -100,   100},
    {"DoubtQs",         &SPSAParams::doubt_qs,         -100,   100},
    {"CountHash",       &SPSAParams::count_hash,       -100,   100},
    {"CountRoot",       &SPSAParams::count_root,       -100,   100},
    {"CountPv",         &SPSAParams::count_pv,         -100,   100},
    {"CountNear",       &SPSAParams::count_near,       -100,   100},
    {"DoubtLmr",        &SPSAParams::doubt_lmr,        -100,   100},
    {"WorseLmr",        &SPSAParams::worse_lmr,        -100,   100},
    {"PhaseLmr",        &SPSAParams::phase_lmr,        -100,   100},
    {"InCheckLmr",      &SPSAParams::in_check_lmr,     -100,   100},
    {"HashFell",        &SPSAParams::hash_fell,        -100,   100},
    {"AfterTake",       &SPSAParams::after_take,       -100,   100},
    {"EscapeLmr",       &SPSAParams::escape_lmr,       -100,   100},
    {"AnswerLmr",       &SPSAParams::answer_lmr,       -100,   100},
    {"RootLmr",         &SPSAParams::root_lmr,         -100,   100},
    {"QuietRank",       &SPSAParams::quiet_rank,       -100,   100},
    {"FutLabel",        &SPSAParams::fut_label,        -100,   100},
    {"SeeLabel",        &SPSAParams::see_label,        -100,   100},
    {"DoubtFut",        &SPSAParams::doubt_fut,        -100,   100},
    {"ChildNewFut",     &SPSAParams::child_new_fut,    -100,   100},
    {"RfpLate",         &SPSAParams::rfp_late,         -100,   100},
    {"RfpTake",         &SPSAParams::rfp_take,         -100,   100},
    {"QuietNoRfp",      &SPSAParams::quiet_no_rfp,     -100,   100},
    {"HangNull",        &SPSAParams::hang_null,        -100,   100},
    {"ProbOrder",       &SPSAParams::prob_order,       -100,   100},
    {"ProbTeaches",     &SPSAParams::prob_teaches,     -100,   100},
    {"RivalsShallow",   &SPSAParams::rivals_shallow,   -100,   100},
    {"BareEntry",       &SPSAParams::bare_entry,       -100,   100},
    {"VerifyReal",      &SPSAParams::verify_real,      -100,   100},
    {"AskGain",         &SPSAParams::ask_gain,         -100,   100},
    {"QsThree",         &SPSAParams::qs_three,         -100,   100},
    {"EndsSecond",      &SPSAParams::ends_second,      -100,   100},
    {"CheckSee",        &SPSAParams::check_see,        -100,   100},
    {"HindOnce",        &SPSAParams::hind_once,        -100,   100},
    {"RawMiss",         &SPSAParams::raw_miss,         -100,   100},
    {"UnrestSign",      &SPSAParams::unrest_sign,      -100,   100},
    {"UnrestTakes",     &SPSAParams::unrest_takes,     -100,   100},
    {"UnrestFromQs",    &SPSAParams::unrest_from_qs,   -100,   100},
    {"RecordLoss",      &SPSAParams::record_loss,      -100,   100},
    {"RfpCutTwo",       &SPSAParams::rfp_cut_two,      -100,   100},
    {"TakeBarLabel",    &SPSAParams::take_bar_label,   -100,   100},
    {"UnseenQs",        &SPSAParams::unseen_qs,        -100,   100},
    {"SmallOut",        &SPSAParams::small_out,        -100,   100},
};

// What a switch of ideas-own says: on, and 1 for on, -1 for the other way round, 0 for off
constexpr bool own_on(int option) { return option >= 50; }
constexpr int own_side(int option) { return option >= 50 ? 1 : option <= -50 ? -1 : 0; }

// A default outside its own range makes the match runners refuse the engine
// before the first move, so such a table does not compile.
constexpr bool spsa_defaults_in_range() {
    const SPSAParams defaults{};
    for (const SPSAOption& o : SPSA_OPTIONS)
        if (defaults.*o.field < o.min || defaults.*o.field > o.max) return false;
    return true;
}
static_assert(spsa_defaults_in_range(), "an option's default lies outside its min and max");

inline const SPSAOption* find_spsa_option(const std::string& name) {
    for (const SPSAOption& o : SPSA_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}
