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
inline int RFP_UNSEEN = 16;             // for each ply of depth where there is no hash entry, centipawns
inline int RFP_LAST_CUT = 24;           // at depth 1 where the node is expected to cut, centipawns
// And for the doubt of the correction, which is the usual size of its error in centipawns
inline int DOUBT_USUAL = 33;            // the doubt for which nothing is taken off, centipawns
inline int DOUBT_WEIGHT = 3;            // what each centipawn beyond it takes off, centipawns
inline int DOUBT_MIN = -20, DOUBT_MAX = 40;   // the least and the most that gives, centipawns

// The null move: what each one that cut beside the node, under the same parent, takes off its bar
inline int NULL_CUT_BAR = 39;           // centipawns

// The rank reduction: what a move's rank among the node's legal moves and the node itself ask for. Pruning judges a
// move at the depth it leaves, and the whole reduction starts from it
inline int RANK_LOG = 2244;             // factor of the logarithms of depth and rank, hundredths
inline int RANK_OFFSET = 897;           // added for every move, 1024ths of a ply
inline int RANK_NOT_IMPROVING = 193;    // part of the logarithms' product added when not improving, 512ths
inline int RANK_PV_NODE = 532;          // taken off at a PV node, 1024ths of a ply
inline int RANK_ON_PV = 958;            // added on the PV, 1024ths of a ply

// The late move count: no quiet move is searched once the node has met this many legal moves and the square of its
// depth more, or half of that when it is not improving
inline int LATE_COUNT = 4;              // moves
inline int LATE_COUNT_NEAR = 125;       // the part of that number that counts at depths 1 and 2, percent
inline int LATE_COUNT_DEEP = 75;        // and from depth 3 on, percent

// Pruning a quiet move by its log odds, by futility and by exchange
inline int QUIET_ODDS_FLOOR = 1000;     // how far below 0 they may lie at depth 0, thousandths of a unit
inline int QUIET_ODDS_FLOOR_PLY = 1000; // more of it for each ply of depth, thousandths of a unit
inline int QUIET_ODDS = 166;            // weight of them in the depth it is judged at, percent
inline int QUIET_ODDS_OFFSET = 3500;    // added to that, points of the tables
inline int QUIET_ODDS_PLY = 3399;       // the points that move that depth by a ply
inline int QUIET_ODDS_CURVE = 6;        // more of them, times the depth's distances from 8 and from 9
inline int QUIET_ODDS_DEPTH_MAX = 16;   // they grow no further from this depth on, plies
inline int QUIET_FUT_DEPTH = 12;        // futility acts below this depth, plies
inline int QUIET_FUT_BASE = 119;        // futility's margin at depth 0, centipawns
inline int QUIET_FUT_PLY = 88;          // more of it for each ply, centipawns
inline int QUIET_FUT_ABOVE = 67;        // more of it where the eval beats alpha, centipawns
inline int QUIET_FUT_SHORT = 30;        // how far below alpha the two must stay together, centipawns
inline int QUIET_EXCHANGE = 10;         // what it may lose by exchange, centipawns a squared ply

// Pruning a capture by futility, and a capture or a quiet check by exchange
inline int CAPTURE_FUT_DEPTH = 8;       // futility acts below this depth, plies
inline int CAPTURE_FUT_BASE = 183;      // futility's margin at depth 0, centipawns
inline int CAPTURE_FUT_PLY = 186;       // more of it for each ply, centipawns
inline int CAPTURE_FUT_HIST = 60;       // more of it for 1024 points of capture history, centipawns
inline int CAPTURE_FUT_VICTIM[6] = {163, 610, 645, 997, 1983, 0};   // and for the victim, centipawns of eval
inline int CAPTURE_EXCHANGE = 79;       // what it may lose by exchange, centipawns a ply of depth
inline int CAPTURE_EXCHANGE_HIST = 9;   // more of that for 1024 points of capture history, centipawns

// The whole reduction, on top of the rank reduction, in 1024ths of a ply where the line gives no unit
inline int LMR_OFFSET = 47;             // added for every move
inline int LMR_RANK = 32;               // taken off for each legal move met, the move itself included
inline int LMR_CORRECTION = 195;        // taken off for each centipawn of the eval's correction, hundredths
inline int LMR_ON_PV = 1968;            // taken off on the PV
inline int LMR_PV_NODE = 0;             // taken off there too at a PV node itself
inline int LMR_HASH_ABOVE = 889;        // taken off there too where the hash value beats alpha
inline int LMR_HASH_DEEP = 834;         // taken off there too where the entry is as deep as the node
inline int LMR_HASH_DEEP_CUT = 1077;    // and more of that at a cut node
inline int LMR_CUT = 2712;              // added at a cut node
inline int LMR_CUT_NO_HASH = 877;       // added at a cut node without a hash move
inline int LMR_HASH_CAPTURE = 1057;     // added when the hash move is a capture
inline int LMR_CUTOFFS_2 = 257;         // added once two nodes at the child's ply have cut
inline int LMR_CUTOFFS_3 = 408;         // added there too once three have
inline int LMR_CUTOFFS_ALL = 368;       // added there too at an all node
inline int LMR_HASH_MOVE = 1909;        // taken off for the hash move where fewer have
inline int LMR_MAIN = 103;              // taken off for 1024 points of a quiet move's main history
inline int LMR_ONE_PLY = 223;           // and of its one-ply reply history
inline int LMR_TWO_PLY = 208;           // and of its two-ply reply history
inline int LMR_CAPTURE_HIST = 68;       // taken off for 1024 points of a capture's history
inline int LMR_HISTORY = 100;           // weight of those four, percent
inline int LMR_VICTIM[6] = {166, 622, 657, 1016, 2021, 0};   // taken off for the piece a capture takes
inline int LMR_VICTIM_WEIGHT = 100;     // weight of that, percent
inline int LMR_ALPHA_GAP = 984;         // added for each centipawn the eval lies below alpha, hundredths
inline int LMR_GAP_MIN = -50, LMR_GAP_MAX = 75;   // that gap counts between these, centipawns
inline int LMR_UNREST = 4;              // taken off for each centipawn from the move's last value to its eval
inline int LMR_UNREST_USUAL = 80;       // beyond so many
inline int LMR_UNREST_MIN = -256, LMR_UNREST_MAX = 768;   // the least and the most that gives
inline int LMR_ALL_NODE = 268;          // an all node adds the sum times this over the divisor that follows
inline int LMR_ALL_PLY = 256;           // that divisor for each ply of depth
inline int LMR_ALL_OFFSET = 286;        // and what is added to it
inline int LMR_DEEPER = 2;              // the most a move is searched deeper, plies
inline int LMR_FIRST = 5114;            // the sum above which a non-PV node's first move loses a ply
inline int LMR_FIRST_SECOND = 195;      // how much further up it loses a second one
inline int LMR_FIRST_NO_HASH = 1244;    // added to that sum without a hash move

// The search again after a reduced move beat alpha
inline int RESEARCH_DEEPER = 45;        // a ply deeper from this far above the best, centipawns
inline int RESEARCH_SHALLOWER = 7;      // a ply shallower up to this far above it, centipawns

// A PV node after a move raised alpha
inline int RAISED_PLIES = 2;            // what its other moves lose, plies
inline int RAISED_MIN_DEPTH = 4;        // from this depth on, plies
inline int RAISED_MAX_DEPTH = 12;       // and below this one, plies

// How the histories learn from a cutoff. The base of the bonus and of the penalty, before each table's own weight
inline int BONUS_PLY = 133;             // bonus for each ply of depth, points
inline int BONUS_OFFSET = 85;           // taken off it, points
inline int BONUS_MAX = 1379;            // the most the two give, points
inline int BONUS_HASH_MOVE = 378;       // added when the hash move cut, points
inline int BONUS_CLEAR = 60;            // a cutoff this far above beta counts as a ply deeper, centipawns
inline int BONUS_FAILED = 256;          // one part in this many more for each move that failed before
inline int PENALTY_PLY = 968;           // penalty for each ply of depth, points
inline int PENALTY_OFFSET = 235;        // taken off it, points
inline int PENALTY_MAX = 2244;          // the most the two give, points
// What each table takes of the two
inline int BONUS_MAIN = 201;            // main history, percent of the bonus
inline int BONUS_ONE_PLY = 29;          // one-ply reply table, percent of the bonus
inline int BONUS_ONE_PLY_OFFSET = 40;   // added there, points
inline int BONUS_TWO_PLY = 20;          // two-ply reply table, percent of the bonus
inline int BONUS_CAPTURE = 213;         // capture history, percent of the bonus
inline int PENALTY_MAIN = 277;          // main history, percent of the penalty
inline int PENALTY_FADE = 90;           // what each failed quiet move keeps of the last one's, percent
inline int PENALTY_ONE_PLY = 145;       // one-ply reply table, thousandths of the main history's
inline int PENALTY_TWO_PLY = 98;        // two-ply reply table, thousandths of the main history's
inline int PENALTY_CAPTURE = 206;       // capture history, percent of the penalty
inline int REPLY_STEP = 123;            // weight of every step of the two reply tables here, percent
// The replies four and six plies after a move take these parts of every step of the two-ply reply table
inline int REPLY_FOUR_PLY = 257;        // of REPLY_PARTS
inline int REPLY_SIX_PLY = 203;         // of REPLY_PARTS
inline int REPLY_PARTS = 345;           // the parts of the whole step
// From a cutoff by the hash entry
inline int HASH_CUT_BONUS = 324;        // main history, points a ply of depth
inline int HASH_CUT_REPLY = 7;          // the reply tables take one part in this many of it

// From the change of the static eval a quiet move made
inline int EVAL_CHANGE_CP = 29;         // for each centipawn of the change, points
inline int EVAL_CHANGE_OFFSET = 1367;   // added to it, points
inline int EVAL_CHANGE_WEIGHT = 512;    // weight of the two, 1024ths
inline int EVAL_CHANGE_MIN = -149, EVAL_CHANGE_MAX = 138;   // the change counts between these, centipawns

// For the opponent's move that led to a node where every move failed low. Its weight:
inline int HELD_OFFSET = -235;          // to start with
inline int HELD_PLY = 59;               // for each ply of depth
inline int HELD_PLY_MAX = 431;          // the most that gives
inline int HELD_LATE = 200;             // when it was its node's HELD_LATE_RANK-th searched move or later
inline int HELD_LATE_RANK = 9;          // moves
inline int HELD_BELOW_EVAL = 152;       // when the value lies HELD_EVAL_GAP below the node's eval
inline int HELD_EVAL_GAP = 87;          // centipawns
inline int HELD_BELOW_PARENT = 153;     // when it lies HELD_PARENT_GAP below the parent's, seen from here
inline int HELD_PARENT_GAP = 50;        // centipawns
// What the weight multiplies, and what each table takes of the product
inline int HELD_BONUS_PLY = 148;        // for each ply of depth
inline int HELD_BONUS_OFFSET = 83;      // taken off it
inline int HELD_BONUS_MAX = 1217;       // the most the two give
inline int HELD_MAIN = 147;             // main history, points for 10000 of the product
inline int HELD_ONE_PLY = 71;           // one-ply reply table, points for 10000 of it
inline int HELD_TWO_PLY = 49;           // two-ply reply table, points for 10000 of it
inline int HELD_STEP = 100;             // weight of the three, percent
inline int HELD_CAPTURE = 1300;         // capture history when that move was a capture, points

// The tables that order and prune the quiet moves: what they hold and how they learn, all by one rule (search.cpp explains
// it above teach_voices)
inline constexpr int ODDS = 7040;                 // points of an entry for one unit of the log odds
inline constexpr int ODDS_LIMIT = 4545;           // no entry goes further than this from 0, thousandths of a unit
// How far an entry of each table moves for a whole error, thousandths of a unit: main, the replies one, two, three, four
// and six plies back, pawns, low-ply, our own pieces, and for ideas-own both kings and the material
inline int LESSON_RATE[11] = {25, 110, 80, 80, 50, 40, 70, 70, 70, 60, 60};
inline constexpr int LESSON_EARLY = 350;          // the first lesson of an entry weighs up to this much more, percent
inline constexpr int LESSON_EARLY_FADE = 5;       // that part is down to a half after so many, lessons
inline int LESSON_PLY = 5;              // a lesson weighs more by this for each ply of depth, percent
inline int LESSON_PLY_MAX = 40;         // up to so many, plies
inline int LESSON_SUCCESS = 120;        // weight of a move that beat alpha, percent
inline constexpr int LESSON_LEAST = 100;          // an error below this teaches the moves' tables nothing, thousandths
inline int LESSON_NODE = 25;            // how far the node's small tables move, thousandths of a unit
inline int NODE_START = -1500;          // what the first of them starts from, thousandths of a unit
// The lesson of the static eval: by its change a move is as good as one with this chance
inline int LESSON_EVAL = 90;            // weight of the lesson, percent
inline int LESSON_EVAL_UNIT = 60;       // change of the eval for one unit of the log odds, centipawns
inline int LESSON_EVAL_OFFSET = 88;     // added to it, centipawns

// The order of the quiet moves. What it adds to their log odds for the move itself: the worth of a piece that leaves the
// attack of a lesser one, taken off for one that enters it, a fixed amount for a direct check, and the static eval
inline int ORDER_LESSER[6] = {0, 790, 830, 1290, 2560, 0};   // thousandths of a unit, pawn to king
inline int ORDER_CHECK = 1010;          // for one that loses at most ORDER_CHECK_LOSS, thousandths of a unit
inline int ORDER_CHECK_LOSS = 30;       // by exchange, centipawns
inline int ORDER_EVAL_CP = 70;          // for a centipawn that the move adds to the eval, points of an entry
// A capture that loses more than this by exchange comes after the quiet moves whose score is at least ORDER_LAST
inline int CAPTURE_LOSS[6] = {32, 121, 128, 198, 395, 0};   // by the piece it takes, centipawns
inline int CAPTURE_LOSS_HIST = 15;      // more of it for 1024 points of capture history, centipawns
inline int ORDER_LAST = -5600;          // points of an entry
// In check, where qsearch orders its evasions, the main history and beside it
inline int EVASION_ONE_PLY = 209;       // weight of the one-ply reply table, percent
inline int EVASION_TWO_PLY = 209;       // weight of the two-ply reply table, percent

// The correction history (search.cpp explains it above teach_correction)
inline constexpr int CORRECTION_TABLE_MAX = 64;   // the most one of its six tables adds to an eval, centipawns
inline int CORRECTION_LESSON_MAX = 200; // the most of a miss that a lesson takes, centipawns
inline constexpr int CORRECTION_NEW = 350;        // the variance of an entry never taught, square centipawns
inline int CORRECTION_NOISE_CUT = 600;  // the variance of what a cut says, square centipawns
inline int CORRECTION_NOISE_LOW = 850;  // of what a node that failed low says
inline int CORRECTION_NOISE_TAKE = 12000; // of what a cut by a capture says
inline int CORRECTION_DRIFT = 5;        // what a lesson adds to an entry's variance, 16ths of a square centipawn
inline int CORRECTION_LEAK = 150;       // what an entry gives back of its value beside a lesson's miss, percent

// For the tuning night alone: numbers that main has in its code (as on branch night-both)
inline int HINDSIGHT_SUM = 195;         // a ply less where both sides' evals add up to more than this, centipawns
inline int REVERSE_FUT_ENDING = 30;     // reverse futility's margin is this much smaller in an ending, centipawns
inline int CHECK_EXT_GAIN = 123;        // a check that wins this much by exchange goes a ply deeper, centipawns
inline int SINGULAR_THREE = 48;         // three plies from this many 16ths of a centipawn below the bound, a ply of depth
inline int EVAL_ORDER_MAX = 300;        // the most of a change of the eval that the order of quiet moves counts, centipawns
inline int QS_DELTA = 200;              // the captures search ends when a queen and this do not reach alpha, centipawns
inline int QS_STAND_PAT = 50;           // the part of the way from beta to the eval that a stand pat returns, percent
inline int QS_CHECK_LOSS = 0;           // what a quiet check there may lose by exchange, centipawns
inline int QS_TAKE_MARGIN = 240;        // a capture there is tried where its victim and this lift the eval to alpha, centipawns
inline int HASH_FAR_ABOVE = 337;        // a hash bound this far above beta ends a node four plies deeper, centipawns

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

    // -----------------------------------------------------------------------------------------------------------------
    // THE BLOCK OF ideas-engines, A (tests only, never merged as it is)
    // -----------------------------------------------------------------------------------------------------------------
    // Ideas of other engines for whole nodes, the hash table and the root. Each is a switch, off at 0, and with all of them
    // at 0 the search is the one without this block. On at 50 and above, and where a line says "or" the other way round at
    // -50 and below (own_side). search.cpp explains each one where it acts, by its name, and says whose idea it is
    //
    // The hash table. Its key takes in the clock of the 50-move rule. A lower bound that beats beta by little has to be a ply
    // deeper to cut. A cutoff by it costs the quiet move that led there. A raised alpha is stored at once. A store that is
    // refused takes a ply off the deeper entry. A stand pat leaves its eval. A hash move that a rival beats loses its place
    int clock_key = 0, hash_band = 0, hash_cut_malus = 0, raise_stores = 0, store_erodes = 0, stand_stores = 0,
        rival_clears = 0;
    // Reverse futility and razoring. The margin bends with the depth, smaller up to depth 3 and larger from 5 on, or the
    // other way. It is wider where a lesser piece attacks one of ours, or tighter. Razoring goes on to depth 7, or ends at
    // depth 2. Where its captures search finds alpha in reach, the node goes on a ply less deep
    int rfp_curve = 0, rfp_threat = 0, razor_reach = 0, razor_trim = 0;
    // The null move. Its bar falls with the depth, or rises. It is lower where the nodes a ply below have hardly cut, or
    // higher. A pass goes a ply deeper where the hash table says nothing of the position, or where it does. From depth 10 on
    // a pass that cuts is not believed, the node goes on five plies less deep
    int null_slope = 0, null_replies = 0, null_blind = 0, null_shallow = 0;
    // ProbCut. None where a hash entry that is deep enough stays below its bar. None but at expected cut nodes. Its search
    // is less deep the further the eval stands above beta, or deeper. The capture of the hash entry goes first. The exchange
    // has to win ten sixteenths of what the eval lacks to the bar, not all of it
    int pc_hash_gate = 0, pc_cut_only = 0, pc_eval_depth = 0, pc_hash_first = 0, pc_see_share = 0;
    // The hash move and the singular test. Below its depths a hash move goes a ply deeper where the eval lies well under
    // alpha. What a hash move with rivals loses at cut nodes and what it loses where its value beats beta change places. A
    // multi-cut costs the hash move in the tables. The margin is larger for a hash move with a good record, or smaller. No
    // test far from the root. The second ply only off the PV, the third only for a quiet move
    int low_ext = 0, neg_swap = 0, mcut_malus = 0, sing_history = 0, sing_ply_cap = 0, double_gate = 0;
    // The correction of the eval. None where the hash entry has a move. A cut by a capture teaches it nothing. The table by
    // the pawns stands apart for boards without a queen. One more table by the moves one and four plies back, and one by the
    // piece and the square of the last move
    int hash_no_corr = 0, corr_quiet_only = 0, corr_queen = 0, corr_four = 0, corr_move = 0;
    // The root. The eval leans toward the side that the root's last score favours, or away from it. The window starts small
    // and grows with the square of the last score. After a fail high its lower end follows. After a fail low its upper end
    // goes three quarters of the way down, or one quarter, in place of half. The depth falls from the first fail high on
    int optimism = 0, asp_square = 0, asp_narrow = 0, asp_three = 0, root_drop_first = 0;
    // More of the same kinds, met in the same engines. Every new node leaves its eval in the hash table at once. A cutoff by
    // the hash table teaches its move only after one of the first three moves. An entry that is deep enough but whose bound
    // is of no use gives a shallow node a ply, or takes one
    int eval_stores = 0, hash_cut_early = 0, misfit_ply = 0;
    // Reverse futility in check, by the hash value. None where a quiet hash move has a poor record. No null move where the
    // hash entry says that the node stays below beta, and none where the singular test comes. The null move's bar is higher
    // where the entry came from the PV, or lower. A pass goes a ply deeper where the side to move does not improve, or where
    // it does
    int rfp_in_check = 0, rfp_hash_move = 0, null_hash_gate = 0, null_no_sing = 0, null_pv = 0, null_better = 0;
    // The bar of the small ProbCut from the hash entry rises with the depth, or falls. ProbCut only where the eval reaches
    // beta. The second and the third ply of the singular test come sooner the larger the correction of the eval is, or later.
    // A multi-cut says a value drawn toward beta
    int small_pc_slope = 0, pc_above_beta = 0, double_corr = 0, mcut_draw = 0;
    // Up to depth 4 a hash bound does not end a node that is expected to do the opposite. ProbCut from depth 3 on, or from
    // depth 5. Its bar rises with the depth, or falls
    int hash_label = 0, pc_from = 0, pc_slope = 0;
    // The margin of reverse futility is smaller the more the eval has improved, or larger. Wider where the correction has
    // raised the eval and tighter where it has lowered it, or the other way. Wider the better the record of the move that
    // led here is, or tighter. The bar of the null move is higher with few men on the board and lower with many, or the other
    // way. The bar of the small ProbCut is higher the more plies its entry is short, or lower
    int rfp_gain = 0, rfp_raised = 0, rfp_record = 0, null_men = 0, small_pc_gap = 0;
    // A store that is refused leaves its move in the entry, or only where the entry has none. Razoring believes its captures
    // search whatever it says. A hash move with rivals loses three plies in both cases. A hash move at low depth goes two
    // plies deeper where the eval lies far under alpha, and one from depth 5 to 7 where its entry is too shallow for the test
    int move_stores = 0, razor_sure = 0, neg_both = 0, low_ext_two = 0, shallow_ext = 0;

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
    // Who asks decides how deep an answer has to be, ours. The hash entry may be a ply short to end the node, or has to be a
    // ply deeper: in a singular test, after a pass, below ProbCut's capture, in the first search of a reduced move, in the
    // second one, from depth 9 on, and where its value lies 150 and more beyond the bound
    int keep_sing = 0, keep_null = 0, keep_prob = 0, keep_look = 0, keep_second = 0, keep_deep = 0, keep_far = 0;
    // More after the label of the node, or of the child that asks. The bar for a deeper second search higher at cut nodes and
    // lower at all nodes, or the other way. A cutoff's value drawn to beta twice as much at all nodes and not at all at cut
    // nodes, or the other way. The double extension sooner for a quiet hash move and later for a capture, or the other way.
    // After a pass no capture is a recapture. In the first search of a reduced move a multi-cut has to beat beta by 20, and
    // its own moves are pruned a quarter ply sooner, or later. After a pass reverse futility 20 tighter, or wider
    int research_label = 0, soft_label = 0, double_quiet = 0, recap_null = 0, look_mcut = 0, look_prune = 0, trial_rfp = 0;
    // Knock-outs, each takes one of the 18 rules out that TEST 1014 chose at 40 ms a move, to see which of them hold in
    // longer games. With all of them on the search is the one before the 18
    int ko_count_tilt = 0, ko_child_unrest = 0, ko_doubt_rfp = 0, ko_sing_lower = 0, ko_rfp_unseen = 0, ko_rfp_last_cut = 0,
        ko_look_teaches = 0, ko_worst_quiets = 0, ko_soft_cut = 0, ko_pv_hash_ply = 0, ko_own_force = 0, ko_clear_cut = 0,
        ko_take_bar = 0, ko_null_cuts = 0, ko_hash_teaches = 0, ko_record_gain = 0, ko_see_no_place = 0, ko_hash_age = 0;
    // What the tables of the quiet moves cost in memory, ours. Our own pieces' table speaks from depth 3 on alone, or has a
    // quarter of its rows. A hash move that ends its node teaches the tables from depth 3 on alone. The replies three, four
    // and six plies back speak from depth 3 on alone
    int own_deep = 0, own_few = 0, hash_teach_deep = 0, far_deep = 0;
    // For long searches. An entry keeps its depth however many searches old it is. An old entry counts eight plies less for
    // each search since when one has to go, so a deep one outlives this search's shallow ones (both as in Stockfish). No
    // ply less for want of a hash move where every move is expected to fail, as there too. All tables of the quiet moves
    // learn at two thirds of their pace, or at three halves. Ours: only the entries with 15 lessons and more do, at a half
    // or at three halves
    int age_none = 0, keep_old = 0, iir_not_all = 0, lesson_slow = 0, lesson_long = 0;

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

    // -----------------------------------------------------------------------------------------------------------------
    // THE BLOCK OF ideas-engines, B (tests only, never merged as it is)
    // -----------------------------------------------------------------------------------------------------------------
    // Each is one small idea of another engine, off at 0, and with all of them at 0 the search is the one without this
    // block. On at 50 and above, and where a line says "or" the other way round at -50 and below (own_side). search.cpp
    // explains each one where it acts, by its name, and says whose it is
    //
    // Reductions. Less off the PV too where the hash entry is as deep as the node, or more. More where the parent was
    // reduced far more than this move is, or less. A reduced move of a PV node goes a ply deeper, or a ply less deep. More
    // for each move that has raised alpha before, or less
    int lmr_hash_deep = 0, parent_gap = 0, pv_two = 0, raise_lmr = 0;
    // The second search of a reduced quiet move teaches the reply tables. A PV node goes straight to the open window in place
    // of it
    int look_reply = 0, skip_second = 0;
    // At expected cut nodes more for quiet moves, or less. Then four pairs of facts, more where both hold, or less: a cut
    // node that is not improving, a cut node and a capture, an entry from the PV that is as deep as the node, a cut node and
    // a check
    int cut_quiet = 0, pair_cut_worse = 0, pair_cut_take = 0, pair_pv_deep = 0, pair_check_cut = 0;
    // A quiet move whose piece is lost by exchange on its new square goes less deep, or deeper. So do all moves where the eval
    // stands far above beta and nothing of ours is attacked by a lesser piece, and at nodes of the root's side where it
    // stands far above the root's. Three steps in place of improving or not, the third more reduction where the eval has
    // fallen far, or less
    int lands_bad = 0, high_eval = 0, root_eval = 0, worsening = 0;
    // A quiet move to a square that both sides attack goes less deep, or deeper. A knight or bishop that lands on an outpost
    // is reduced less, or more. A trade of queens that wins nothing comes after the quiet moves and goes a ply less deep
    int contest_square = 0, outpost = 0, queen_trade = 0;
    // What expected all nodes add to a reduction counts twice, or not at all. The first move of a node off the PV loses a ply
    // from a smaller sum on up to depth 4, or never one
    int all_shrink = 0, full_trim = 0;
    //
    // Skipping. Futility never drops the first quiet move of a node. The first quiet move that it drops is searched all the
    // same if the exchange test lets it, and the list ends behind it
    int first_quiet = 0, fut_see = 0;
    // The exchange bar of a quiet move is laxer for one with good odds, or stricter. That of a capture leans twice as much
    // on its history, or not at all. It grows with the square of the depth, and the one of quiet moves in a straight line
    int see_history_quiet = 0, see_history_take = 0, take_see_square = 0, quiet_see_line = 0;
    // The futility margin of a capture is wider on the square of the last move
    int fut_recapture = 0;
    //
    // Order and histories. Sooner come a pawn that another one holds and that attacks a piece, and a move that attacks a
    // piece of higher worth from a safe square. Later comes a pawn in front of our king. The last quiet move that cut where
    // the pawns and kings stood alike comes sooner
    int push_threat = 0, hits_higher = 0, wall_pawn = 0, struct_refute = 0;
    // A lesson counts as often as the move was searched at the node. Captures of a target that is defended have a history
    // apart. An entry of the reply tables fades by what all of them say. A cutoff by another move than the hash move teaches
    // more, and the hash move loses more
    int tried_count = 0, take_defended = 0, shared_decay = 0, off_hash_cut = 0;
    // The bonus of a cutoff is larger where the move that led there had a good record. The reply tables learn faster the more
    // of them agree that a move is good. Two small tables of the log odds, by the square a move leaves and by the one it
    // enters. The change of the eval teaches below depth 6 or at a first visit alone
    int parent_score = 0, chain_reply = 0, square_voices = 0, eval_teach_low = 0;
    // Promotions to less than a queen wait with the losing captures. At the root and the two plies below a quiet move comes
    // sooner by its share of the nodes so far. At expected all nodes a failed move pays as at a ply deeper
    int under_last = 0, node_share = 0, malus_depth = 0;
    //
    // Captures search. At its first ply a quiet hash move goes first if its bound is not an upper one
    int qs_hash_quiet = 0;
    //
    // Sixteen more, found on the way. A reduced quiet move that beats alpha earns in the reply tables whatever its second
    // search says. The margins of the second search's depth grow with the depth. At PV nodes no capture is reduced, the
    // second move is not, and the pruning rules judge a move a ply deeper, or a ply less deep
    int look_bonus = 0, second_by_depth = 0, pv_take_full = 0, pv_later = 0, pv_judge = 0;
    // A capture that was put back for its exchange goes less deep, or deeper. A node whose hash move lost plies in the
    // singular test counts as an expected cut node from there on. A little noise in the reduction. A move with a negative
    // sum goes a ply deeper at a node that was on the PV
    int loser_lmr = 0, neg_label = 0, dither_lmr = 0, old_pv_back = 0;
    // A cutoff earns less at expected cut nodes, or more. One right after a pass teaches as at a ply deeper. One costs the
    // first quiet move that led there. The more moves failed, the less each pays
    int cut_earns = 0, pass_teaches = 0, first_refuted = 0, many_pay_less = 0;
    // Sooner come a quiet move that attacks a square beside their king, and pawn moves, or these later. The worth of the
    // victim counts twice in the order of the captures, or half
    int hits_ring = 0, pawn_sooner = 0, victim_more = 0;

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
    // The block of ideas-engines, A
    {"ClockKey",        &SPSAParams::clock_key,        -100,   100},
    {"HashBand",        &SPSAParams::hash_band,        -100,   100},
    {"HashCutMalus",    &SPSAParams::hash_cut_malus,   -100,   100},
    {"RaiseStores",     &SPSAParams::raise_stores,     -100,   100},
    {"StoreErodes",     &SPSAParams::store_erodes,     -100,   100},
    {"StandStores",     &SPSAParams::stand_stores,     -100,   100},
    {"RivalClears",     &SPSAParams::rival_clears,     -100,   100},
    {"RfpCurve",        &SPSAParams::rfp_curve,        -100,   100},
    {"RfpThreat",       &SPSAParams::rfp_threat,       -100,   100},
    {"RazorReach",      &SPSAParams::razor_reach,      -100,   100},
    {"RazorTrim",       &SPSAParams::razor_trim,       -100,   100},
    {"NullSlope",       &SPSAParams::null_slope,       -100,   100},
    {"NullReplies",     &SPSAParams::null_replies,     -100,   100},
    {"NullBlind",       &SPSAParams::null_blind,       -100,   100},
    {"NullShallow",     &SPSAParams::null_shallow,     -100,   100},
    {"PcHashGate",      &SPSAParams::pc_hash_gate,     -100,   100},
    {"PcCutOnly",       &SPSAParams::pc_cut_only,      -100,   100},
    {"PcEvalDepth",     &SPSAParams::pc_eval_depth,    -100,   100},
    {"PcHashFirst",     &SPSAParams::pc_hash_first,    -100,   100},
    {"PcSeeShare",      &SPSAParams::pc_see_share,     -100,   100},
    {"LowExt",          &SPSAParams::low_ext,          -100,   100},
    {"NegSwap",         &SPSAParams::neg_swap,         -100,   100},
    {"McutMalus",       &SPSAParams::mcut_malus,       -100,   100},
    {"SingHistory",     &SPSAParams::sing_history,     -100,   100},
    {"SingPlyCap",      &SPSAParams::sing_ply_cap,     -100,   100},
    {"DoubleGate",      &SPSAParams::double_gate,      -100,   100},
    {"HashNoCorr",      &SPSAParams::hash_no_corr,     -100,   100},
    {"CorrQuietOnly",   &SPSAParams::corr_quiet_only,  -100,   100},
    {"CorrQueen",       &SPSAParams::corr_queen,       -100,   100},
    {"CorrFour",        &SPSAParams::corr_four,        -100,   100},
    {"CorrMove",        &SPSAParams::corr_move,        -100,   100},
    {"Optimism",        &SPSAParams::optimism,         -100,   100},
    {"AspSquare",       &SPSAParams::asp_square,       -100,   100},
    {"AspNarrow",       &SPSAParams::asp_narrow,       -100,   100},
    {"AspThree",        &SPSAParams::asp_three,        -100,   100},
    {"RootDropFirst",   &SPSAParams::root_drop_first,  -100,   100},
    {"EvalStores",      &SPSAParams::eval_stores,      -100,   100},
    {"HashCutEarly",    &SPSAParams::hash_cut_early,   -100,   100},
    {"MisfitPly",       &SPSAParams::misfit_ply,       -100,   100},
    {"RfpInCheck",      &SPSAParams::rfp_in_check,     -100,   100},
    {"RfpHashMove",     &SPSAParams::rfp_hash_move,    -100,   100},
    {"NullHashGate",    &SPSAParams::null_hash_gate,   -100,   100},
    {"NullNoSing",      &SPSAParams::null_no_sing,     -100,   100},
    {"NullPv",          &SPSAParams::null_pv,          -100,   100},
    {"NullBetter",      &SPSAParams::null_better,      -100,   100},
    {"SmallPcSlope",    &SPSAParams::small_pc_slope,   -100,   100},
    {"PcAboveBeta",     &SPSAParams::pc_above_beta,    -100,   100},
    {"DoubleCorr",      &SPSAParams::double_corr,      -100,   100},
    {"McutDraw",        &SPSAParams::mcut_draw,        -100,   100},
    {"HashLabel",       &SPSAParams::hash_label,       -100,   100},
    {"PcFrom",          &SPSAParams::pc_from,          -100,   100},
    {"PcSlope",         &SPSAParams::pc_slope,         -100,   100},
    {"RfpGain",         &SPSAParams::rfp_gain,         -100,   100},
    {"RfpRaised",       &SPSAParams::rfp_raised,       -100,   100},
    {"RfpRecord",       &SPSAParams::rfp_record,       -100,   100},
    {"NullMen",         &SPSAParams::null_men,         -100,   100},
    {"SmallPcGap",      &SPSAParams::small_pc_gap,     -100,   100},
    {"MoveStores",      &SPSAParams::move_stores,      -100,   100},
    {"RazorSure",       &SPSAParams::razor_sure,       -100,   100},
    {"NegBoth",         &SPSAParams::neg_both,         -100,   100},
    {"LowExtTwo",       &SPSAParams::low_ext_two,      -100,   100},
    {"ShallowExt",      &SPSAParams::shallow_ext,      -100,   100},
    // The end of that block
    {"RfpNotImproving", &SPSAParams::rfp_not_improving,   0,   100},
    {"ProbcutMargin",   &SPSAParams::probcut_margin,     50,   400},
    {"NmpDepthDiv",     &SPSAParams::nmp_depth_div,     150,   800},
    {"NmpEvalDiv",      &SPSAParams::nmp_eval_div,       50,   600},
    {"DoubleExtMargin", &SPSAParams::dext_margin,         0,    64},
    {"QsSeeCoeff",      &SPSAParams::qs_see_coeff,        0,   200},
    // The block of ideas-engines, B
    {"LmrHashDeep",     &SPSAParams::lmr_hash_deep,    -100,   100},
    {"ParentGap",       &SPSAParams::parent_gap,       -100,   100},
    {"PvTwo",           &SPSAParams::pv_two,           -100,   100},
    {"RaiseLmr",        &SPSAParams::raise_lmr,        -100,   100},
    {"LookReply",       &SPSAParams::look_reply,       -100,   100},
    {"SkipSecond",      &SPSAParams::skip_second,      -100,   100},
    {"CutQuiet",        &SPSAParams::cut_quiet,        -100,   100},
    {"PairCutWorse",    &SPSAParams::pair_cut_worse,   -100,   100},
    {"PairCutTake",     &SPSAParams::pair_cut_take,    -100,   100},
    {"PairPvDeep",      &SPSAParams::pair_pv_deep,     -100,   100},
    {"PairCheckCut",    &SPSAParams::pair_check_cut,   -100,   100},
    {"LandsBad",        &SPSAParams::lands_bad,        -100,   100},
    {"HighEval",        &SPSAParams::high_eval,        -100,   100},
    {"RootEval",        &SPSAParams::root_eval,        -100,   100},
    {"Worsening",       &SPSAParams::worsening,        -100,   100},
    {"ContestSquare",   &SPSAParams::contest_square,   -100,   100},
    {"Outpost",         &SPSAParams::outpost,          -100,   100},
    {"QueenTrade",      &SPSAParams::queen_trade,      -100,   100},
    {"AllShrink",       &SPSAParams::all_shrink,       -100,   100},
    {"FullTrim",        &SPSAParams::full_trim,        -100,   100},
    {"FirstQuiet",      &SPSAParams::first_quiet,      -100,   100},
    {"FutSee",          &SPSAParams::fut_see,          -100,   100},
    {"SeeHistoryQuiet", &SPSAParams::see_history_quiet, -100,  100},
    {"SeeHistoryTake",  &SPSAParams::see_history_take, -100,   100},
    {"TakeSeeSquare",   &SPSAParams::take_see_square,  -100,   100},
    {"QuietSeeLine",    &SPSAParams::quiet_see_line,   -100,   100},
    {"FutRecapture",    &SPSAParams::fut_recapture,    -100,   100},
    {"PushThreat",      &SPSAParams::push_threat,      -100,   100},
    {"HitsHigher",      &SPSAParams::hits_higher,      -100,   100},
    {"WallPawn",        &SPSAParams::wall_pawn,        -100,   100},
    {"StructRefute",    &SPSAParams::struct_refute,    -100,   100},
    {"TriedCount",      &SPSAParams::tried_count,      -100,   100},
    {"TakeDefended",    &SPSAParams::take_defended,    -100,   100},
    {"SharedDecay",     &SPSAParams::shared_decay,     -100,   100},
    {"OffHashCut",      &SPSAParams::off_hash_cut,     -100,   100},
    {"ParentScore",     &SPSAParams::parent_score,     -100,   100},
    {"ChainReply",      &SPSAParams::chain_reply,      -100,   100},
    {"SquareVoices",    &SPSAParams::square_voices,    -100,   100},
    {"EvalTeachLow",    &SPSAParams::eval_teach_low,   -100,   100},
    {"UnderLast",       &SPSAParams::under_last,       -100,   100},
    {"NodeShare",       &SPSAParams::node_share,       -100,   100},
    {"MalusDepth",      &SPSAParams::malus_depth,      -100,   100},
    {"QsHashQuiet",     &SPSAParams::qs_hash_quiet,    -100,   100},
    {"LookBonus",       &SPSAParams::look_bonus,       -100,   100},
    {"SecondByDepth",   &SPSAParams::second_by_depth,  -100,   100},
    {"PvTakeFull",      &SPSAParams::pv_take_full,     -100,   100},
    {"PvLater",         &SPSAParams::pv_later,         -100,   100},
    {"PvJudge",         &SPSAParams::pv_judge,         -100,   100},
    {"LoserLmr",        &SPSAParams::loser_lmr,        -100,   100},
    {"NegLabel",        &SPSAParams::neg_label,        -100,   100},
    {"DitherLmr",       &SPSAParams::dither_lmr,       -100,   100},
    {"OldPvBack",       &SPSAParams::old_pv_back,      -100,   100},
    {"CutEarns",        &SPSAParams::cut_earns,        -100,   100},
    {"PassTeaches",     &SPSAParams::pass_teaches,     -100,   100},
    {"FirstRefuted",    &SPSAParams::first_refuted,    -100,   100},
    {"ManyPayLess",     &SPSAParams::many_pay_less,    -100,   100},
    {"HitsRing",        &SPSAParams::hits_ring,        -100,   100},
    {"PawnSooner",      &SPSAParams::pawn_sooner,      -100,   100},
    {"VictimMore",      &SPSAParams::victim_more,      -100,   100},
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
    {"KeepSing",        &SPSAParams::keep_sing,        -100,   100},
    {"KeepNull",        &SPSAParams::keep_null,        -100,   100},
    {"KeepProb",        &SPSAParams::keep_prob,        -100,   100},
    {"KeepLook",        &SPSAParams::keep_look,        -100,   100},
    {"KeepSecond",      &SPSAParams::keep_second,      -100,   100},
    {"KeepDeep",        &SPSAParams::keep_deep,        -100,   100},
    {"KeepFar",         &SPSAParams::keep_far,         -100,   100},
    {"ResearchLabel",   &SPSAParams::research_label,   -100,   100},
    {"SoftLabel",       &SPSAParams::soft_label,       -100,   100},
    {"DoubleQuiet",     &SPSAParams::double_quiet,     -100,   100},
    {"RecapNull",       &SPSAParams::recap_null,       -100,   100},
    {"LookMcut",        &SPSAParams::look_mcut,        -100,   100},
    {"LookPrune",       &SPSAParams::look_prune,       -100,   100},
    {"TrialRfp",        &SPSAParams::trial_rfp,        -100,   100},
    {"KoCountTilt",     &SPSAParams::ko_count_tilt,    -100,   100},
    {"KoChildUnrest",   &SPSAParams::ko_child_unrest,  -100,   100},
    {"KoDoubtRfp",      &SPSAParams::ko_doubt_rfp,     -100,   100},
    {"KoSingLower",     &SPSAParams::ko_sing_lower,    -100,   100},
    {"KoRfpUnseen",     &SPSAParams::ko_rfp_unseen,    -100,   100},
    {"KoRfpLastCut",    &SPSAParams::ko_rfp_last_cut,  -100,   100},
    {"KoLookTeaches",   &SPSAParams::ko_look_teaches,  -100,   100},
    {"KoWorstQuiets",   &SPSAParams::ko_worst_quiets,  -100,   100},
    {"KoSoftCut",       &SPSAParams::ko_soft_cut,      -100,   100},
    {"KoPvHashPly",     &SPSAParams::ko_pv_hash_ply,   -100,   100},
    {"KoOwnForce",      &SPSAParams::ko_own_force,     -100,   100},
    {"KoClearCut",      &SPSAParams::ko_clear_cut,     -100,   100},
    {"KoTakeBar",       &SPSAParams::ko_take_bar,      -100,   100},
    {"KoNullCuts",      &SPSAParams::ko_null_cuts,     -100,   100},
    {"KoHashTeaches",   &SPSAParams::ko_hash_teaches,  -100,   100},
    {"KoRecordGain",    &SPSAParams::ko_record_gain,   -100,   100},
    {"KoSeeNoPlace",    &SPSAParams::ko_see_no_place,  -100,   100},
    {"KoHashAge",       &SPSAParams::ko_hash_age,      -100,   100},
    {"OwnDeep",         &SPSAParams::own_deep,         -100,   100},
    {"OwnFew",          &SPSAParams::own_few,          -100,   100},
    {"HashTeachDeep",   &SPSAParams::hash_teach_deep,  -100,   100},
    {"FarDeep",         &SPSAParams::far_deep,         -100,   100},
    {"AgeNone",         &SPSAParams::age_none,         -100,   100},
    {"KeepOld",         &SPSAParams::keep_old,         -100,   100},
    {"IirNotAll",       &SPSAParams::iir_not_all,      -100,   100},
    {"LessonSlow",      &SPSAParams::lesson_slow,      -100,   100},
    {"LessonLong",      &SPSAParams::lesson_long,      -100,   100},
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
