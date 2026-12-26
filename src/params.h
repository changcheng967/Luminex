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

// The night to 12-27, numbers that had stood in the code
inline int LOW_DRAW = 2;                // a node that failed low is drawn toward alpha as if it were so much deeper, plies
inline int SINGULAR_LESS = 1;           // the singular test has half of the depth less so many, plies
inline int KEEP_SING = 0;               // a hash answer to a singular test may be so many short, plies
inline int KEEP_DEEP_FROM = 99;         // from this depth on a hash answer has to be a ply deeper
inline int KEEP_DEEP_TWO = 99;          // and from this one on two plies
inline int COMING_DRAW = 0;             // on at 50 and above: a node that can repeat at once is worth a draw at least
// Older rules that go where the number is 50 and above: the quiet checks of the captures search, the extension of a
// check that wins material, the ply for the other moves of a singular node, the tighter margin of an ending, the half
// way of standing pat, the extension of a long line of checks, the order by known evals, the extension of a recapture
inline int KO_QS_CHECKS = 0, KO_CHECK_EXT = 0, KO_SING_NODE = 0, KO_ENDING = 0;
inline int KO_STAND_HALF = 0, KO_FORCING = 0, KO_HASH_ORDER = 0, KO_RECAPTURE = 0;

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
inline int LATE_COUNT_NEAR = 125;       // the part of that number that counts at depths 1 and 2, percent
inline int LATE_COUNT_DEEP = 75;        // and from depth 3 on, percent
inline int LATE_COUNT_ALL = 0;          // more of it at an expected all node, percent
inline int LATE_COUNT_UNSEEN = 0;       // more of it at a position without a hash entry, percent
inline int LATE_COUNT_FAR = 0;          // the most that it grows far from the root and shrinks near it, percent

// Pruning a quiet move by its log odds, by futility and by exchange
inline constexpr int QUIET_ODDS_FLOOR = 1000;     // how far below 0 they may lie at depth 0, thousandths of a unit
inline constexpr int QUIET_ODDS_FLOOR_PLY = 1000; // more of it for each ply of depth, thousandths of a unit
inline constexpr int QUIET_ODDS = 166;            // weight of them in the depth it is judged at, percent
inline constexpr int QUIET_ODDS_OFFSET = 3500;    // added to that, points of the tables
inline int QUIET_ODDS_PLY = 3399;       // the points that move that depth by a ply
inline constexpr int QUIET_ODDS_CURVE = 6;        // more of them, times the depth's distances from 8 and from 9
inline constexpr int QUIET_ODDS_DEPTH_MAX = 16;   // they grow no further from this depth on, plies
inline int QUIET_FUT_DEPTH = 12;        // futility acts below this depth, plies
inline constexpr int QUIET_FUT_BASE = 119;        // futility's margin at depth 0, centipawns
inline constexpr int QUIET_FUT_PLY = 88;          // more of it for each ply, centipawns
inline constexpr int QUIET_FUT_ABOVE = 67;        // more of it where the eval beats alpha, centipawns
inline constexpr int QUIET_FUT_SHORT = 30;        // how far below alpha the two must stay together, centipawns
inline int QUIET_EXCHANGE_PV = 160;     // what it may lose by exchange, tenths of a centipawn a squared ply
inline int QUIET_EXCHANGE_ALL = 240;    // that at an expected all node
inline int QUIET_EXCHANGE_CUT = 96;     // and at an expected cut node

// Pruning a capture by futility, and a capture or a quiet check by exchange
inline constexpr int CAPTURE_FUT_DEPTH = 8;       // futility acts below this depth, plies
inline constexpr int CAPTURE_FUT_BASE = 183;      // futility's margin at depth 0, centipawns
inline constexpr int CAPTURE_FUT_PLY = 186;       // more of it for each ply, centipawns
inline constexpr int CAPTURE_FUT_HIST = 60;       // more of it for 1024 points of capture history, centipawns
inline constexpr int CAPTURE_FUT_VICTIM[6] = {163, 610, 645, 997, 1983, 0};   // and for the victim, centipawns of eval
inline constexpr int CAPTURE_EXCHANGE = 79;       // what it may lose by exchange, centipawns a ply of depth
inline int CHECK_EXCHANGE = 79;         // that of a quiet check
inline int CAPTURE_EXCHANGE_ALL = 79;   // that of a capture at an expected all node
inline int CAPTURE_EXCHANGE_CUT = 79;   // and at an expected cut node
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
inline int LMR_CUTOFFS_ALL = 368;       // added there too at an all node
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
inline constexpr int LMR_ALL_NODE = 268;          // an all node adds the sum times this over the divisor that follows
inline constexpr int LMR_ALL_PLY = 256;           // that divisor for each ply of depth
inline constexpr int LMR_ALL_OFFSET = 286;        // and what is added to it
inline constexpr int LMR_DEEPER = 2;              // the most a move is searched deeper, plies
inline constexpr int LMR_FIRST = 5114;            // the sum above which a non-PV node's first move loses a ply
inline constexpr int LMR_FIRST_SECOND = 195;      // how much further up it loses a second one
inline constexpr int LMR_FIRST_NO_HASH = 1244;    // added to that sum without a hash move

// The search again after a reduced move beat alpha
inline constexpr int RESEARCH_DEEPER = 45;        // a ply deeper from this far above the best, centipawns
inline int RESEARCH_SHALLOWER = 7;      // a ply shallower up to this far above it, centipawns

// A PV node after a move raised alpha
inline constexpr int RAISED_PLIES = 2;            // what its other moves lose, plies
inline constexpr int RAISED_MIN_DEPTH = 4;        // from this depth on, plies
inline constexpr int RAISED_MAX_DEPTH = 12;       // and below this one, plies

// How the histories learn from a cutoff. The base of the bonus and of the penalty, before each table's own weight
inline constexpr int BONUS_PLY = 133;             // bonus for each ply of depth, points
inline constexpr int BONUS_OFFSET = 85;           // taken off it, points
inline constexpr int BONUS_MAX = 1379;            // the most the two give, points
inline constexpr int BONUS_HASH_MOVE = 378;       // added when the hash move cut, points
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
inline int PENALTY_MAIN = 277;          // main history, percent of the penalty
inline constexpr int PENALTY_FADE = 90;           // what each failed quiet move keeps of the last one's, percent
inline constexpr int PENALTY_ONE_PLY = 145;       // one-ply reply table, thousandths of the main history's
inline int PENALTY_TWO_PLY = 98;        // two-ply reply table, thousandths of the main history's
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
inline int HELD_PLY_MAX = 431;          // the most that gives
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
// How far an entry of each table moves for a whole error, thousandths of a unit: main, the replies one, two, three and
// four plies back, pawns, our own pieces, low-ply
inline constexpr int LESSON_RATE[8] = {25, 110, 80, 80, 50, 70, 70, 70};
inline int LESSON_PACE = 100;           // weight of every lesson of theirs, percent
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
// In check, where qsearch orders its evasions, the main history and beside it
inline constexpr int EVASION_ONE_PLY = 209;       // weight of the one-ply reply table, percent
inline constexpr int EVASION_TWO_PLY = 209;       // weight of the two-ply reply table, percent

// The correction history (search.cpp explains it above teach_correction)
inline constexpr int CORRECTION_TABLE_MAX = 64;   // the most one of its six tables adds to an eval, centipawns
inline constexpr int CORRECTION_LESSON_MAX = 200; // the most of a miss that a lesson takes, centipawns
inline constexpr int CORRECTION_NEW = 350;        // the variance of an entry never taught, square centipawns
inline int CORRECTION_NOISE_CUT = 825;  // the variance of what a cut says, square centipawns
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
    // Singular extension margin: sBeta = min(tt_value, beta) - depth * _singular_margin / 320
    int _singular_margin = 255;

    static constexpr int COUNT = 6;  // fields read from spsa_params.txt

    // -----------------------------------------------------------------------------------------------------------------
    // THE BLOCK OF own-tables (tests only, never merged as it is)
    // -----------------------------------------------------------------------------------------------------------------
    // Each is one design of our own, off at 0, and with all of them at 0 the search is the one without this block. On at
    // 50 and above, and where a line says "or" the other way round at -50 and below (own_side). search.cpp explains each
    // one where it acts, by its name
    //
    // Borrowed parts go, or give way to something of ours. The table for the first plies is out. Evasions come in the
    // order of the log odds. Quiet checks in the captures search have to stand above the usual log odds of such checks.
    // Where a quiet move leaves us by the static eval of its child decides in place of the hindsight rule. One law by the
    // depth of the hash entry gives a singular move its plies. The last one sets all five at once
    int low_ply_out = 0, evasion_odds = 0, qs_check_odds = 0, stand_for = 0, sing_law = 0, own_parts = 0;
    // Effort. A hash entry keeps the size of the search behind it. The entry with the smallest one is overwritten. A move
    // whose last search was dear for its depth is reduced less, or more
    int effort_keep = 0, effort_lmr = 0;
    // What a move costs, learned by its piece and the square it enters. At expected cut nodes cheap quiet moves come
    // first, or dear ones. Dear moves are reduced more, or less. Cheap captures come first at expected cut nodes, or dear
    // ones. The quiet moves end once the tries have cost so many nodes, not after so many moves
    int cost_order = 0, cost_lmr = 0, cost_takes = 0, budget_count = 0;
    // Small tables of log odds that speak for a quiet move beside the big ones. By the square it enters, and by the one it
    // leaves, which learn five times as fast. By what it has to do with the piece that the opponent has just moved, and
    // with the one that we moved last. By our most valuable piece in danger and the move
    int focus_to = 0, focus_from = 0, answer_class = 0, plan_class = 0, threat_square = 0;
    // The builder's own additions. A quiet move that loses by exchange is found out when its turn comes and goes back, or
    // only at expected cut nodes. A move that its child's hash entry answered teaches a quarter, or double. A move refuted
    // by the capture of another piece teaches half, or half as much more. A leaf that tried nothing takes no place in the
    // hash table
    int loser_later = 0, old_news = 0, blame_less = 0, tiny_out = 0;
    // Five more small tables beside the voices: the replies told apart by blocks of four squares, the moves below each move
    // of the root, what a move shares with the hash move, and whether it opens or closes a line of our own pieces. And the
    // captures that take what attacks our most valuable piece in danger come earlier
    int coarse_reply = 0, root_branch = 0, kin_class = 0, line_class = 0, save_take = 0;
    // More that a hash entry can say. It keeps the last bound of the other side too. It counts how often its move has held,
    // and the others are reduced more beside such a move, or less. An entry that was asked for stays longer. A singular
    // move gains a ply less where the node is dear for its depth and a ply more where it is cheap, or the other way round
    int two_bounds = 0, held_move = 0, asked_keep = 0, effort_ext = 0;
    // The lesson of the static eval counts a change against the usual size of such changes lately. Quiet evasions in the
    // captures search teach the tables
    int eval_unit = 0, evasion_teach = 0;
    // Each voice counts by a weight that is learned for the label and the depth of the node. A failure that was dear to prove
    // teaches less, or more. Beside moves that were dear so far the others are reduced less, or more. Captures come earlier
    // on squares where captures work now. A result takes the place of the same position's old one only if its search was
    // not far smaller
    int voice_weights = 0, hard_lesson = 0, hard_node = 0, focus_take = 0, effort_store = 0;
    // A quiet move that beats alpha where the hash entry had said that none does teaches double, or half. A capture is
    // ordered by what its own last search said, from depth 3 on. The captures search tries cheap captures first, or dear
    // ones. The move that we wanted to play two plies before and did not has a chance of its own, and so has a move to a
    // square where the opponent's quiet moves work
    int mind_change = 0, take_memory = 0, qs_cost = 0, plan_move = 0, their_best = 0;
    // More of ours in the place of borrowed parts. The reductions stop reading the three older histories. A check comes
    // earlier by what the tables have learned of checks. What a move is worth that enters or leaves the attack of a lesser
    // piece is learned, not fixed. Or LoserLater alone looks after the moves that enter one. A quiet move that loses by
    // exchange is reduced more, or less. Or more at expected cut nodes and less at expected all nodes, or the other way
    int hist_out = 0, check_for = 0, lesser_for = 0, loser_for = 0, gift_lmr = 0, gift_label = 0;
    // Borrowed rules that nobody has asked yet. After a move raised alpha at a PV node the others lose plies by how far it
    // rose, not two always. The cuts at the child's ply give way to the nodes that the moves so far took. The small
    // ProbCut goes. The lesson for the opponent's move that held goes. The second search always has the full depth
    int raise_size = 0, cutoffs_for = 0, small_pc_out = 0, held_out = 0, second_out = 0;
    // Neighbours know. The last two moves speak together, by blocks of four squares. Where the last exchange test of a
    // piece on a square was lost, a quiet move of it there comes later while the square is attacked. The captures search
    // ends when its captures have cost so many nodes, not after two of them. A quiet move is reduced more the further the
    // last ones of the same piece fell short, or less. A node that has failed low several times in a row is reduced more,
    // or less
    int both_last = 0, loss_memory = 0, qs_budget = 0, piece_gap = 0, held_low = 0;
    // One scale for all moves. The chance of a capture is learned as that of a quiet move is, by what it trades, whether it
    // loses by exchange, how far the eval and the victim reach beyond alpha, and its square. A capture comes before the
    // quiet moves where its chance reaches the one that the first quiet move of such a node usually has, or only losing
    // captures may gain by that and none falls back. A losing capture comes when no quiet move left has a better chance.
    // Or all of them do by one chance for the label and the depth. And all captures come in the order of their chances
    int take_worth = 0, take_turn = 0, quiet_tail = 0, take_for = 0;
    // The pace at which the tables of the quiet moves learn (set_pace explains each one): of the tables that look far back,
    // of the entries with many lessons, of what the search says against what the static eval says, of moves that beat
    // alpha, of deep lessons, of entries that are pushed the same way again, of entries that this search has not touched
    // yet, of the count that says how sure an entry is, and of the node's small tables
    int pace_far = 0, pace_mature = 0, pace_source = 0, pace_finds = 0, pace_deep = 0, pace_sign = 0, pace_old = 0,
        pace_sure = 0, pace_node = 0;
    // A quiet move hears whether the piece that refuted it last still stands there. The move that refuted the opponent's last
    // one before has a chance of its own. Captures learn from what they changed in the static eval. Where the tables think
    // little of the quiet hash move the others are reduced less, or more, and the late move count is longer, or shorter
    int reason_gone = 0, last_reply = 0, take_eval = 0, table_doubt = 0, table_count = 0;
    // More that is known of a move. The best move before the present one stays in the hash entry and has a chance of its own.
    // A quiet move hears how far the eval and its own last change of the eval reach beyond alpha together. Each voice counts
    // by a weight that is learned for the lessons its entry has had. A value close to alpha teaches less than a whole find
    // or failure. And the capture that cut off the last node of a ply comes first
    int former_best = 0, reach_for = 0, voice_sure = 0, near_miss = 0, sister_take = 0;
    // A move may lose twice as much by exchange beside the enemy king. A capture with too small a learned chance is dropped
    int gift_king = 0, take_drop = 0;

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
    int queens_rfp = -9, queens_pc = 83;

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
    // The block of own-tables
    {"LowPlyOut",       &SPSAParams::low_ply_out,      -100,   100},
    {"EvasionOdds",     &SPSAParams::evasion_odds,     -100,   100},
    {"QsCheckOdds",     &SPSAParams::qs_check_odds,    -100,   100},
    {"StandFor",        &SPSAParams::stand_for,        -100,   100},
    {"SingLaw",         &SPSAParams::sing_law,         -100,   100},
    {"OwnParts",        &SPSAParams::own_parts,        -100,   100},
    {"EffortKeep",      &SPSAParams::effort_keep,      -100,   100},
    {"EffortLmr",       &SPSAParams::effort_lmr,       -100,   100},
    {"CostOrder",       &SPSAParams::cost_order,       -100,   100},
    {"CostLmr",         &SPSAParams::cost_lmr,         -100,   100},
    {"CostTakes",       &SPSAParams::cost_takes,       -100,   100},
    {"BudgetCount",     &SPSAParams::budget_count,     -100,   100},
    {"FocusTo",         &SPSAParams::focus_to,         -100,   100},
    {"FocusFrom",       &SPSAParams::focus_from,       -100,   100},
    {"AnswerClass",     &SPSAParams::answer_class,     -100,   100},
    {"PlanClass",       &SPSAParams::plan_class,       -100,   100},
    {"ThreatSquare",    &SPSAParams::threat_square,    -100,   100},
    {"LoserLater",      &SPSAParams::loser_later,      -100,   100},
    {"OldNews",         &SPSAParams::old_news,         -100,   100},
    {"BlameLess",       &SPSAParams::blame_less,       -100,   100},
    {"TinyOut",         &SPSAParams::tiny_out,         -100,   100},
    {"CoarseReply",     &SPSAParams::coarse_reply,     -100,   100},
    {"RootBranch",      &SPSAParams::root_branch,      -100,   100},
    {"KinClass",        &SPSAParams::kin_class,        -100,   100},
    {"LineClass",       &SPSAParams::line_class,       -100,   100},
    {"SaveTake",        &SPSAParams::save_take,        -100,   100},
    {"TwoBounds",       &SPSAParams::two_bounds,       -100,   100},
    {"HeldMove",        &SPSAParams::held_move,        -100,   100},
    {"AskedKeep",       &SPSAParams::asked_keep,       -100,   100},
    {"EffortExt",       &SPSAParams::effort_ext,       -100,   100},
    {"EvalUnit",        &SPSAParams::eval_unit,        -100,   100},
    {"EvasionTeach",    &SPSAParams::evasion_teach,    -100,   100},
    {"VoiceWeights",    &SPSAParams::voice_weights,    -100,   100},
    {"HardLesson",      &SPSAParams::hard_lesson,      -100,   100},
    {"HardNode",        &SPSAParams::hard_node,        -100,   100},
    {"FocusTake",       &SPSAParams::focus_take,       -100,   100},
    {"EffortStore",     &SPSAParams::effort_store,     -100,   100},
    {"MindChange",      &SPSAParams::mind_change,      -100,   100},
    {"TakeMemory",      &SPSAParams::take_memory,      -100,   100},
    {"QsCost",          &SPSAParams::qs_cost,          -100,   100},
    {"PlanMove",        &SPSAParams::plan_move,        -100,   100},
    {"TheirBest",       &SPSAParams::their_best,       -100,   100},
    {"HistOut",         &SPSAParams::hist_out,         -100,   100},
    {"CheckFor",        &SPSAParams::check_for,        -100,   100},
    {"LesserFor",       &SPSAParams::lesser_for,       -100,   100},
    {"LoserFor",        &SPSAParams::loser_for,        -100,   100},
    {"GiftLmr",         &SPSAParams::gift_lmr,         -100,   100},
    {"GiftLabel",       &SPSAParams::gift_label,       -100,   100},
    {"RaiseSize",       &SPSAParams::raise_size,       -100,   100},
    {"CutoffsFor",      &SPSAParams::cutoffs_for,      -100,   100},
    {"SmallPcOut",      &SPSAParams::small_pc_out,     -100,   100},
    {"HeldOut",         &SPSAParams::held_out,         -100,   100},
    {"SecondOut",       &SPSAParams::second_out,       -100,   100},
    {"BothLast",        &SPSAParams::both_last,        -100,   100},
    {"LossMemory",      &SPSAParams::loss_memory,      -100,   100},
    {"QsBudget",        &SPSAParams::qs_budget,        -100,   100},
    {"PieceGap",        &SPSAParams::piece_gap,        -100,   100},
    {"HeldLow",         &SPSAParams::held_low,         -100,   100},
    {"TakeWorth",       &SPSAParams::take_worth,       -100,   100},
    {"TakeTurn",        &SPSAParams::take_turn,        -100,   100},
    {"QuietTail",       &SPSAParams::quiet_tail,       -100,   100},
    {"TakeFor",         &SPSAParams::take_for,         -100,   100},
    {"PaceFar",         &SPSAParams::pace_far,         -100,   100},
    {"PaceMature",      &SPSAParams::pace_mature,      -100,   100},
    {"PaceSource",      &SPSAParams::pace_source,      -100,   100},
    {"PaceFinds",       &SPSAParams::pace_finds,       -100,   100},
    {"PaceDeep",        &SPSAParams::pace_deep,        -100,   100},
    {"PaceSign",        &SPSAParams::pace_sign,        -100,   100},
    {"PaceOld",         &SPSAParams::pace_old,         -100,   100},
    {"PaceSure",        &SPSAParams::pace_sure,        -100,   100},
    {"PaceNode",        &SPSAParams::pace_node,        -100,   100},
    {"ReasonGone",      &SPSAParams::reason_gone,      -100,   100},
    {"LastReply",       &SPSAParams::last_reply,       -100,   100},
    {"TakeEval",        &SPSAParams::take_eval,        -100,   100},
    {"TableDoubt",      &SPSAParams::table_doubt,      -100,   100},
    {"TableCount",      &SPSAParams::table_count,      -100,   100},
    {"FormerBest",      &SPSAParams::former_best,      -100,   100},
    {"ReachFor",        &SPSAParams::reach_for,        -100,   100},
    {"VoiceSure",       &SPSAParams::voice_sure,       -100,   100},
    {"NearMiss",        &SPSAParams::near_miss,        -100,   100},
    {"SisterTake",      &SPSAParams::sister_take,      -100,   100},
    {"GiftKing",        &SPSAParams::gift_king,        -100,   100},
    {"TakeDrop",        &SPSAParams::take_drop,        -100,   100},
    // Main's own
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
};

// What a switch of ideas-own says: on, and 1 for on, -1 for the other way round, 0 for off
constexpr bool own_on(int option) { return option >= 50; }
constexpr int own_side(int option) { return option >= 50 ? 1 : option <= -50 ? -1 : 0; }

// Whether a part of own-tables stands in for a borrowed one: by its own switch, or by OwnParts with the four others
inline bool own_part(int SPSAParams::* part) {
    const SPSAParams& sp = SPSAParams::get();
    return own_on(sp.*part) || own_on(sp.own_parts);
}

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
