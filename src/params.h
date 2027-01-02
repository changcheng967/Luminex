#pragma once

#include "types.h"

#include <string>

namespace luminex {

// =====================================================================================================================
// The move loop's constants
// =====================================================================================================================

// What the move loop and the history tables run on, one constant a line, grouped by rule. Evals and exchanges are in
// centipawns, histories in points (at most 16368 either way), the tables that order and prune the quiet moves in log
// odds, and reductions in 1024ths of a ply. A node is on the PV when it is a PV node or its hash entry came from one.
// search.cpp explains each rule where it acts.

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

// Pruning a quiet move by futility, at a depth that its log odds move, and by what its chance can bear in an exchange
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
inline constexpr int QUIET_LOSS = 110;            // what it may lose for each unit its chance stands over a bar, centipawns
inline constexpr int QUIET_LOSS_BAR_ALL = 400;    // how far that bar lies below 0 at depth 0, hundredths of a unit
inline constexpr int QUIET_LOSS_BAR_CUT = 175;    // that at an expected cut node
inline constexpr int QUIET_LOSS_BAR_PV = 215;     // and at a PV node
inline constexpr int QUIET_LOSS_BAR_PLY = 44;     // more of it for each ply of depth, hundredths of a unit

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
inline constexpr int LMR_VICTIM[6] = {166, 622, 657, 1016, 2021, 0};   // taken off for the piece a capture takes
inline constexpr int LMR_ALPHA_GAP = 984;         // added for each centipawn the eval lies below alpha, hundredths
inline constexpr int LMR_GAP_MIN = -50, LMR_GAP_MAX = 75;   // that gap counts between these, centipawns
inline constexpr int LMR_ALL_NODE = 268;          // an all node adds the sum times this over the divisor that follows
inline constexpr int LMR_ALL_PLY = 256;           // that divisor for each ply of depth
inline constexpr int LMR_ALL_OFFSET = 286;        // and what is added to it
inline constexpr int LMR_DEEPER = 2;              // the most a move is searched deeper, plies
inline constexpr int LMR_FIRST = 5114;            // the sum above which a non-PV node's first move loses a ply
inline constexpr int LMR_FIRST_SECOND = 195;      // how much further up it loses a second one
inline constexpr int LMR_FIRST_NO_HASH = 1244;    // added to that sum without a hash move
// Once the last iteration's score lies this far from 0 or farther the game is decided, and the sum adds no plies any more.
// With twelve men or more the better side wins 99 of 100 such games by our own win model (search.cpp)
inline constexpr int DECIDED_GAME = 1000;         // centipawns

// The search again after a reduced move beat alpha
inline constexpr int RESEARCH_DEEPER = 45;        // a ply deeper from this far above the best, centipawns
inline constexpr int RESEARCH_SHALLOWER = 7;      // a ply shallower up to this far above it, centipawns

// The singular test at a PV node
inline constexpr int SINGULAR_PV_DEPTH = 12;      // from this depth on, plies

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
inline constexpr int HELD_CAPTURE = 1300;         // capture history when that move was a capture, points

// The tables that order and prune the quiet moves: what they hold and how they learn, all by one rule (search.cpp explains
// it above teach_voices)
inline constexpr int ODDS = 7040;                 // points of an entry for one unit of the log odds
inline constexpr int ODDS_LIMIT = 4545;           // no entry goes further than this from 0, thousandths of a unit
// How far an entry of each table moves for a whole error, thousandths of a unit: main, the replies one, two, three and
// four plies back, pawns, our own pieces, low-ply
inline constexpr int LESSON_RATE[8] = {25, 110, 80, 80, 50, 70, 70, 70};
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
inline constexpr int CORRECTION_NOISE_CUT = 825;  // the variance of what a cut says, square centipawns
inline constexpr int CORRECTION_NOISE_LOW = 850;  // of what a node that failed low says
inline constexpr int CORRECTION_NOISE_TAKE = 12000; // of what a cut by a capture says
inline constexpr int CORRECTION_DRIFT = 5;        // what a lesson adds to an entry's variance, 16ths of a square centipawn
inline constexpr int CORRECTION_LEAK = 150;       // what an entry gives back of its value beside a lesson's miss, percent

} // namespace luminex

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants. Each field is also a UCI spin option (see
// uci.cpp), so OpenBench SPSA can tune it directly.
struct SPSAParams {
    // Null-move pruning reduction base: R = nmp_base + the depth and eval terms below
    int nmp_base         = 7;
    // Razoring: prune if eval + razor_base + depth^2 * razor_coeff < alpha
    int razor_base       = 285;
    int razor_coeff      = 57;
    // Reverse futility (static null move): prune if eval - rev_fut_coeff * depth >= beta
    int rev_fut_coeff    = 69;
    // Aspiration window initial half-size
    int aspiration_delta = 20;
    // Singular extension margin: sBeta = min(tt_value, beta) - depth * _singular_margin / 320
    int _singular_margin = 255;
    // Reverse futility: extra margin where the eval has not risen since our last move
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
    // With both queens on the board: reverse futility's margin and ProbCut's, in centipawns (negative: tighter,
    // positive: a higher bar)
    int queens_rfp = -9, queens_pc = 83;
    // The scale lab: today's constants as options, to ask at which node count each rule pays
    int lmr_offset = 47, lmr_deep = 0, rank_pct = 100, lmr_cut = 2712, lmr_all = 268, lmr_first = 5114, lmr_on_pv = 1968, lmr_deeper = 2;
    int late_pct = 100, fut_pct = 100, quiet_odds = 166, loss_bar = 0, cap_exchange = 79, cap_fut = 183;
    int rfp_max = 11, prob_less = 5, sing_min = 7, sing_less = 3, sing_triple = 3, iir_min = 4;
    int hind_reduced = 3, hind_sum = 195, check_see = 123, recapture = 1, pv_ply = 1, raised_max = 12, corr_pct = 100, trust_from = 9;
    int root_pct = 100, root_gap = 100, root_streak = 3, repeat_high = 0;
    // From depth root_skip_from on an iteration that leaves its window above (root_skip) or below it (root_skip_low) ends
    // there, never two in a row, and the next one asks a ply deeper
    int root_skip = 0, root_skip_low = 0, root_skip_from = 13;
    // Null moves from this ply on alone, the depth from which their cut is verified, how much less a move is reduced for
    // each ply that its node lies nearer to the root than the fourth, and the depth from which PV nodes are tested too
    int null_from = 0, null_verify = 14, near_less = 0, sing_pv = 12;
    // Or PV nodes near the root alone: whose depth is at most so many plies below the iteration's (sing_pv_top, 0 for none) and
    // which lie at most so many plies from the root (sing_pv_ply). The most plies their hash move gains, and their margin in
    // percent of the others'
    int sing_pv_top = 0, sing_pv_ply = 99, sing_pv_ext = 1, sing_pv_margin = 100;
    // What a PV node's test may do beside that, as elsewhere: a ply for the node's other moves too, and the cut and the plies off
    // where the hash move is not singular. And what a PV node may lack for it: it opens its window also for a move whose scout
    // reached beta, at the root as well (open_root), and its hash move gets a ply where it would end in the captures search
    // though its entry was deeper than that
    int sing_pv_all = 0, sing_pv_cut = 0, open_at_beta = 0, open_root = 0, hash_tail = 0;
    // The hash move of a PV node keeps the depth of its last search where this one would be shallower, up to so many plies, so
    // what an earlier iteration found further down the line is not given up again (line_keeps). Ours
    int line_keeps = 0;
    // Two rules that came from other engines, to learn what they are worth: a mate counts at any depth of its hash entry, and
    // the first quiet move that futility drops ends the list. And two more: ProbCut asks the captures search first, and the
    // table of the quiet moves by the pawn structure
    int sure_mate = 1, list_ends = 1, prob_look = 1, pawn_table = 1;
    // In place of the end of the list: futility for the whole list at once. What it would drop at the next rank leaves the
    // list by its log odds, before the first pick that pruning allows, and takes no place among the moves met (bar_first).
    // The bound of what went counts at once, or only after the last quiet move (bar_late)
    int bar_first = 0, bar_late = 0;
    // Three for nodes with much depth left, ours. The best rival that a singular test found where it is no cut and not singular
    // is the first quiet move after the captures (test_second) and loses so many 1024ths of a ply less (test_less). From
    // this depth on the order of the quiet moves asks the network for every child's eval that no table holds (fresh_from)
    int test_second = 0, test_less = 0, fresh_from = 99;
    // What the engine without these rules has in their place, so that a lab can stand on it: futility's margin at depth 0, and
    // no depth more for the lesson of a cutoff that the eval did not foresee. And the network's value in thousandths
    int fut_base = 119, learn_more = 1, eval_scale = 1000;
    // Small rules of the search that can be left out, to learn whether they still earn their place: the extension of a run of
    // checks, the plies that the low-ply table speaks at, reverse futility's margin in an ending, the quiet checks of the
    // captures search, the lesson six plies back, the deepest nodes that razoring acts at, and the ply less that a pass is
    // reduced where few pieces are left
    int forcing = 1, low_plies = 3, rfp_ending = 30, qs_checks = 1, reply_six = 1, razor_max = 4, null_few = 1;
    // The rivals: a root move that led one of the last rival_age iterations stands right behind the best one (rival_first), is
    // reduced by so much less (rival_less) and asked whether it comes within so many centipawns (rival_margin)
    int rival_first = 0, rival_age = 99, rival_less = 0, rival_margin = 0;
    // Whether a first root move that falls out of the window is searched again at once, before the others are asked against
    // the old bound (1), and with the window's upper end left where it was (2)
    int root_first = 0;
    // How far four depth limits grow with the iteration's depth, in percent (grown): the depth from which a hash answer has to
    // be a ply deeper, the deepest nodes that reverse futility acts at, the depth from which PV nodes are tested for a singular
    // move, and the depth below which a raised alpha takes plies off
    int grow_trust = 0, grow_rfp = 0, grow_sing = 0, grow_raised = 0;
    // The internal reduction: whether expected all nodes take it (iir_all) and PV nodes (iir_pv), whether only a position
    // that the hash table has never seen does (iir_unseen), and whether it comes after the null move (iir_late). The hindsight
    // ply is taken off where the parent was reduced by so many plies (hind_prior)
    int iir_all = 1, iir_pv = 0, iir_unseen = 0, iir_late = 0, hind_prior = 0;
    // A position that was once on the PV keeps that flag in its hash entry, and a node that fails low takes its parent's
    // (flag_keep, known from Stockfish). No reverse futility there (flag_rfp), and the singular test's margin there in percent
    int flag_keep = 0, flag_rfp = 0, flag_sing = 100;
    // A side that can repeat a position now has the draw at least (coming_draw), and from this depth on a node ends by what
    // the hash table knows of its children (etc_from)
    int coming_draw = 0, etc_from = 99;
    // The alpha gap of the reduction is measured from the hash value
    int gap_hash = 0;
    // Which hash answers end a node, beside their depth, as in Stockfish: up to depth hash_type only one that the node's label
    // expects, above beta only an entry a ply deeper (hash_above), and from depth hash_agree on only where the entry after the
    // hash move lies on the same side of beta
    int hash_type = 0, hash_above = 0, hash_agree = 99;
    // The static eval as a second witness of a hash answer, ours: the depth from which an answer has to be a ply deeper where
    // the eval says the same (trust_agree) and where it says the opposite (trust_against), 0 for trust_from
    int trust_agree = 0, trust_against = 0;
    // On the best line of the last finished iteration no ply goes for want of a hash move, and a PV node there prunes no quiet
    // move (known from Stockfish)
    int follow_pv = 0;
    // Two more tables of the correction, by the other side's last move with the own one two and four plies back, as in
    // Stockfish. They learn by our rule, and this is how unsure a new entry is, in square centipawns (0: no such tables)
    int corr_pairs = 0;
    // Two more by what stands on the nine squares around the last move and around the own one before it. Ours for chess, after
    // KataGo's correction of subtree values by the shape around a move. How unsure a new entry is, as above (0: no such tables)
    int corr_local = 0;
    // How its shapes are made (local_keys in search.cpp): the square itself is told too (local_place), the men that bear on
    // the square and those attacked from it stand in the place of the nine squares (local_links), the own move's shape is in
    // (local_own). One more table by the last move's shape with the own move before it, as KataGo has it (local_joint), two by
    // the squares around the kings (local_kings), one by the shape three plies back (local_third). Entries for each side to
    // move, as a power of two (local_bits)
    int local_place = 1, local_links = 0, local_own = 1, local_joint = 0, local_kings = 0, local_third = 0, local_bits = 16;
    // More keys for the correction, a bit for each (set_keys in search.cpp), how unsure their new entries are (set_new) and how
    // many they hold for each side to move, as a power of two (set_bits). The most that the table of hanging men adds and what
    // it gives back beside a miss (hang_most, hang_leak), and the most of all tables together (corr_sum)
    int corr_set = 0, set_new = 350, set_bits = 12, hang_most = 64, hang_leak = 150, corr_sum = 200;
    // The correction's limits twice as wide: 126 for an entry and 400 in all, for 64 and 200 (corr_wide)
    int corr_wide = 0;
    // A YARDSTICK, never to ship: the correction learns as Stockfish's does, by four tables (pawns, minor pieces, each side's
    // pieces) whose entries move toward their limit by the sign of a miss, its size and the depth (corr_rule 1)
    int corr_rule = 0;
    // The trunk, ours: a node to which the way from the root has lost at most trunk_lost plies (reductions, passes, tests)
    // reduces its moves by trunk_less 1024ths of a ply less
    int trunk_less = 0, trunk_lost = 1;
    // And such a node takes no shortcuts, ours too: no reverse futility from this depth on (trunk_rfp), a pass that cuts is
    // verified from this depth on (trunk_null), no ProbCut (trunk_prob), and so many percent more quiet moves before the late
    // ones are dropped (trunk_count)
    int trunk_rfp = 99, trunk_null = 99, trunk_prob = 0, trunk_count = 0;
    // Nor does it end on a multi-cut (trunk_multi), its second searches lose no ply where the first one barely won
    // (trunk_second), and its hash move counts as singular from so many percent of the usual margin on (trunk_sing)
    int trunk_multi = 0, trunk_second = 0, trunk_sing = 100;
    // And from depth 9 on a hash answer has to be so many plies deeper there than elsewhere (trunk_trust)
    int trunk_trust = 0;
    // A late move that beats alpha there is confirmed a ply deeper (trunk_confirm), and no shallower search takes the place of a
    // deeper entry (trunk_store). On the PV from depth 12 on the first pv_top moves are not reduced
    int trunk_confirm = 0, trunk_store = 0, pv_top = 1;
    // How far a late move fell short of alpha when it was last searched, read from its child's hash entry at nodes of depth
    // last_short_from and more, moves its depth as the gap of a root move does, in so many percent (last_short). Ours
    int last_short = 0, last_short_from = 8;
    // From this depth on the hash value, where its bound says more than the eval, tells whether the side to move stands better
    // than at its last move (improve_hash)
    int improve_hash = 99;
    // Three more of ours for nodes of depth 8 and more, in 1024ths of a ply less reduction. Where the last answer of a node off
    // the PV lay within 20 of the window, since the score hangs on such nodes (crit_less). And where the best of the moves
    // searched so far stands 25 and more below what the node's last search found, since what it lived on is gone: on the PV
    // (fall_pv) and at cut nodes (fall_cut)
    int crit_less = 0, fall_pv = 0, fall_cut = 0;
    // The whole tree grows wider with each iteration from the 17th to the 24th, ours: every reduction smaller by so many
    // 1024ths of a ply (widen_iter), so many percent more quiet moves before the late ones are dropped (count_iter)
    int widen_iter = 0, count_iter = 0;
    // And so many centipawns more margin in the futility of a quiet move and in reverse futility (fut_iter, rfp_iter)
    int fut_iter = 0, rfp_iter = 0;
    // Ours, for the places of rules that other engines had first. What a capture may lose by exchange, centipawns a ply more
    // or less where the node is expected to fail low (cap_all) or to cut (cap_cut), by who looks again at a wrong answer. And
    // the quiet moves end where the best of at least three that were searched stays this much a ply below alpha (tail_ends)
    int cap_all = 0, cap_cut = 0, tail_ends = 0;
    // FORCED LOOKS, ours after KataGo's forced playouts: what a history holds to be bad is passed over at every iteration alike,
    // so a wrong verdict lives on. One late move in eight is reduced by so much less, in 1024ths of a ply, another eighth at
    // the next iteration (turn_look). And from this depth on one of the moves behind the late count is searched too (turn_extra)
    int turn_look = 0, turn_extra = 0;
    // THE SEARCH BREATHES, ours: from the tenth iteration on every second one reduces its moves by so much less, in 1024ths of a
    // ply, and the others by so much more. What the wide one finds stays in the hash table for the next, narrow one (breathe)
    int breathe = 0;
    // A move whose last search found more in it than its child's static eval had promised is reduced less, percent (rise_less)
    int rise_less = 0;
    // Michael Buro's ProbCut from below: the bar, in centipawns under alpha (prob_low)
    int prob_low = 0;
    // A value that hangs on the repetition of a position further up its line holds on that line alone, but the hash table
    // gives it to every other. From this depth on (0: never) such a value stays out of the table, which keeps the move and the
    // static eval, and teaches the correction nothing. The problem is known as graph history interaction (Campbell, 1985)
    int path_from = 0;
    // Such a value goes into a small table beside it with the position that it hangs on, and counts as the node's hash entry
    // where that position stands on the line (path_line). Kishimoto and Mueller (2004) keep such values by the line too
    int path_line = 0;
    // A reduction's sum is cut to whole plies. What the cut leaves goes on to the next reduction of the line, percent (carry),
    // so a line's depth follows the sums and not their rounding. Fractions of a ply are as old as the extensions of the 1990s
    int carry = 0;
    // The whole tree is wider while the root's score moves from iteration to iteration and narrower while it stands, in
    // 1024ths of a ply for each 12 centipawns away from 12 (wild_less). Ours, as KataGo looks wider where values scatter
    int wild_less = 0;
    // A position whose verdict has turned round since its last search, from depth 6 on, is looked at as one on the PV at its
    // next visit, since the score hangs on such positions (disputed). Ours
    int disputed = 0;
    // What a singular test teaches: where every other move fails low, the opponent's last move left one good reply and learns
    // as one that held (test_holds), and the correction hears of the eval (test_corrects). As in Stockfish
    int test_holds = 0, test_corrects = 0;
    // And what it may use: reverse futility where the move left out is a capture (test_rfp) and ProbCut (test_prob), as in
    // Stockfish too
    int test_rfp = 0, test_prob = 0;
    // What the size of the eval's correction says of the eval's trust, beside the reductions (lmr_correction): so many percent
    // of it are added to the margins of reverse futility (rfp_corr) and of the null move (null_corr), to what futility grants
    // a quiet move (fut_corr), and taken off what a singular move needs for a second and a third ply (sing_corr). The first and
    // the last are known from Stockfish
    int rfp_corr = 0, null_corr = 0, fut_corr = 0, sing_corr = 0;
    // What lives on from one search to the next: the plies that a hash entry loses for each search since (age_step), and the
    // percent that the histories, the learned log odds and the eval's corrections keep of their values (hist_keep, odds_keep,
    // corr_keep)
    int age_step = 1, hist_keep = 100, odds_keep = 100, corr_keep = 100;
    // Whole groups of rules as one number each, to learn which of them gains with the length of a search: 1 is the group, 0 what
    // stands on main, and with -1 each of its numbers speaks for itself. The PV flag with all that reads it, the internal
    // reduction with hindsight, and the conditions of a hash answer, all three as Stockfish has them. And ours: a singular move
    // gets its second and third ply only from twice the margin on
    int gr_flag = -1, gr_internal = -1, gr_hash = -1, gr_sober = -1;
    void set_groups() {
        if (gr_flag >= 0) {
            flag_keep = flag_rfp = follow_pv = gap_hash = gr_flag;
            flag_sing = gr_flag ? 205 : 100;
        }
        if (gr_internal >= 0) {
            iir_all = !gr_internal;
            iir_pv = iir_late = gr_internal;
            iir_min = gr_internal ? 6 : 4;
            hind_prior = gr_internal ? 2 : 0;
            hind_sum = gr_internal ? 130 : 195;
        }
        if (gr_hash >= 0) {
            hash_above = gr_hash;
            hash_type = gr_hash ? 4 : 0;
            hash_agree = gr_hash ? 7 : 99;
            trust_from = gr_hash ? 99 : 9;
        }
        if (gr_sober >= 0) {
            dext_margin = gr_sober ? 32 : 16;
            sing_triple = gr_sober ? 6 : 3;
        }
    }
    // An error planted in the network's eval to measure what a right one is worth: one amount for each position by its key,
    // even over +- 1.73 times this spread, in centipawns
    int eval_noise = 0;
    // What only nodes with much depth left are asked, which short searches hardly have. In 1024ths of a ply for each ply of
    // depth beyond the tenth: less reduction on the PV (pv_deep), more at cut nodes and at all nodes (cut_deep, all_deep).
    // From depth 12 on a second ply off for want of a hash move (iir_deep). The deepest nodes that hindsight, the multi-cut
    // and ProbCut act at (hind_upto, multi_upto, prob_upto). From depth 14 on the singular test's search by so many half
    // plies deeper (sing_deep) and its negative extensions by so many plies milder (neg_less)
    int pv_deep = 0, cut_deep = 0, all_deep = 0, iir_deep = 0, hind_upto = 99, multi_upto = 99, prob_upto = 99;
    int sing_deep = 0, neg_less = 0;
    // The borders of a second search's depth, and the most that a cutoff teaches the moves
    int second_deeper = 45, second_shallower = 7, bonus_max = 1379, penalty_max = 2244;
    // The root's window: wider by so many percent of how far its score has moved from iteration to iteration lately
    // (asp_follow), and the attempt at which it opens in full (asp_open)
    int asp_follow = 0, asp_open = 5;
    // How the engine learns while it searches. The log odds of the quiet moves: the tables' rates (percent of today's), the
    // weight of a lesson by its depth, of a move that beat alpha and of the static eval, and the rate of the node's tables
    int lesson_rate = 100, lesson_ply = 5, lesson_success = 120, lesson_eval = 90, lesson_node = 25;
    // The order of the quiet moves: what the change of the eval and a check add
    int order_eval = 70, order_check = 1010;
    // The histories: the steps by depth, what a failed move keeps of the last one's penalty, the reply tables, a cutoff by the
    // hash entry, the change of the eval, and the lessons for a move that held (percent of today's)
    int bonus_ply = 133, penalty_ply = 968, penalty_fade = 90, reply_step = 123, hash_cut_bonus = 324, eval_change = 512, held_pct = 100;
    // The correction of the eval: the most of a table and of a lesson, how fast an entry grows unsure, what it gives back, and
    // the noise of the lessons (percent of today's)
    int corr_most = 64, corr_lesson = 200, corr_drift = 5, corr_leak = 150, corr_noise = 100, corr_depth = 0;
    // The reduction's terms: the three histories below depth 8 and from there on, the cutoffs of the child's ply and the hash
    // entry on the PV (percent of today's), and the others in their own units
    int lmr_hist = 100, lmr_hist_deep = 100, lmr_cutoffs = 100, lmr_hash_pv = 100, lmr_rank = 32, lmr_gap = 984, lmr_cut_no_hash = 877;
    int lmr_hash_capture = 1057, lmr_hash_move = 1909, lmr_correction = 195, lmr_cap_hist = 68, raised_plies = 2;
    // Pruning in the move loop, what a node where every move failed keeps of its own value, and the bar of the small ProbCut
    int quiet_loss = 110, loss_ply = 44, odds_offset = 3500, fut_above = 67, cap_fut_ply = 186, cap_see_hist = 9;
    int fail_draw = 2, small_pc = 337;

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
    {"AspirationDelta", &SPSAParams::aspiration_delta,    3,   100},
    {"AspFollow",       &SPSAParams::asp_follow,          0,   400},
    {"AspOpen",         &SPSAParams::asp_open,            2,    99},
    {"SingularMargin",  &SPSAParams::_singular_margin,  100,   400},
    {"RfpNotImproving", &SPSAParams::rfp_not_improving,   0,   100},
    {"ProbcutMargin",   &SPSAParams::probcut_margin,     50,   400},
    {"NmpDepthDiv",     &SPSAParams::nmp_depth_div,     150,   800},
    {"NmpEvalDiv",      &SPSAParams::nmp_eval_div,       50,   600},
    {"DoubleExtMargin", &SPSAParams::dext_margin,         0,    64},
    {"QsSeeCoeff",      &SPSAParams::qs_see_coeff,        0,   200},
    {"NmpShallowMargin", &SPSAParams::nmp_shallow_margin, 0,  300},
    {"NmpShallowDepth", &SPSAParams::nmp_shallow_depth,   0,   12},
    {"TtStoreSlack",    &SPSAParams::tt_store_slack,      0,    99},
    {"QueensRfp",       &SPSAParams::queens_rfp,       -200,   200},
    {"QueensProbcut",   &SPSAParams::queens_pc,        -200,   200},
    {"LmrOffset",       &SPSAParams::lmr_offset,      -2048,  2048},
    {"LmrDeep",         &SPSAParams::lmr_deep,         -200,   200},
    {"RankPct",         &SPSAParams::rank_pct,           50,   150},
    {"LmrCut",          &SPSAParams::lmr_cut,             0,  6000},
    {"LmrAll",          &SPSAParams::lmr_all,             0,   800},
    {"LmrFirst",        &SPSAParams::lmr_first,        1000, 20000},
    {"LmrOnPv",         &SPSAParams::lmr_on_pv,           0,  5000},
    {"LmrDeeper",       &SPSAParams::lmr_deeper,          0,     4},
    {"LatePct",         &SPSAParams::late_pct,           30,   400},
    {"FutPct",          &SPSAParams::fut_pct,            30,   400},
    {"QuietOdds",       &SPSAParams::quiet_odds,          0,   500},
    {"LossBar",         &SPSAParams::loss_bar,         -400,   400},
    {"CapExchange",     &SPSAParams::cap_exchange,       10,   400},
    {"CapFut",          &SPSAParams::cap_fut,             0,  1000},
    {"RfpMax",          &SPSAParams::rfp_max,             0,    30},
    {"ProbLess",        &SPSAParams::prob_less,           3,     8},
    {"SingMin",         &SPSAParams::sing_min,            4,    99},
    {"SingLess",        &SPSAParams::sing_less,           0,     9},
    {"SingTriple",      &SPSAParams::sing_triple,         0,    99},
    {"IirMin",          &SPSAParams::iir_min,             1,    99},
    {"HindReduced",     &SPSAParams::hind_reduced,        1,    99},
    {"HindSum",         &SPSAParams::hind_sum,            0, 30000},
    {"CheckSee",        &SPSAParams::check_see,        -400, 30000},
    {"Recapture",       &SPSAParams::recapture,           0,     1},
    {"PvPly",           &SPSAParams::pv_ply,              0,     2},
    {"RaisedMax",       &SPSAParams::raised_max,          0,    99},
    {"CorrPct",         &SPSAParams::corr_pct,            0,   200},
    {"TrustFrom",       &SPSAParams::trust_from,          1,    99},
    {"RootPct",         &SPSAParams::root_pct,            0,   300},
    {"RootGap",         &SPSAParams::root_gap,            0,   300},
    {"RootStreak",      &SPSAParams::root_streak,         0,     3},
    {"RepeatHigh",      &SPSAParams::repeat_high,         0,     9},
    {"RootSkip",        &SPSAParams::root_skip,           0,     1},
    {"RootSkipLow",     &SPSAParams::root_skip_low,       0,     1},
    {"RootSkipFrom",    &SPSAParams::root_skip_from,      1,    99},
    {"NullFrom",        &SPSAParams::null_from,           0,    99},
    {"NullVerify",      &SPSAParams::null_verify,         4,    99},
    {"NearLess",        &SPSAParams::near_less,       -1024,  1024},
    {"SingPv",          &SPSAParams::sing_pv,             5,    99},
    {"SingPvTop",       &SPSAParams::sing_pv_top,         0,    99},
    {"SingPvPly",       &SPSAParams::sing_pv_ply,         0,    99},
    {"SingPvExt",       &SPSAParams::sing_pv_ext,         0,     3},
    {"SingPvMargin",    &SPSAParams::sing_pv_margin,   -200,   500},
    {"SingPvAll",       &SPSAParams::sing_pv_all,         0,     1},
    {"SingPvCut",       &SPSAParams::sing_pv_cut,         0,     1},
    {"OpenAtBeta",      &SPSAParams::open_at_beta,        0,     1},
    {"OpenRoot",        &SPSAParams::open_root,           0,     1},
    {"HashTail",        &SPSAParams::hash_tail,           0,     1},
    {"LineKeeps",       &SPSAParams::line_keeps,          0,    99},
    {"SureMate",        &SPSAParams::sure_mate,           0,     1},
    {"ListEnds",        &SPSAParams::list_ends,           0,     1},
    {"BarFirst",        &SPSAParams::bar_first,           0,     1},
    {"BarLate",         &SPSAParams::bar_late,            0,     1},
    {"TestSecond",      &SPSAParams::test_second,         0,     1},
    {"TestLess",        &SPSAParams::test_less,       -2048,  4096},
    {"FreshFrom",       &SPSAParams::fresh_from,          1,    99},
    {"ProbLook",        &SPSAParams::prob_look,           0,     1},
    {"PawnTable",       &SPSAParams::pawn_table,          0,     1},
    {"FutBase",         &SPSAParams::fut_base,            0,   400},
    {"LearnMore",       &SPSAParams::learn_more,          0,     1},
    {"EvalScale",       &SPSAParams::eval_scale,        800,  1200},
    {"Forcing",         &SPSAParams::forcing,             0,     1},
    {"LowPlies",        &SPSAParams::low_plies,           0,     3},
    {"RfpEnding",       &SPSAParams::rfp_ending,          0,   200},
    {"QsChecks",        &SPSAParams::qs_checks,           0,     1},
    {"ReplySix",        &SPSAParams::reply_six,           0,     1},
    {"RazorMax",        &SPSAParams::razor_max,           0,    12},
    {"NullFew",         &SPSAParams::null_few,            0,     1},
    {"RivalFirst",      &SPSAParams::rival_first,         0,     1},
    {"RootFirst",       &SPSAParams::root_first,          0,     2},
    {"FlagKeep",        &SPSAParams::flag_keep,           0,     1},
    {"FlagRfp",         &SPSAParams::flag_rfp,            0,     1},
    {"FlagSing",        &SPSAParams::flag_sing,           0,   500},
    {"ComingDraw",      &SPSAParams::coming_draw,         0,     1},
    {"EtcFrom",         &SPSAParams::etc_from,            1,    99},
    {"GrowTrust",       &SPSAParams::grow_trust,          0,   300},
    {"GrowRfp",         &SPSAParams::grow_rfp,            0,   300},
    {"GrowSing",        &SPSAParams::grow_sing,           0,   300},
    {"GrowRaised",      &SPSAParams::grow_raised,         0,   300},
    {"RivalAge",        &SPSAParams::rival_age,           0,    99},
    {"RivalLess",       &SPSAParams::rival_less,          0,  8192},
    {"RivalMargin",     &SPSAParams::rival_margin,        0,   200},
    {"IirAll",          &SPSAParams::iir_all,             0,     1},
    {"IirPv",           &SPSAParams::iir_pv,              0,     1},
    {"IirUnseen",       &SPSAParams::iir_unseen,          0,     1},
    {"IirLate",         &SPSAParams::iir_late,            0,     1},
    {"HindPrior",       &SPSAParams::hind_prior,          0,     6},
    {"GapHash",         &SPSAParams::gap_hash,            0,     1},
    {"HashType",        &SPSAParams::hash_type,           0,    99},
    {"HashAbove",       &SPSAParams::hash_above,          0,     1},
    {"HashAgree",       &SPSAParams::hash_agree,          1,    99},
    {"TrustAgree",      &SPSAParams::trust_agree,         0,    99},
    {"TrustAgainst",    &SPSAParams::trust_against,       0,    99},
    {"FollowPv",        &SPSAParams::follow_pv,           0,     1},
    {"CorrPairs",       &SPSAParams::corr_pairs,          0,  1000},
    {"CorrLocal",       &SPSAParams::corr_local,          0,  1000},
    {"LocalPlace",      &SPSAParams::local_place,         0,     1},
    {"LocalLinks",      &SPSAParams::local_links,         0,     1},
    {"LocalOwn",        &SPSAParams::local_own,           0,     1},
    {"LocalJoint",      &SPSAParams::local_joint,         0,     1},
    {"LocalKings",      &SPSAParams::local_kings,         0,     1},
    {"LocalThird",      &SPSAParams::local_third,         0,     1},
    {"LocalBits",       &SPSAParams::local_bits,          8,    16},
    {"CorrSet",         &SPSAParams::corr_set,            0,    63},
    {"SetNew",          &SPSAParams::set_new,             5,  1000},
    {"SetBits",         &SPSAParams::set_bits,            8,    16},
    {"HangMost",        &SPSAParams::hang_most,          10,   127},
    {"HangLeak",        &SPSAParams::hang_leak,           0,   400},
    {"CorrSum",         &SPSAParams::corr_sum,           50,   800},
    {"CorrWide",        &SPSAParams::corr_wide,           0,     1},
    {"CorrRule",        &SPSAParams::corr_rule,           0,     1},
    {"TrunkLess",       &SPSAParams::trunk_less,      -2048,  2048},
    {"TrunkLost",       &SPSAParams::trunk_lost,          0,    20},
    {"TrunkRfp",        &SPSAParams::trunk_rfp,           1,    99},
    {"TrunkNull",       &SPSAParams::trunk_null,          2,    99},
    {"TrunkProb",       &SPSAParams::trunk_prob,          0,     1},
    {"TrunkCount",      &SPSAParams::trunk_count,         0,   300},
    {"TrunkMulti",      &SPSAParams::trunk_multi,         0,     1},
    {"TrunkSecond",     &SPSAParams::trunk_second,        0,     1},
    {"TrunkSing",       &SPSAParams::trunk_sing,        -99,   300},
    {"TrunkTrust",      &SPSAParams::trunk_trust,         0,     9},
    {"LastShort",       &SPSAParams::last_short,          0,   300},
    {"LastShortFrom",   &SPSAParams::last_short_from,     2,    99},
    {"ImproveHash",     &SPSAParams::improve_hash,        1,    99},
    {"CritLess",        &SPSAParams::crit_less,       -2048,  2048},
    {"FallPv",          &SPSAParams::fall_pv,         -2048,  2048},
    {"FallCut",         &SPSAParams::fall_cut,        -2048,  4096},
    {"WidenIter",       &SPSAParams::widen_iter,       -512,   512},
    {"CountIter",       &SPSAParams::count_iter,         -9,    50},
    {"FutIter",         &SPSAParams::fut_iter,           -9,    50},
    {"RfpIter",         &SPSAParams::rfp_iter,           -9,    50},
    {"CapAll",          &SPSAParams::cap_all,           -79,   300},
    {"CapCut",          &SPSAParams::cap_cut,           -79,   300},
    {"TailEnds",        &SPSAParams::tail_ends,           0,   500},
    {"TurnLook",        &SPSAParams::turn_look,           0,  4096},
    {"TurnExtra",       &SPSAParams::turn_extra,          0,    99},
    {"ProbLow",         &SPSAParams::prob_low,            0,  1000},
    {"PathFrom",        &SPSAParams::path_from,           0,    99},
    {"PathLine",        &SPSAParams::path_line,           0,     1},
    {"Carry",           &SPSAParams::carry,               0,   200},
    {"WildLess",        &SPSAParams::wild_less,       -1024,  1024},
    {"Disputed",        &SPSAParams::disputed,            0,     1},
    {"TestHolds",       &SPSAParams::test_holds,          0,     1},
    {"TestCorrects",    &SPSAParams::test_corrects,       0,     1},
    {"TestRfp",         &SPSAParams::test_rfp,            0,     1},
    {"TestProb",        &SPSAParams::test_prob,           0,     1},
    {"Breathe",         &SPSAParams::breathe,         -2048,  2048},
    {"RiseLess",        &SPSAParams::rise_less,           0,   300},
    {"TrunkConfirm",    &SPSAParams::trunk_confirm,       0,     1},
    {"TrunkStore",      &SPSAParams::trunk_store,         0,     1},
    {"PvTop",           &SPSAParams::pv_top,              1,    99},
    {"RfpCorr",         &SPSAParams::rfp_corr,            0,   300},
    {"NullCorr",        &SPSAParams::null_corr,           0,   300},
    {"FutCorr",         &SPSAParams::fut_corr,            0,   300},
    {"SingCorr",        &SPSAParams::sing_corr,           0,   300},
    {"AgeStep",         &SPSAParams::age_step,            0,    20},
    {"GrFlag",          &SPSAParams::gr_flag,            -1,     1},
    {"GrInternal",      &SPSAParams::gr_internal,        -1,     1},
    {"GrHash",          &SPSAParams::gr_hash,            -1,     1},
    {"GrSober",         &SPSAParams::gr_sober,           -1,     1},
    {"HistKeep",        &SPSAParams::hist_keep,           0,   100},
    {"OddsKeep",        &SPSAParams::odds_keep,           0,   100},
    {"CorrKeep",        &SPSAParams::corr_keep,           0,   100},
    {"EvalNoise",       &SPSAParams::eval_noise,          0,   500},
    {"PvDeep",          &SPSAParams::pv_deep,          -300,   300},
    {"CutDeep",         &SPSAParams::cut_deep,         -300,   300},
    {"AllDeep",         &SPSAParams::all_deep,         -300,   300},
    {"IirDeep",         &SPSAParams::iir_deep,            0,     1},
    {"HindUpto",        &SPSAParams::hind_upto,           1,    99},
    {"MultiUpto",       &SPSAParams::multi_upto,          1,    99},
    {"ProbUpto",        &SPSAParams::prob_upto,           1,    99},
    {"SingDeep",        &SPSAParams::sing_deep,          -4,     4},
    {"NegLess",         &SPSAParams::neg_less,           -2,     2},
    {"SecondDeeper",    &SPSAParams::second_deeper,       0,   400},
    {"SecondShallower", &SPSAParams::second_shallower,    0,   100},
    {"BonusMax",        &SPSAParams::bonus_max,         200,  6000},
    {"PenaltyMax",      &SPSAParams::penalty_max,       200,  8000},
    {"LessonRate",      &SPSAParams::lesson_rate,        20,   200},
    {"LessonPly",       &SPSAParams::lesson_ply,          0,    12},
    {"LessonSuccess",   &SPSAParams::lesson_success,     50,   200},
    {"LessonEval",      &SPSAParams::lesson_eval,         0,   200},
    {"LessonNode",      &SPSAParams::lesson_node,         2,    60},
    {"OrderEval",       &SPSAParams::order_eval,          0,   200},
    {"OrderCheck",      &SPSAParams::order_check,         0,  3000},
    {"BonusPly",        &SPSAParams::bonus_ply,          20,   400},
    {"PenaltyPly",      &SPSAParams::penalty_ply,       100,  2500},
    {"PenaltyFade",     &SPSAParams::penalty_fade,       50,   100},
    {"ReplyStep",       &SPSAParams::reply_step,         20,   300},
    {"HashCutBonus",    &SPSAParams::hash_cut_bonus,      0,   900},
    {"EvalChange",      &SPSAParams::eval_change,         0,  1500},
    {"HeldPct",         &SPSAParams::held_pct,            0,   250},
    {"CorrMost",        &SPSAParams::corr_most,          10,   126},
    {"CorrLesson",      &SPSAParams::corr_lesson,        40,   600},
    {"CorrDrift",       &SPSAParams::corr_drift,          0,    40},
    {"CorrLeak",        &SPSAParams::corr_leak,           0,   400},
    {"CorrNoise",       &SPSAParams::corr_noise,         20,   300},
    {"CorrDepth",       &SPSAParams::corr_depth,          0,   400},
    {"LmrHist",         &SPSAParams::lmr_hist,            0,   250},
    {"LmrHistDeep",     &SPSAParams::lmr_hist_deep,       0,   250},
    {"LmrCutoffs",      &SPSAParams::lmr_cutoffs,         0,   300},
    {"LmrHashPv",       &SPSAParams::lmr_hash_pv,         0,   300},
    {"LmrRank",         &SPSAParams::lmr_rank,            0,   100},
    {"LmrGap",          &SPSAParams::lmr_gap,             0,  2500},
    {"LmrCutNoHash",    &SPSAParams::lmr_cut_no_hash,     0,  3000},
    {"LmrHashCapture",  &SPSAParams::lmr_hash_capture,    0,  3000},
    {"LmrHashMove",     &SPSAParams::lmr_hash_move,       0,  5000},
    {"LmrCorrection",   &SPSAParams::lmr_correction,      0,   600},
    {"LmrCapHist",      &SPSAParams::lmr_cap_hist,        0,   250},
    {"RaisedPlies",     &SPSAParams::raised_plies,        0,     3},
    {"QuietLoss",       &SPSAParams::quiet_loss,         20,   300},
    {"LossPly",         &SPSAParams::loss_ply,            0,   120},
    {"OddsOffset",      &SPSAParams::odds_offset,    -10000, 20000},
    {"FutAbove",        &SPSAParams::fut_above,           0,   250},
    {"CapFutPly",       &SPSAParams::cap_fut_ply,        40,   500},
    {"CapSeeHist",      &SPSAParams::cap_see_hist,        0,    40},
    {"FailDraw",        &SPSAParams::fail_draw,           0,    12},
    {"SmallPc",         &SPSAParams::small_pc,           60,  1500},
};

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
