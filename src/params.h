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
inline constexpr int LATE_COUNT_ALL = 25;         // more of it at an expected all node, percent
inline constexpr int LATE_COUNT_UNSEEN = 25;      // more of it at a position without a hash entry, percent
inline constexpr int LATE_COUNT_FAR = 20;         // the most that it grows far from the root and shrinks near it, percent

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
inline constexpr int QUIET_EXCHANGE_PV = 160;     // what it may lose by exchange, tenths of a centipawn a squared ply
inline constexpr int QUIET_EXCHANGE_ALL = 240;    // that at an expected all node
inline constexpr int QUIET_EXCHANGE_CUT = 96;     // and at an expected cut node

// Pruning a capture by futility, and a capture or a quiet check by exchange
inline constexpr int CAPTURE_FUT_DEPTH = 8;       // futility acts below this depth, plies
inline constexpr int CAPTURE_FUT_BASE = 183;      // futility's margin at depth 0, centipawns
inline constexpr int CAPTURE_FUT_PLY = 186;       // more of it for each ply, centipawns
inline constexpr int CAPTURE_FUT_HIST = 60;       // more of it for 1024 points of capture history, centipawns
inline constexpr int CAPTURE_FUT_VICTIM[6] = {163, 610, 645, 997, 1983, 0};   // and for the victim, centipawns of eval
inline constexpr int CAPTURE_EXCHANGE = 79;       // what it may lose by exchange, centipawns a ply of depth
inline constexpr int CHECK_EXCHANGE = 118;        // that of a quiet check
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
// How far an entry of each table moves for a whole error, thousandths of a unit: main, the replies one, two, three and
// four plies back, pawns, our own pieces, low-ply
inline constexpr int LESSON_RATE[8] = {25, 110, 80, 80, 50, 70, 70, 70};
inline constexpr int LESSON_PACE = 150;           // weight of every lesson of theirs, percent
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

    // -----------------------------------------------------------------------------------------------------------------
    // THE BLOCK OF own-edges (tests only, never merged as it is)
    // -----------------------------------------------------------------------------------------------------------------
    // Each is one design of our own, off at 0, and with all of them at 0 the search is the one without this block. On at
    // 50 and above, and where a line says "or" the other way round at -50 and below (own_side). search.cpp explains each
    // one where it acts, by its name
    //
    // The learning edges. The bar of a pruning rule holds its own place by how the cases just inside it end: reverse
    // futility's, the late move count, the futility of quiet moves, the null move's and razoring's. The last switch lets
    // all of them learn four times as fast and acts only beside another one
    int edge_rfp = 0, edge_count = 0, edge_fut = 0, edge_null = 0, edge_razor = 0, edge_fast = 0;
    // The same for ProbCut's bar, for the futility of captures, and for that of the captures search. For what a quiet move or
    // a quiet check may lose by exchange, and for what a capture may
    int edge_prob = 0, edge_take = 0, edge_qs = 0, edge_see = 0, edge_see_take = 0;
    // The exchange tests again. What a capture may lose is more at expected all nodes and less at cut nodes, or the other
    // way, and the same for a quiet check. A quiet move may lose more the further the eval lies below alpha, or less. It may
    // lose twice as much beside their king. What a piece loses where it stands counts as lost already. Pinned pieces take no
    // part in the exchange
    int take_see_label = 0, check_see_label = 0, see_need = 0, see_king = 0, see_stays = 0, see_pins = 0;
    //
    // Noise is no gain. Static evals are rounded to steps of 4, or of 10. A new best move has to beat the old one by more
    // than 3, at the root or at a PV node
    int grain_eval = 0, grain_more = 0, enough_root = 0, enough_pv = 0;
    // The part of a ply that a reduction cuts off goes on to the next reduction of the same line
    int carry_ply = 0;
    // Root moves in the order of the nodes they took. A step of two plies after two iterations that agree. The root's window
    // as wide as the last jumps of the score, up and down apart. A window that stands back by a quarter of the last jump. A
    // root move is reduced by how far it ended below the best one at its last search
    int effort_root = 0, iter_two = 0, asp_learn = 0, asp_back = 0, root_gap = 0;
    // The mood of the position: how far the static evals have been wrong lately, against the game so far. The worse, the
    // wider the margin of reverse futility, or the tighter, and the less a move is reduced, or the more
    int mood_margin = 0, mood_lmr = 0;
    // Where reduced moves have beaten alpha more often lately than such moves do, moves are reduced less, or more. The moves
    // of the opponent of the side that thinks are reduced a quarter of a ply less than its own
    int yield_lmr = 0, wary = 0;
    // One bar for expected all nodes and one for cut nodes, each the other way too. Razoring sooner at the first and later at
    // the second. Reverse futility wider at the first. ProbCut's bar higher at the first and lower at the second. The margin
    // of the singular test larger at the second and smaller at the first. The futility margin of captures wider at the first
    // and narrower at the second. A quiet move judged at half a ply more at the first and less at the second. No extension
    // of checks at the second, or none at the first. The ply that hindsight takes off only at the second, or only at the
    // first. In the captures search a leaf of the first kind may lose by exchange and one of the second has to win
    int razor_label = 0, rfp_label = 0, prob_label = 0, sing_label = 0, take_fut_label = 0, odds_label = 0,
        check_ext_label = 0, hind_label = 0, qs_see_label = 0;
    // What a quiet move may lose by exchange is more far from the root and less near it, and more at a position that the hash
    // table does not know. Reverse futility wider far from the root and tighter near it, and tighter where a hash bound says
    // how high the node stands
    int see_far = 0, see_unseen = 0, rfp_far = 0, hash_bar = 0;
    // Reverse futility by a fitted chance that the node ends at beta or above, in place of one margin a depth. The bars of
    // the null move and of ProbCut lower the later the opponent's move stood in his list. A null move at expected all nodes
    // too where the eval lies well above beta
    int rfp_chance = 0, late_null = 0, late_prob = 0, null_all = 0;
    // Chance in place of a hard bar, by the position's key so that a node is always judged alike. The margin of reverse
    // futility differs from node to node. The part of a ply in a reduction is a whole ply for that part of the moves. One
    // node in 32 looks at three moves more than the late move count lets it, so that the tables hear of such moves
    int soft_bar = 0, ply_by_key = 0, audit_count = 0;
    // A quiet move is reduced by the chance that the tables of log odds give it at this node, less for a better one than
    // usual, or more. A capture is reduced by its rank, by the place of the opponent's move and by whether the hash table
    // knows the node
    int odds_lmr = 0, take_lmr = 0;
    // Captures learn their chance to beat alpha as quiet moves do, and are reduced by it, or come in its order, or do so in
    // the captures search. At an expected all node the best quiet move that only its exchange dropped is searched at the end
    int take_odds = 0, take_order = 0, qs_take_order = 0, see_again = 0;
    // The correction of the static eval counts for a quarter more, or less. One that raises the eval counts for three
    // quarters, or one that lowers it. Two plies less for want of a hash move at an expected cut node that a late move led to
    int corr_full = 0, corr_sign = 0, late_iir = 0;
    // From depth 13 on a hash entry has to be deeper still, by a ply more every four plies. The singular test at a third
    // of the depth. What a quiet move may lose by exchange grows with the cube of the plies left, or it is 60 more at any
    // depth, or 60 less. A captures search where every move failed low says a value halfway to alpha. The late move count
    // longer at an expected cut node the later the opponent's move stood in his list, or shorter
    int keep_ladder = 0, sing_third = 0, see_steep = 0, see_floor = 0, qs_low_draw = 0, count_place = 0;
    // What a search already paid for says of the moves after it. A capture that ProbCut found far below alpha is reduced
    // more. After a singular test the other moves are reduced more where all of them failed it and less where one came near
    int prob_tells = 0, sing_tells = 0;
    // The other moves of a node say how far evals can be trusted here. After wild ones the margin of reverse futility is
    // wider and after calm ones tighter, or the other way. Among wild ones a move is reduced less and among calm ones more,
    // or the other way. The margin is wider at a cut node that its parent's first move led to, or tighter
    int sister_wild = 0, sister_lmr = 0, first_wide = 0;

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
    // The block of own-edges
    {"EdgeRfp",         &SPSAParams::edge_rfp,         -100,   100},
    {"EdgeCount",       &SPSAParams::edge_count,       -100,   100},
    {"EdgeFut",         &SPSAParams::edge_fut,         -100,   100},
    {"EdgeNull",        &SPSAParams::edge_null,        -100,   100},
    {"EdgeRazor",       &SPSAParams::edge_razor,       -100,   100},
    {"EdgeFast",        &SPSAParams::edge_fast,        -100,   100},
    {"EdgeProb",        &SPSAParams::edge_prob,        -100,   100},
    {"EdgeTake",        &SPSAParams::edge_take,        -100,   100},
    {"EdgeQs",          &SPSAParams::edge_qs,          -100,   100},
    {"EdgeSee",         &SPSAParams::edge_see,         -100,   100},
    {"EdgeSeeTake",     &SPSAParams::edge_see_take,    -100,   100},
    {"TakeSeeLabel",    &SPSAParams::take_see_label,   -100,   100},
    {"CheckSeeLabel",   &SPSAParams::check_see_label,  -100,   100},
    {"SeeNeed",         &SPSAParams::see_need,         -100,   100},
    {"SeeKing",         &SPSAParams::see_king,         -100,   100},
    {"SeeStays",        &SPSAParams::see_stays,        -100,   100},
    {"SeePins",         &SPSAParams::see_pins,         -100,   100},
    {"GrainEval",      &SPSAParams::grain_eval,       -100,   100},
    {"GrainMore",       &SPSAParams::grain_more,       -100,   100},
    {"EnoughRoot",      &SPSAParams::enough_root,      -100,   100},
    {"EnoughPv",        &SPSAParams::enough_pv,        -100,   100},
    {"CarryPly",        &SPSAParams::carry_ply,        -100,   100},
    {"EffortRoot",      &SPSAParams::effort_root,      -100,   100},
    {"IterTwo",         &SPSAParams::iter_two,         -100,   100},
    {"AspLearn",        &SPSAParams::asp_learn,        -100,   100},
    {"AspBack",         &SPSAParams::asp_back,         -100,   100},
    {"RootGap",         &SPSAParams::root_gap,         -100,   100},
    {"MoodMargin",      &SPSAParams::mood_margin,      -100,   100},
    {"MoodLmr",         &SPSAParams::mood_lmr,         -100,   100},
    {"YieldLmr",        &SPSAParams::yield_lmr,        -100,   100},
    {"Wary",            &SPSAParams::wary,             -100,   100},
    {"RazorLabel",      &SPSAParams::razor_label,      -100,   100},
    {"RfpLabel",        &SPSAParams::rfp_label,        -100,   100},
    {"ProbLabel",       &SPSAParams::prob_label,       -100,   100},
    {"SingLabel",       &SPSAParams::sing_label,       -100,   100},
    {"TakeFutLabel",    &SPSAParams::take_fut_label,   -100,   100},
    {"OddsLabel",       &SPSAParams::odds_label,       -100,   100},
    {"CheckExtLabel",   &SPSAParams::check_ext_label,  -100,   100},
    {"HindLabel",       &SPSAParams::hind_label,       -100,   100},
    {"QsSeeLabel",      &SPSAParams::qs_see_label,     -100,   100},
    {"SeeFar",          &SPSAParams::see_far,          -100,   100},
    {"SeeUnseen",       &SPSAParams::see_unseen,       -100,   100},
    {"RfpFar",          &SPSAParams::rfp_far,          -100,   100},
    {"HashBar",         &SPSAParams::hash_bar,         -100,   100},
    {"RfpChance",       &SPSAParams::rfp_chance,       -100,   100},
    {"LateNull",        &SPSAParams::late_null,        -100,   100},
    {"LateProb",        &SPSAParams::late_prob,        -100,   100},
    {"NullAll",         &SPSAParams::null_all,         -100,   100},
    {"SoftBar",         &SPSAParams::soft_bar,         -100,   100},
    {"PlyByKey",        &SPSAParams::ply_by_key,       -100,   100},
    {"AuditCount",      &SPSAParams::audit_count,      -100,   100},
    {"ProbTells",       &SPSAParams::prob_tells,       -100,   100},
    {"SingTells",       &SPSAParams::sing_tells,       -100,   100},
    {"OddsLmr",         &SPSAParams::odds_lmr,         -100,   100},
    {"TakeLmr",         &SPSAParams::take_lmr,         -100,   100},
    {"TakeOdds",        &SPSAParams::take_odds,        -100,   100},
    {"TakeOrder",       &SPSAParams::take_order,       -100,   100},
    {"QsTakeOrder",     &SPSAParams::qs_take_order,    -100,   100},
    {"SeeAgain",        &SPSAParams::see_again,        -100,   100},
    {"CorrFull",        &SPSAParams::corr_full,        -100,   100},
    {"CorrSign",        &SPSAParams::corr_sign,        -100,   100},
    {"KeepLadder",      &SPSAParams::keep_ladder,      -100,   100},
    {"SingThird",       &SPSAParams::sing_third,       -100,   100},
    {"SeeSteep",        &SPSAParams::see_steep,        -100,   100},
    {"SeeFloor",        &SPSAParams::see_floor,        -100,   100},
    {"QsLowDraw",       &SPSAParams::qs_low_draw,      -100,   100},
    {"CountPlace",      &SPSAParams::count_place,      -100,   100},
    {"LateIir",         &SPSAParams::late_iir,         -100,   100},
    {"SisterWild",      &SPSAParams::sister_wild,      -100,   100},
    {"SisterLmr",       &SPSAParams::sister_lmr,       -100,   100},
    {"FirstWide",       &SPSAParams::first_wide,       -100,   100},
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
