#pragma once

#include "types.h"

#include <string>

namespace luminex {

// =====================================================================================================================
// The constants of a node before its move loop
// =====================================================================================================================

// What a node runs on before it tries its moves, one constant a line, grouped by rule in the order the rules act. The
// units, and what being on the PV means, are those of the move loop's constants below.

// Hindsight: what a node that its parent reduced gains or loses, by what the move to it lost in static eval
inline constexpr int HINDSIGHT_MORE = 3;          // a ply more from this reduction on if the move lost nothing, plies
inline constexpr int HINDSIGHT_LESS = 2;          // a ply less from this reduction on if the move lost much, plies
inline constexpr int HINDSIGHT_LOSS = 130;        // it lost much above this, centipawns

// The hash cutoff
inline constexpr int HASH_CUT_CLOCK = 96;         // none from this count of the 50-move rule on, plies
inline constexpr int HASH_CUT_TYPE_DEPTH = 4;     // up to this depth it has to fit the node's type, plies
inline constexpr int HASH_CUT_AGREE_DEPTH = 7;    // from this depth on the entry after the hash move must agree, plies
inline constexpr int HASH_AGE_DEPTH = 6;          // from this depth on a deep entry of the wrong bound ages, plies

// Reverse futility: a node ends when its eval beats beta by a margin
inline constexpr int REVERSE_FUT_DEPTH = 18;      // it acts up to this depth, plies
inline constexpr int REVERSE_FUT_PLY = 35;        // the margin for each ply of depth, centipawns
inline constexpr int REVERSE_FUT_PLY_DEPTH = 3;   // more of that for each ply of depth, centipawns
inline constexpr int REVERSE_FUT_PLY_MAX = 68;    // the most the two give, centipawns
inline constexpr int REVERSE_FUT_NO_HASH = 16;    // taken off it without a hash entry, centipawns
inline constexpr int REVERSE_FUT_IMPROVING = 272;   // taken off the margin when improving, hundredths of a ply's part
inline constexpr int REVERSE_FUT_WORSENING = 31;  // and when the opponent is worsening, hundredths of a ply's part
inline constexpr int REVERSE_FUT_CORRECTION = 7;  // added for each centipawn of the eval's correction, tenths of one
inline constexpr int REVERSE_FUT_VALUE = 322;     // how far from beta to the eval the node's value lies, 1024ths

// Razoring: an all node goes to qsearch when its eval lies this far below alpha
inline constexpr int RAZOR_PLY = 265;             // for each ply of depth, centipawns

// The null move: how far above beta the static eval has to lie before a cut node passes, and what the pass costs
inline constexpr int NULL_BAR = 305;              // that bar at depth 0, centipawns
inline constexpr int NULL_BAR_PLY = 10;           // less of it for each ply of depth, centipawns
inline constexpr int NULL_BAR_IMPROVING = 36;     // less of it when improving, centipawns
inline constexpr int NULL_BAR_CUTS = 39;          // less of it for each null move that has cut at this ply, centipawns
inline constexpr int NULL_BETA_MIN = -1584;       // no null move below this beta, centipawns
inline constexpr int NULL_PLIES = 7;              // how much shallower the child is searched, plies
inline constexpr int NULL_DEPTH_PART = 3;         // and one part in this many of the depth more
inline constexpr int NULL_EVAL_PLY = 204;         // and a ply more each time the eval beats beta by this, centipawns
inline constexpr int NULL_VERIFY_DEPTH = 16;      // a search without null moves confirms it from this depth on, plies

// Internal iterative reduction: a node without a hash move is searched a ply shallower
inline constexpr int NO_HASH_DEPTH = 6;           // from this depth on, plies

// ProbCut: a capture that reaches a bar above beta in a shallower search ends the node. A node is better off here when
// the side to move is improving or its static eval is at beta
inline constexpr int PROBCUT_DEPTH = 3;           // it acts from this depth on, plies
inline constexpr int PROBCUT_BAR = 189;           // how far above beta the bar lies, centipawns
inline constexpr int PROBCUT_BAR_BETTER = 52;     // less of that for a node better off, centipawns
inline constexpr int PROBCUT_PLIES = 3;           // how much shallower than the node the capture is searched, plies
inline constexpr int PROBCUT_PLIES_BETTER = 5;    // the same for a node better off, plies
inline constexpr int PROBCUT_EXCHANGE = 512;      // what its exchange covers of the gap from eval to bar, thousandths
// The same by the hash entry alone
inline constexpr int HASH_PROBCUT_PLIES = 4;      // how much shallower than the node the entry may be, plies
inline constexpr int HASH_PROBCUT_BAR = 316;      // how far above beta its lower bound has to lie, centipawns

// The singular test: a search of the node without its hash move, against a bound below the hash value
inline constexpr int SINGULAR_DEPTH = 6;          // it runs from this depth on, a ply later on the PV, plies
inline constexpr int SINGULAR_SLACK = 3;          // how much shallower than the node the hash entry may be, plies
inline constexpr int SINGULAR_SHUFFLE_PLY = 19;   // no test of a piece that goes back and forth, from this ply on
inline constexpr int SINGULAR_SHUFFLE_CLOCK = 10; // and from this count of the 50-move rule on, plies
inline constexpr int SINGULAR_BOUND = 740;        // how far below the hash value for each ply, 1024ths of a centipawn
inline constexpr int SINGULAR_BOUND_ON_PV = 758;  // more of that at a non-PV node on the PV, 1024ths of a centipawn
inline constexpr int SINGULAR_VERIFY = 8;         // the depth of that search, sixteenths of the node's less one
// How far the other moves have to miss that bound for a second and a third ply, centipawns
inline constexpr int SINGULAR_TWO = -2;           // the second, for a hash move that captures
inline constexpr int SINGULAR_THREE = 55;         // the third, for a hash move that captures
inline constexpr int SINGULAR_PV_NODE = 149;      // added to both at a PV node
inline constexpr int SINGULAR_THREE_PV_NODE = 60; // and that much more to the third
inline constexpr int SINGULAR_TWO_QUIET = 126;    // taken off the second for a quiet hash move
inline constexpr int SINGULAR_THREE_QUIET = 155;  // taken off the third for a quiet hash move
inline constexpr int SINGULAR_THREE_ON_PV = 62;   // added to the third on the PV
inline constexpr int SINGULAR_CORRECTION = 667;   // taken off both for each centipawn of the correction, thousandths
inline constexpr int SINGULAR_NOT = -3;           // the extension of a hash move that is not singular, plies

// =====================================================================================================================
// The move loop's constants
// =====================================================================================================================

// What the move loops and the history tables run on, one constant a line, grouped by rule. Evals and exchanges are in
// centipawns, histories in points (at most 16368 either way) and reductions in 1024ths of a ply. A node is on the PV
// when it is a PV node or its position was one before. search.cpp explains each rule where it acts.

// The rank reduction: what a move's rank among the node's legal moves and the node itself ask for. Pruning judges a
// move at the depth it leaves, and the whole reduction starts from it
inline constexpr int RANK_LOG = 2244;             // factor of the logarithms of depth and rank, hundredths
inline constexpr int RANK_OFFSET = 961;           // added for every move, 1024ths of a ply
inline constexpr int RANK_NOT_IMPROVING = 193;    // part of the logarithms' product added when not improving, 512ths
inline constexpr int RANK_PV_NODE = 532;          // taken off at a PV node, 1024ths of a ply
inline constexpr int RANK_ON_PV = 958;            // added on the PV, 1024ths of a ply

// The late move count: no quiet move is searched once the node has met this many legal moves and the square of its
// depth more, or half of that when it is not improving
inline constexpr int LATE_COUNT = 3;              // moves

// Pruning a quiet move by its history, by futility and by exchange
inline constexpr int QUIET_ONE_PLY = 1761;        // weight of the one-ply reply table in its history, 1024ths
inline constexpr int QUIET_TWO_PLY = 1692;        // weight of the two-ply reply table in its history, 1024ths
inline constexpr int QUIET_PAWNS = 506;           // weight of the pawn history in its history, 1024ths
inline constexpr int QUIET_MAIN = 969;            // weight of the main history on top of them, 1024ths
inline constexpr int QUIET_HIST_FLOOR = 4346;     // how far below 0 the first three may lie, points a ply of depth
inline constexpr int QUIET_HIST_PLY = 2989;       // the history that moves the depth it is judged at by a ply, points
inline constexpr int QUIET_HIST_CURVE = 6;        // more of that, times the depth's distances from 8 and from 9, points
inline constexpr int QUIET_HIST_DEPTH_MAX = 16;   // it grows no further from this depth on, plies
inline constexpr int QUIET_FUT_DEPTH = 12;        // futility acts below this depth, plies
inline constexpr int QUIET_FUT_BASE = 119;        // futility's margin at depth 0, centipawns
inline constexpr int QUIET_FUT_PLY = 88;          // more of it for each ply, centipawns
inline constexpr int QUIET_FUT_ABOVE = 67;        // more of it where the eval beats alpha, centipawns
inline constexpr int QUIET_EXCHANGE = 10;         // what it may lose by exchange, centipawns a squared ply
inline constexpr int QUIET_EXCHANGE_PAWN = 3;     // and a pawn at least from this depth on, plies

// Pruning a capture by futility, and a capture or a quiet check by exchange
inline constexpr int CAPTURE_FUT_DEPTH = 8;       // futility acts below this depth, plies
inline constexpr int CAPTURE_FUT_BASE = 183;      // futility's margin at depth 0, centipawns
inline constexpr int CAPTURE_FUT_PLY = 186;       // more of it for each ply, centipawns
inline constexpr int CAPTURE_FUT_HIST = 60;       // more of it for 1024 points of capture history, centipawns
inline constexpr int CAPTURE_FUT_VICTIM[6] = {163, 610, 645, 997, 1983, 0};   // and for the victim, centipawns of eval
inline constexpr int CAPTURE_EXCHANGE = 69;       // what it may lose by exchange, centipawns a ply of depth
inline constexpr int CAPTURE_EXCHANGE_HIST = 9;   // more of that for 1024 points of capture history, centipawns

// The whole reduction, on top of the rank reduction, in 1024ths of a ply where the line gives no unit
inline constexpr int LMR_OFFSET = 696;            // added for every move
inline constexpr int LMR_RANK = 70;               // taken off for each legal move met, the move itself included
inline constexpr int LMR_CORRECTION = 655;        // taken off for each centipawn of the eval's correction, hundredths
inline constexpr int LMR_ON_PV = 3188;            // taken off on the PV
inline constexpr int LMR_PV_NODE = 986;           // taken off there too at a PV node itself
inline constexpr int LMR_HASH_ABOVE = 889;        // taken off there too where the hash value beats alpha
inline constexpr int LMR_HASH_DEEP = 834;         // taken off there too where the entry is as deep as the node
inline constexpr int LMR_HASH_DEEP_CUT = 933;     // and more of that at a cut node
inline constexpr int LMR_CUT = 4267;              // added at a cut node
inline constexpr int LMR_CUT_NO_HASH = 1031;      // added at a cut node without a hash move
inline constexpr int LMR_HASH_CAPTURE = 1057;     // added when the hash move is a capture
inline constexpr int LMR_CUTOFFS_2 = 257;         // added once two nodes at the child's ply have cut
inline constexpr int LMR_CUTOFFS_3 = 1061;        // added there too once three have
inline constexpr int LMR_CUTOFFS_ALL = 1154;      // added there too at an all node
inline constexpr int LMR_HASH_MOVE = 1909;        // taken off for the hash move where fewer have
inline constexpr int LMR_MAIN = 103;              // taken off for 1024 points of a quiet move's main history
inline constexpr int LMR_ONE_PLY = 223;           // and of its one-ply reply history
inline constexpr int LMR_TWO_PLY = 208;           // and of its two-ply reply history
inline constexpr int LMR_CAPTURE_HIST = 68;       // taken off for 1024 points of a capture's history
inline constexpr int LMR_HISTORY = 100;           // weight of those four, percent
inline constexpr int LMR_VICTIM[6] = {166, 622, 657, 1016, 2021, 0};   // taken off for the piece a capture takes
inline constexpr int LMR_VICTIM_WEIGHT = 100;     // weight of that, percent
inline constexpr int LMR_ALPHA_GAP = 384;         // added for each centipawn the eval lies below alpha, hundredths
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
inline constexpr int RESEARCH_SHALLOWER = 6;      // a ply shallower up to this far above it, centipawns

// A PV node after a move raised alpha
inline constexpr int RAISED_PLIES = 2;            // what its other moves lose, plies
inline constexpr int RAISED_MIN_DEPTH = 4;        // from this depth on, plies
inline constexpr int RAISED_MAX_DEPTH = 12;       // and below this one, plies

// The first search of a late quiet move at the root: how many plies shallower the depth and its rank make it
inline constexpr int ROOT_RANK = 3;               // once this many moves were searched before it
inline constexpr int ROOT_LOG = 32;               // factor of the logarithms of depth and rank
inline constexpr int ROOT_OFFSET = 2613;          // taken off their product, 1024ths of a ply

// How the histories learn from a cutoff, and from a PV node that ends in its window. The base of the bonus and of the
// penalty, before each table's own weight
inline constexpr int BONUS_PLY = 133;             // bonus for each ply of depth, points
inline constexpr int BONUS_OFFSET = 85;           // taken off it, points
inline constexpr int BONUS_MAX = 1379;            // the most the two give, points
inline constexpr int BONUS_HASH_MOVE = 378;       // added when the hash move cut, points
inline constexpr int BONUS_REFUTED = 354;         // added for the record of the move it refutes, thousandths of that
inline constexpr int BONUS_FAILED = 256;          // one part in this many more for each move that failed before
inline constexpr int PENALTY_PLY = 968;           // penalty for each ply of depth, points
inline constexpr int PENALTY_OFFSET = 235;        // taken off it, points
inline constexpr int PENALTY_MAX = 2244;          // the most the two give, points
// What each table takes of the two
inline constexpr int BONUS_MAIN = 201;            // main history, percent of the bonus
inline constexpr int BONUS_ONE_PLY = 29;          // one-ply reply table, percent of the bonus
inline constexpr int BONUS_TWO_PLY = 20;          // two-ply reply table, percent of the bonus
inline constexpr int BONUS_CAPTURE = 213;         // capture history, percent of the bonus
inline constexpr int PENALTY_MAIN = 260;          // main history, percent of the penalty
inline constexpr int PENALTY_FADE = 90;           // what each failed quiet move keeps of the last one's, percent
inline constexpr int PENALTY_ONE_PLY = 145;       // one-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_TWO_PLY = 98;        // two-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_CAPTURE = 206;       // capture history, percent of the penalty
inline constexpr int BONUS_PAWNS = 904;           // pawn history, thousandths of the main history's bonus
inline constexpr int PENALTY_PAWNS = 362;         // pawn history, thousandths of the main history's penalty
inline constexpr int REPLY_STEP = 100;            // weight of every step of the two reply tables here, percent
inline constexpr int REPLY_FIXED = 40;            // added to every step of the one-ply reply table, points
// The replies three, four and six plies after a move take these parts of every step of the two-ply reply table
inline constexpr int REPLY_THREE_PLY = 151;       // of REPLY_PARTS
inline constexpr int REPLY_FOUR_PLY = 257;        // of REPLY_PARTS
inline constexpr int REPLY_SIX_PLY = 203;         // of REPLY_PARTS
inline constexpr int REPLY_PARTS = 345;           // the parts of the whole step
// From a cutoff by the hash entry
inline constexpr int HASH_CUT_BONUS = 324;        // main history, points a ply of depth
inline constexpr int HASH_CUT_REPLY = 7;          // the one-ply reply table takes one part in this many of it
inline constexpr int HASH_CUT_TWO_PLY = 2;        // and the two-ply reply table this many parts of that
inline constexpr int HASH_CUT_PARTS = 3;          // of so many
// What a quiet move that is refuted early loses in the two reply tables, REPLY_FIXED included. By a hash cutoff:
inline constexpr int EARLY_RANK = 4;              // up to this place in its node, moves
inline constexpr int EARLY_ONE_PLY = 865;         // one-ply reply table, points
inline constexpr int EARLY_TWO_PLY = 611;         // two-ply reply table, points
// And by a search when it was its node's first beside a hash move, where the penalty stands at its most:
inline constexpr int FIRST_ONE_PLY = 584;         // one-ply reply table, points
inline constexpr int FIRST_TWO_PLY = 421;         // two-ply reply table, points

// From the change of the static eval a quiet move made
inline constexpr int EVAL_CHANGE_CP = 29;         // for each centipawn of the change, points
inline constexpr int EVAL_CHANGE_OFFSET = 1367;   // added to it, points
inline constexpr int EVAL_CHANGE_WEIGHT = 512;    // weight of the two, 1024ths
inline constexpr int EVAL_CHANGE_PAWNS = 1228;    // pawn history, thousandths of the main history's step
inline constexpr int EVAL_CHANGE_MIN = -149, EVAL_CHANGE_MAX = 138;   // the change counts between these, centipawns

// For the opponent's move that led to a node where every move failed low. Its weight:
inline constexpr int HELD_OFFSET = -235;          // to start with
inline constexpr int HELD_PLY = 59;               // for each ply of depth
inline constexpr int HELD_PLY_MAX = 431;          // the most that gives
inline constexpr int HELD_RECORD = 88;            // taken off for the move's record, thousandths of that
inline constexpr int HELD_LATE = 200;             // when it was its node's HELD_LATE_RANK-th legal move or later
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
inline constexpr int HELD_PAWNS = 802;            // pawn history, points for 10000 of it
inline constexpr int HELD_STEP = 100;             // weight of the four, percent
inline constexpr int HELD_CAPTURE = 1300;         // capture history when that move was a capture, points

// What the main history keeps of itself from one search to the next
inline constexpr int HISTORY_KEEP = 720;          // 1024ths
// What the histories of a new game start from, and the low-ply history every search
inline constexpr int START_MAIN = -11;            // main history, points
inline constexpr int START_CAPTURE = -1119;       // capture history, points
inline constexpr int START_REPLY = -302;          // the two reply tables, points
inline constexpr int START_PAWNS = -2581;         // pawn history, points
inline constexpr int START_LOW_PLY = 239;         // low-ply history, points

// The order of the quiet moves. How it reads the histories, beside the main one
inline constexpr int ORDER_ONE_PLY = 209;         // weight of the one-ply reply table, percent
inline constexpr int ORDER_TWO_PLY = 209;         // weight of the two-ply table and of the longer distances, percent
inline constexpr int ORDER_PAWNS = 114;           // weight of the pawn history, percent
// And what it adds for the move itself, in the histories' points: the worth of a piece that leaves the attack of a
// lesser one, taken off for one that enters it, and a fixed amount for a direct check
inline constexpr int ORDER_LESSER[6] = {0, 17800, 18800, 29070, 57830, 0};   // pawn to king
inline constexpr int ORDER_CHECK = 18670;         // for one that loses at most ORDER_CHECK_LOSS by exchange
inline constexpr int ORDER_CHECK_LOSS = 30;       // centipawns
// In check the main history and the one-ply reply table alone order the quiet moves, in qsearch too
inline constexpr int ORDER_EVASION = 418;         // weight of the reply table there, percent
// A quiet move whose sum lies below this waits until after the bad captures
inline constexpr int ORDER_LATE_QUIET = -16000;   // points

// The order of the captures, ProbCut's too, by the piece taken and the capture history, where a queen outweighs all that
// the history can say (known from Stockfish: VoyagerOne, 2022), and what one may lose by exchange for the two. One that
// loses more waits until after the quiet moves
inline constexpr int ORDER_VICTIM[6] = {2229, 8370, 8842, 13675, 27200, 0};   // for the piece taken, points
inline constexpr int GOOD_CAPTURE_VICTIM[6] = {32, 121, 128, 198, 395, 0};   // it may lose this for it, centipawns
inline constexpr int GOOD_CAPTURE_HIST = 15;      // and this for 1024 points of capture history, centipawns

// The captures search outside check. The count and futility spare a promotion, a recapture on the square of the
// opponent's last move and a capture that gives check
inline constexpr int QS_CAPTURES = 2;             // no other capture is searched after this many moves were, moves
inline constexpr int QS_FUT_BASE = 247;           // futility's margin beside CAPTURE_FUT_VICTIM, centipawns
inline constexpr int QS_FUT_EXCHANGE = 51;        // what the exchange must win of the gap left to alpha, percent
inline constexpr int QS_LOOSE_PLIES = 4;          // the exchange test loosens down to here, then takes no loss, plies
inline constexpr int QS_CAPTURE_STEP = 363;       // capture history for a cutoff, off for the captures before it, points

} // namespace luminex

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants. Each field is also a UCI spin option (see
// uci.cpp), so OpenBench SPSA can tune it directly.
struct SPSAParams {
    // Aspiration window initial half-size
    int aspiration_delta = 49;
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0),
    // and below 0 past QS_LOOSE_PLIES
    int qs_see_coeff     = 30;
    // Correction history update weight: min(corr_weight_max, depth + 1) / 256
    int corr_weight_max  = 15;

    // A main-search result replaces a same-key entry when its depth plus
    // this reaches the entry's (0 keeps only results as deep or deeper, and a
    // shallower search of the same position then loses its best move)
    int tt_store_slack = 7;
    // No extension once a path is this many quarters of the iteration's
    // depth long (0 = no cap): a line of checks and singular extensions
    // could otherwise keep the depth from falling
    int ext_path_cap = 10;
    // Where this frame differs from the one that the rules came from, to learn what the singular test misses in it: the plies
    // that an entry loses for each search since, the ply for a third check in a row, whether the plies that a reduction adds
    // share three with the extensions, and whether a singular test in which every move fails teaches the opponent's last move
    // and the correction
    int tt_age = 2, forced_ply = 1, gain_share = 1, test_holds = 0, test_corrects = 0;
    // Parts of the singular block and two rules that it may lean on, taken out (1), to learn which of them is worth less here
    // than where it came from: the tests at PV nodes, the third ply and the one for the node's other moves, the three plies off
    // where the hash move is not singular, the plies off a first move, the second search a ply deeper or shallower
    int ko_sing_pv = 0, ko_sing_ext = 0, ko_neg_ext = 0, ko_first = 0, ko_deeper = 0;
    // And two that a PV node may lack here: it opens its window also for a move whose scout reached beta, and its hash move
    // is not searched by qsearch alone while the entry was deeper than that
    int open_at_beta = 0, hash_tail = 0;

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
    {"AspirationDelta", &SPSAParams::aspiration_delta,    3,   100},
    {"QsSeeCoeff",      &SPSAParams::qs_see_coeff,        0,   200},
    {"CorrWeightMax",   &SPSAParams::corr_weight_max,     1,   128},
    {"TtStoreSlack",    &SPSAParams::tt_store_slack,      0,     8},
    {"ExtPathCap",      &SPSAParams::ext_path_cap,        0,    16},
    {"TtAge",           &SPSAParams::tt_age,              0,     8},
    {"ForcedPly",       &SPSAParams::forced_ply,          0,     1},
    {"GainShare",       &SPSAParams::gain_share,          0,     1},
    {"TestHolds",       &SPSAParams::test_holds,          0,     1},
    {"TestCorrects",    &SPSAParams::test_corrects,       0,     1},
    {"KoSingPv",        &SPSAParams::ko_sing_pv,          0,     1},
    {"KoSingExt",       &SPSAParams::ko_sing_ext,         0,     1},
    {"KoNegExt",        &SPSAParams::ko_neg_ext,          0,     1},
    {"KoFirst",         &SPSAParams::ko_first,            0,     1},
    {"KoDeeper",        &SPSAParams::ko_deeper,           0,     1},
    {"OpenAtBeta",      &SPSAParams::open_at_beta,        0,     1},
    {"HashTail",        &SPSAParams::hash_tail,           0,     1},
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
