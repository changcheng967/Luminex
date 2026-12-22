#pragma once

#include "types.h"

#include <cstdio>
#include <string>

namespace luminex {

// =====================================================================================================================
// The move loop's constants
// =====================================================================================================================

// What the move loops and the history tables run on, one constant a line, grouped by rule. Evals and exchanges are in
// centipawns, histories in points (at most 16368 either way) and reductions in 1024ths of a ply. A node is on the PV
// when it is a PV node or its hash entry came from one. search.cpp explains each rule where it acts.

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
inline constexpr int PENALTY_MAIN = 260;          // main history, percent of the penalty
inline constexpr int PENALTY_FADE = 90;           // what each failed quiet move keeps of the last one's, percent
inline constexpr int PENALTY_ONE_PLY = 145;       // one-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_TWO_PLY = 98;        // two-ply reply table, thousandths of the main history's
inline constexpr int PENALTY_CAPTURE = 206;       // capture history, percent of the penalty
inline constexpr int BONUS_PAWNS = 904;           // pawn history, thousandths of the main history's bonus
inline constexpr int PENALTY_PAWNS = 362;         // pawn history, thousandths of the main history's penalty
inline constexpr int REPLY_STEP = 100;            // weight of every step of the two reply tables here, percent
// The replies three, four and six plies after a move take these parts of every step of the two-ply reply table
inline constexpr int REPLY_THREE_PLY = 151;       // of REPLY_PARTS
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
inline constexpr int EVAL_CHANGE_PAWNS = 1228;    // pawn history, thousandths of the main history's step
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
inline constexpr int HELD_PAWNS = 802;            // pawn history, points for 10000 of it
inline constexpr int HELD_STEP = 100;             // weight of the four, percent
inline constexpr int HELD_CAPTURE = 1300;         // capture history when that move was a capture, points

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

// The order of the captures, by the piece taken and the capture history, and what one may lose by exchange for the two.
// One that loses more waits until after the quiet moves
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
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0),
    // and below 0 past QS_LOOSE_PLIES
    int qs_see_coeff     = 30;
    // Correction history update weight: min(corr_weight_max, depth + 1) / 256
    int corr_weight_max  = 15;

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
    {"CorrWeightMax",   &SPSAParams::corr_weight_max,     1,   128},
    {"NmpShallowMargin", &SPSAParams::nmp_shallow_margin, 0,  300},
    {"NmpShallowDepth", &SPSAParams::nmp_shallow_depth,   0,   12},
    {"TtStoreSlack",    &SPSAParams::tt_store_slack,      0,     8},
    {"ExtPathCap",      &SPSAParams::ext_path_cap,        0,    16},
    {"QueensRfp",       &SPSAParams::queens_rfp,       -200,   200},
    {"QueensProbcut",   &SPSAParams::queens_pc,        -200,   200},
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
