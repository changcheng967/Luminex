#pragma once

#include "types.h"

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants for SPSA optimization.
// The 25 fields from lmr_scale_quiet to corr_weight_max were tuned together by
// SPSA (80,000 games at 10+0.1); their defaults are its rounded final values.
// Each field is also a UCI spin option (see uci.cpp), so OpenBench SPSA can
// tune it directly. A spsa_params.txt in the working directory (the first 7
// integers, one per line, in field order) is read once at startup; UCI options
// set afterwards take precedence. Missing file -> defaults.
#include <cstdio>
#include <string>

struct SPSAParams {
    // LMR reduction scale (reduction = scale^2 * ln(depth) * ln(moves) / 1024)
    int lmr_scale_quiet  = 30;
    // Null-move pruning reduction base: R = nmp_base + depth / 3 + min(margin / 200, 3)
    int nmp_base         = 6;
    // Razoring: prune if eval + razor_base + depth^2 * razor_coeff < alpha
    int razor_base       = 285;
    int razor_coeff      = 57;
    // Reverse futility (static null move): prune if eval - rev_fut_coeff * depth >= beta
    int rev_fut_coeff    = 90;
    // Aspiration window initial half-size
    int aspiration_delta = 41;
    // Singular extension margin: sBeta = tt_value - depth * _singular_margin / 320
    int _singular_margin = 201;

    static constexpr int COUNT = 7;  // fields read from and written to spsa_params.txt

    // Reverse futility: extra margin when neither side's eval trend helps us
    int rfp_not_improving = 26;
    // Futility (quiet moves, depth <= 5): prune if eval + depth * fut_coeff
    // + (improving ? fut_improving : fut_base) < alpha
    int fut_coeff        = 134;
    int fut_base         = 101;
    int fut_improving    = 27;
    // Late move pruning, in hundredths of a move: the count is
    // (lmp_base + 100 if improving + depth^2 * lmp_coeff) / 100
    int lmp_base         = 233;
    int lmp_coeff        = 94;
    // ProbCut: rbeta = beta + probcut_margin
    int probcut_margin   = 132;
    // Null-move R: the depth term is depth * 100 / nmp_depth_div, the eval
    // term min((eval - beta) / nmp_eval_div, 3)
    int nmp_depth_div    = 289;
    int nmp_eval_div     = 214;
    // LMR: history adjustment = clamp(history / lmr_hist_div, -3, 3); the
    // cut-node and ttPv adjustments are in 1024ths of a ply
    int lmr_hist_div     = 3894;
    int lmr_cut_node     = 1021;
    int lmr_ttpv         = 2101;
    // Double singular extension when the verification fails by more than
    // depth * dext_margin / 16
    int dext_margin      = 16;
    // History bonus: min(quad * d^2 + lin * d - offset, 8192); the malus is
    // its negative
    int hist_bonus_quad  = 21;
    int hist_bonus_lin   = 206;
    int hist_bonus_offset = 125;
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0)
    int qs_see_coeff     = 50;
    // Correction history update weight: min(corr_weight_max, depth + 1) / 256
    int corr_weight_max  = 15;

    // Null-move pruning at depth <= nmp_shallow_depth needs the static eval
    // at least nmp_shallow_margin above beta (deeper: at beta)
    int nmp_shallow_margin = 57;
    int nmp_shallow_depth  = 5;

    // A main-search result replaces a same-key entry when its depth plus
    // this reaches the entry's (0 keeps only results as deep or deeper, and a
    // shallower search of the same position then loses its best move)
    int tt_store_slack = 3;
    // No extension once a path is this many quarters of the iteration's
    // depth long (0 = no cap): a line of checks and singular extensions
    // could otherwise keep the depth from falling
    int ext_path_cap = 8;
    // Futility at the child's depth: a late quiet move is not made when alpha - (eval + the child's reverse-futility
    // margin at its reduced depth) reaches this many centipawns, i.e. when the child would leave on entry anyway.
    // At 75 it skips ~5.7% of all nodes at ~0.8 missed cuts per 1000 skipped moves. Never below 0: the skipped
    // move's bound, eval plus the child's margin, is then at most alpha. Below 0 it can exceed beta, and the node
    // claims a cutoff that no searched move made.
    int child_fut_margin = 75;
    // Quiet SEE pruning at the child's depth: a late quiet move whose static exchange is below its child depth
    // band's threshold, in centipawns, is not made (bands: child depth <= 1, 2, 3, 4-5, 6-8; a deeper child is never
    // pruned this way).
    int quiet_see1 = -50, quiet_see2 = -50, quiet_see3 = -150, quiet_see4 = -250, quiet_see5 = -600;
    // Capture SEE pruning at shallow depth: at a non-PV node of depth 1 / 2, a losing capture that gives no check is
    // not made when its static exchange is below this many centipawns; deeper nodes search every capture.
    int capture_see1 = -150, capture_see2 = -200;
    // Threat switches (0 = off), screened together in a factorial round. A move "makes a threat" when, from its new
    // square, the moved piece attacks an enemy piece (not the king) worth more than itself or one no enemy piece
    // defends. Our move shadows found such moves among the refutations a shallow node missed, and the static eval
    // off by +14 cp (one piece of the side to move under threat) and +54 (two or more) against a depth-8 search.
    //   LmrThreat: a quiet move that makes a threat is reduced a ply less.
    //   ThreatOrder: a quiet move that makes a threat is ordered as if its history were 10,000 higher.
    //   ThreatStandPat: qsearch's stand-pat adds the measured +14 / +54 cp when pieces of the side to move are under
    //     threat (attacked by a cheaper piece, or attacked and undefended).
    //   ThreatExtD1: at a node of depth 1, a quiet move that makes a threat is searched a ply deeper (not by qsearch).
    //   LmpRescue: at a node of depth 1 where late move pruning skips the remaining quiet moves, the two of them that
    //     make a threat with the best ordering scores are searched, past every pruning rule, before the node fails low.
    int lmr_threat = 0, threat_order = 0, threat_stand_pat = 0, threat_ext_d1 = 0, lmp_rescue = 0;
    // Round 2 (0 = off):
    //   ThreatEvalBias: the main search's static eval adds the same measured bias (+14 / +54 cp), so every rule that
    //     reads the eval (reverse futility, razoring, the null move, futility, LMR) sees it.
    //   NmpThreat: no null move when a piece of the side to move under threat is worth more than eval - beta: the
    //     opponent's free move takes it and the null search fails low, wasting its nodes.
    //   ThreatRespLmr: with a piece of the side to move under threat, a quiet move that neither moves a threatened
    //     piece, nor makes a threat, nor gives check is reduced a ply more.
    //   ForkExt: a move that does not lose its piece (static exchange >= 0) and whose piece then attacks two enemy
    //     pieces each dearer than it or undefended (a check counts as one) is searched a ply deeper.
    //   LmpRescueD2: LmpRescue at nodes of depth 2 as well.
    int threat_eval_bias = 0, nmp_threat = 0, threat_resp_lmr = 0, fork_ext = 0, lmp_rescue_d2 = 0;
    // ThreatMapFast: the switches' move tests (makes a threat, makes two) read squares found once a node instead of
    // testing each move (search.cpp, threat_map_build: the same tests but for lines the move itself opens or closes)
    int threat_map_fast = 0;
    // Round 3, the other tactical patterns (0 = off):
    //   ForkOrder: a quiet move that attacks two targets (dearer or undefended enemy pieces) is ordered earlier.
    //   ForkExtNp: ForkExt with enemy pawns never targets (forks of pieces only).
    //   PinLmr: a quiet bishop, rook or queen move that pins (an enemy piece with its king, or a dearer piece, behind
    //     it on the line) is reduced a ply less.
    //   DiscLmr: a quiet move that uncovers our bishop's, rook's or queen's attack on a dearer or undefended enemy piece
    //     is reduced a ply less.
    int fork_order = 0, fork_ext_np = 0, pin_lmr = 0, disc_lmr = 0;
    // Round 4, search where the eval or the position is sharpest (0 = off):
    //   QueenLmr: with both queens on and at least 8 pieces besides kings and pawns (our net's weakest class, the
    //     queen middlegame: AUC ~0.82 in every net), quiet moves are reduced a ply less.
    //   PasserLmr: a quiet push of a passed pawn to the 5th or 6th rank is reduced a ply less.
    //   KingZoneLmr: a quiet piece move that newly attacks the enemy king or a square next to it is reduced a ply less.
    //   DefendOrder: with a piece of ours attacked and undefended (and no cheaper piece attacking it), a quiet move
    //     that defends it is ordered earlier.
    int queen_lmr = 0, passer_lmr = 0, king_zone_lmr = 0, defend_order = 0;
    // Round 5, quiet moves judged by what the eval says they change (0 = off): at nodes of depth >= 7 (EvalOrder,
    // EvalLmr) or >= 11 (EvalOrderDeep), each quiet move's eval change (the child's raw static eval, our side's view,
    // less this node's) is found once; EvalOrder / EvalOrderDeep add 150 a cp of it (clamped to 300 cp) to the move's
    // ordering score, EvalLmr reduces a move that gains 40 cp or more a ply less and one that loses 120 or more a ply
    // more.
    int eval_order = 0, eval_order_deep = 0, eval_lmr = 0;
    // Round 6, the eval change's best form (0 = off): EvalOrder5 / EvalOrder9 order by it from depth 5 / 9 as well;
    // EvalOrderW2 doubles its ordering weight, EvalOrderHalf halves it; EvalOrderNoHist drops the history from the score
    // wherever it orders; EvalLmrDeep is EvalLmr from depth 11 only. QueenMoveLmr: a quiet queen move a ply less (in our
    // games against Stockfish's search on our eval, our queen moves were misjudged most: 17% of them v 11-14%).
    int eval_order5 = 0, eval_order9 = 0, eval_order_w2 = 0, eval_order_half = 0, eval_order_nohist = 0,
        eval_lmr_deep = 0, queen_move_lmr = 0;

    // Load from file (COUNT ints, one per line, in field order). Returns true if loaded.
    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        int* p[COUNT] = {&lmr_scale_quiet, &nmp_base, &razor_base, &razor_coeff,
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
        std::fprintf(f, "%d\n%d\n%d\n%d\n%d\n%d\n%d\n",
                     lmr_scale_quiet, nmp_base, razor_base, razor_coeff,
                     rev_fut_coeff, aspiration_delta, _singular_margin);
        std::fclose(f);
    }

    // Global instance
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
    // A switch: any value above 0 sets the field to 1 (on), any other to 0. Its range is wide so that an OpenBench
    // SPSA run can flip it every game pair (theta 0 +- c 100), which makes the run a factorial of the switches.
    bool on_off = false;
};

inline constexpr SPSAOption SPSA_OPTIONS[] = {
    {"LmrScale",        &SPSAParams::lmr_scale_quiet,    20,    70},
    {"NmpBase",         &SPSAParams::nmp_base,            2,     6},
    {"RazorBase",       &SPSAParams::razor_base,        150,   500},
    {"RazorCoeff",      &SPSAParams::razor_coeff,        30,   120},
    {"RfpCoeff",        &SPSAParams::rev_fut_coeff,      60,   160},
    {"AspirationDelta", &SPSAParams::aspiration_delta,   20,   100},
    {"SingularMargin",  &SPSAParams::_singular_margin,  100,   400},
    {"RfpNotImproving", &SPSAParams::rfp_not_improving,   0,   100},
    {"FutCoeff",        &SPSAParams::fut_coeff,          50,   300},
    {"FutBase",         &SPSAParams::fut_base,            0,   250},
    {"FutImproving",    &SPSAParams::fut_improving,       0,   200},
    {"LmpBase",         &SPSAParams::lmp_base,           50,   600},
    {"LmpCoeff",        &SPSAParams::lmp_coeff,          25,   300},
    {"ProbcutMargin",   &SPSAParams::probcut_margin,     50,   400},
    {"NmpDepthDiv",     &SPSAParams::nmp_depth_div,     150,   800},
    {"NmpEvalDiv",      &SPSAParams::nmp_eval_div,       50,   600},
    {"LmrHistDiv",      &SPSAParams::lmr_hist_div,     1024, 16384},
    {"LmrCutNode",      &SPSAParams::lmr_cut_node,        0,  3072},
    {"LmrTtPv",         &SPSAParams::lmr_ttpv,            0,  4096},
    {"DoubleExtMargin", &SPSAParams::dext_margin,         0,    64},
    {"HistBonusQuad",   &SPSAParams::hist_bonus_quad,     0,    64},
    {"HistBonusLin",    &SPSAParams::hist_bonus_lin,      0,   400},
    {"HistBonusOffset", &SPSAParams::hist_bonus_offset,   0,   400},
    {"QsSeeCoeff",      &SPSAParams::qs_see_coeff,        0,   200},
    {"CorrWeightMax",   &SPSAParams::corr_weight_max,     1,   128},
    {"NmpShallowMargin", &SPSAParams::nmp_shallow_margin, 0,  300},
    {"NmpShallowDepth", &SPSAParams::nmp_shallow_depth,   0,   12},
    {"TtStoreSlack",    &SPSAParams::tt_store_slack,      0,     8},
    {"ExtPathCap",      &SPSAParams::ext_path_cap,        0,    16},
    {"ChildFutMargin",  &SPSAParams::child_fut_margin,    0,  1000},
    // -1000 never prunes: a quiet move loses at most the queen
    {"QuietSee1",       &SPSAParams::quiet_see1,      -1000,     0},
    {"QuietSee2",       &SPSAParams::quiet_see2,      -1000,     0},
    {"QuietSee3",       &SPSAParams::quiet_see3,      -1000,     0},
    {"QuietSee4",       &SPSAParams::quiet_see4,      -1000,     0},
    {"QuietSee5",       &SPSAParams::quiet_see5,      -1000,     0},
    // -1000 never prunes: a capture loses at most the queen less what it takes
    {"CaptureSee1",     &SPSAParams::capture_see1,    -1000,     0},
    {"CaptureSee2",     &SPSAParams::capture_see2,    -1000,     0},
    {"LmrThreat",       &SPSAParams::lmr_threat,     -10000, 10000, true},
    {"ThreatOrder",     &SPSAParams::threat_order,   -10000, 10000, true},
    {"ThreatStandPat",  &SPSAParams::threat_stand_pat, -10000, 10000, true},
    {"ThreatExtD1",     &SPSAParams::threat_ext_d1,  -10000, 10000, true},
    {"LmpRescue",       &SPSAParams::lmp_rescue,     -10000, 10000, true},
    {"ThreatEvalBias",  &SPSAParams::threat_eval_bias, -10000, 10000, true},
    {"NmpThreat",       &SPSAParams::nmp_threat,     -10000, 10000, true},
    {"ThreatRespLmr",   &SPSAParams::threat_resp_lmr, -10000, 10000, true},
    {"ForkExt",         &SPSAParams::fork_ext,       -10000, 10000, true},
    {"LmpRescueD2",     &SPSAParams::lmp_rescue_d2,  -10000, 10000, true},
    {"ThreatMapFast",   &SPSAParams::threat_map_fast, -10000, 10000, true},
    {"ForkOrder",       &SPSAParams::fork_order,     -10000, 10000, true},
    {"ForkExtNp",       &SPSAParams::fork_ext_np,    -10000, 10000, true},
    {"PinLmr",          &SPSAParams::pin_lmr,        -10000, 10000, true},
    {"DiscLmr",         &SPSAParams::disc_lmr,       -10000, 10000, true},
    {"QueenLmr",        &SPSAParams::queen_lmr,      -10000, 10000, true},
    {"PasserLmr",       &SPSAParams::passer_lmr,     -10000, 10000, true},
    {"KingZoneLmr",     &SPSAParams::king_zone_lmr,  -10000, 10000, true},
    {"DefendOrder",     &SPSAParams::defend_order,   -10000, 10000, true},
    {"EvalOrder",       &SPSAParams::eval_order,     -10000, 10000, true},
    {"EvalOrderDeep",   &SPSAParams::eval_order_deep, -10000, 10000, true},
    {"EvalLmr",         &SPSAParams::eval_lmr,       -10000, 10000, true},
    {"EvalOrder5",      &SPSAParams::eval_order5,    -10000, 10000, true},
    {"EvalOrder9",      &SPSAParams::eval_order9,    -10000, 10000, true},
    {"EvalOrderW2",     &SPSAParams::eval_order_w2,  -10000, 10000, true},
    {"EvalOrderHalf",   &SPSAParams::eval_order_half, -10000, 10000, true},
    {"EvalOrderNoHist", &SPSAParams::eval_order_nohist, -10000, 10000, true},
    {"EvalLmrDeep",     &SPSAParams::eval_lmr_deep,  -10000, 10000, true},
    {"QueenMoveLmr",    &SPSAParams::queen_move_lmr, -10000, 10000, true},
};

inline const SPSAOption* find_spsa_option(const std::string& name) {
    for (const SPSAOption& o : SPSA_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}
