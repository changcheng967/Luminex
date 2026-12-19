#pragma once

#include "types.h"

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants for SPSA optimization.
// The fields from lmr_scale_quiet to corr_weight_max were tuned together by
// SPSA at 10+0.1. Their defaults are its rounded final values unless a later
// tuning moved them.
// Each field is also a UCI spin option (see uci.cpp), so OpenBench SPSA can
// tune it directly. A spsa_params.txt in the working directory (the first 7
// integers, one per line, in field order) is read once at startup. UCI options
// set afterwards take precedence. A missing file gives the defaults.
#include <cstdio>
#include <string>

struct SPSAParams {
    // LMR reduction scale (reduction = scale^2 * ln(depth) * ln(moves) / 1024)
    int lmr_scale_quiet  = 31;
    // Null-move pruning reduction base: R = nmp_base + the depth and eval terms below
    int nmp_base         = 7;
    // Razoring: prune if eval + razor_base + depth^2 * razor_coeff < alpha
    int razor_base       = 285;
    int razor_coeff      = 57;
    // Reverse futility (static null move): prune if eval - rev_fut_coeff * depth >= beta
    int rev_fut_coeff    = 74;
    // Aspiration window initial half-size
    int aspiration_delta = 49;
    // Singular extension margin: sBeta = tt_value - depth * _singular_margin / 320. Round 13 centres every factorial
    // constant at round 12's bundle (test 545): this margin 30 wider, the TT depth slack a ply tighter, the check
    // extension's exchange floor 60, the shallower re-search band 6 wider, the sibling margin's reduction -128 and the
    // reduction depth 4 (main: 201, 3, 0, 8, 0, 3). Branch located13 moves fifteen defaults to the optima the two
    // rounds' slopes locate (rounds 12 and 13, tests 543 and 546): this margin 255
    int _singular_margin = 255;

    static constexpr int COUNT = 7;  // fields read from and written to spsa_params.txt

    // Reverse futility: extra margin when neither side's eval trend helps us
    int rfp_not_improving = 26;
    // Late move pruning, in hundredths of a move: the count is
    // (lmp_base + 100 if improving + depth^2 * lmp_coeff) / 100
    int lmp_base         = 193;
    int lmp_coeff        = 94;
    // ProbCut: rbeta = beta + probcut_margin
    int probcut_margin   = 179;
    // Null-move R: the depth term is depth * 100 / nmp_depth_div, the eval
    // term min((eval - beta) / nmp_eval_div, 3)
    int nmp_depth_div    = 239;
    int nmp_eval_div     = 214;
    // LMR: history adjustment = clamp(history / lmr_hist_div, -3, 3). The
    // cut-node and ttPv adjustments are in 1024ths of a ply
    int lmr_hist_div     = 7894;
    int lmr_cut_node     = 1021;
    int lmr_ttpv         = 2101;
    // Double singular extension when the verification fails by more than
    // depth * dext_margin / 16
    int dext_margin      = 16;
    // History bonus: min(quad * d^2 + lin * d - offset, 8192). The malus is
    // its negative
    int hist_bonus_quad  = 15;
    int hist_bonus_lin   = 326;
    int hist_bonus_offset = 58;
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0)
    int qs_see_coeff     = 35;
    // Correction history update weight: min(corr_weight_max, depth + 1) / 256
    int corr_weight_max  = 15;

    // Null-move pruning at depth <= nmp_shallow_depth needs the static eval
    // at least nmp_shallow_margin above beta (deeper: at beta)
    int nmp_shallow_margin = 57;
    int nmp_shallow_depth  = 5;

    // A main-search result replaces a same-key entry when its depth plus
    // this reaches the entry's (0 keeps only results as deep or deeper, and a
    // shallower search of the same position then loses its best move)
    int tt_store_slack = 6;
    // No extension once a path is this many quarters of the iteration's
    // depth long (0 = no cap): a line of checks and singular extensions
    // could otherwise keep the depth from falling
    int ext_path_cap = 10;
    // Futility at the child's depth: a late quiet move is not made when alpha - (eval + the child's reverse-futility
    // margin at its reduced depth) reaches this many centipawns, i.e. when the child would leave on entry anyway.
    // Never below 0: the skipped move's bound, eval plus the child's margin, is then at most alpha. Below 0 it can
    // exceed beta, and the node claims a cutoff that no searched move made.
    int child_fut_margin = 75;
    // Quiet SEE pruning at the child's depth: a late quiet move whose static exchange is below its child depth
    // band's threshold, in centipawns, is not made (bands: child depth <= 1, 2, 3, 4-5, 6-8, while a deeper child
    // is never pruned this way).
    int quiet_see1 = -50, quiet_see2 = -50, quiet_see3 = -150, quiet_see4 = -250, quiet_see5 = -600;
    // Capture SEE pruning at shallow depth: at a non-PV node of depth 1 / 2, a losing capture that gives no check is
    // not made when its static exchange is below this many centipawns. Deeper nodes search every capture.
    int capture_see1 = 0, capture_see2 = -200;

    // Round 8 (measurement branch): the search rules' constants that no tuning has moved, each at the value main
    // hard-codes. The LMR terms are in 1024ths of a ply and join the reduction before its division, which at these
    // whole-ply defaults gives main's reductions exactly.
    int lmr_not_improving = 346, lmr_deep_worsening = 1024, lmr_tt_move = -1024, lmr_killer = -1024;
    int lmr_check = -1024, lmr_promo = -1024, lmr_pawn7 = -1024, lmr_castle = -1024;
    int lmr_tt_capture = 1024, lmr_recapture = 855;
    int triple_ext_margin = 48;      // triple singular extension below sBeta - depth * this / 16
    int research_up_base = 64;       // re-search a ply deeper above best_value + base + per_depth * depth
    int research_up_depth = 8;
    int research_down = 29;          // a ply shallower below alpha + this
    int iir_depth = 4, iir_cut_depth = 5;
    int singular_depth = 7, singular_tt_slack = 4;
    int probcut_depth = 4, probcut_reduction = 5;
    int check_ext_see = 123;
    int hind_up = 3, hind_down = -1, hind_down_eval = 195;
    int lmp_improving = 100;
    int losing_cap_reduction = 3;
    int rfp_depth = 9;
    int nmp_verify_depth = 14;
    int forced_line_plies = 3;
    int r8_null = 0;                 // read by nothing: the factorial's noise floor
    // Sibling margin (new, 0 = main): a quiet move's reduction grows by this many 1024ths of a ply for every 64 cp
    // the moves searched before it fail below alpha (at most 512 cp). Fail-soft leaves make that margin informative.
    int sib_lmr = -521;
    // Round 12 (0 = the search as it is), the same margin for pruning: late move pruning keeps sib_lmp / 1024 fewer
    // of its moves once the searched moves fail 512 cp or more below alpha (in proportion below that), and child
    // futility judges a late quiet move by its eval moved sib_fut / 1024 of the way down to the best value the
    // searched moves reached, when that lies below the eval (the bound a pruned move claims stays eval-based).
    // Round 12 read sib_fut's +256 arm 14.5 below its -256 arm, so round 13 centres it at -128 (less pruning there),
    // where its contrast compares 0 with -256
    int sib_lmp = 0, sib_fut = -176;
    // Round 13 (0 = the search as it is): splits by whether both sides still have a queen, where 82% of our first
    // errors of a pawn or more fell (game forensics of 11-23) and the net separates clear edges from draws worst
    // (AUC 0.818 with both queens, 0.922 without). In 1024ths of a ply: a quiet move's reduction at a node with both
    // queens on, and a quiet queen move's (our worst move class, 17.3% of them erred). In centipawns: the reverse
    // futility margin and the child futility margin with both queens on
    int q_lmr = -256, qq_lmr = 0, q_rfp = -24, q_fut = 0;
    // Round 15 (0 = the search as it is): with both queens on, the razoring margin in centipawns, the null move's
    // reduction in plies and the late move pruning count in hundredths of a move. The sibling margin (how far below
    // alpha the searched moves failed, min(alpha - best searched, 512) / 64) moving the quiet SEE threshold by
    // sib_see centipawns a unit and the history pruning threshold by sib_hist percent a unit
    int q_razor = 0, q_nmp = 0, q_lmp = 159, sib_see = 0, sib_hist = 0;
    // Round 15 switches (0 = the search as it is), textbook techniques the search lacks: quiet checks at qsearch's
    // first ply, a recapture extension at PV nodes and a pawn push to the seventh rank extension
    int r15_qs_checks = 1, r15_recap_ext = 0, r15_pawn7_ext = 0;
    // Round 15 (0 = the search as it is): a non-PV node's expected type from its own hash entry's bound (lower = cut,
    // upper = all), with both queens on the ProbCut margin and the singular margin in their units and the root's
    // aspiration window in centipawns, and the late move pruning count at expected-ALL nodes in hundredths of a move
    // (fewer moves above 0)
    int r15_tt_label = 0, q_pc = 73, q_sing = 0, q_asp = 0, all_lmp = 0;
    // Round 15 switches (0 = the search as it is): each move-level pruning rule (late move pruning, history pruning,
    // child futility, quiet SEE, losing-capture SEE) also at PV nodes. The predictor comparison of 12-16 (our probe v
    // the hybrid's Stockfish on 1,000 positions) found our PV nodes of depth 1 to 9 search about 26 moves without a
    // cutoff where the hybrid's search 2 to 11
    int r15_pv_lmp = 0, r15_pv_hist = 0, r15_pv_fut = 0, r15_pv_see = 0, r15_pv_capsee = 0;
    // Round 15 switches (0 = the search as it is), futility at the frontier as the chessprogramming wiki describes it,
    // in the form of our child futility: the quiet rule also when the child is qsearch (child depth 0, where the
    // child's stand pat plays the part of its reverse futility), and captures too when even the captured piece (in
    // the net's units, 2.5 times the exchange values) cannot lift the eval past alpha by the child's margin. The
    // comparison found our nodes of depth 1 to 2 that end without a cutoff searching twice the hybrid's moves
    int r15_fut_d0 = 0, r15_cap_fut = 0;
    // Round 15 switch (0 = the search as it is): two plies more reduction for the later moves of expected cut nodes
    // of depth 6 and more. The reduction profile of 12-17 found the hybrid's Stockfish reducing those moves 4.3 to 5
    // plies where we reduce 1.4 to 3.4, with the same share of them beating alpha in the end
    int r15_cut_deep = 0;
    // Round 15 switch (0 = the search as it is): no internal iterative reduction at expected ALL nodes. The same
    // profile found our first move at those nodes searched 0.7 to 0.8 plies shallower than the hybrid's, which keeps
    // them at full depth
    int r15_iir_no_all = 0;
    // Round 16 (0 = the search as it is), with both queens on: the losing-capture SEE thresholds in centipawns, the
    // history pruning threshold in percent, the check extension's exchange bar in centipawns, the depth internal
    // iterative reduction starts at in plies, the cut-node reduction in 1024ths of a ply, and the double extension's
    // margin and the re-search band's lower edge in their units. Round 15's queen splits of ProbCut and late move
    // pruning read +3.3 and +2.5
    int q_capsee = 0, q_hist = 0, q_chkext = 0, q_iir = 0, q_cut = 0, q_dext = 0, q_redown = 0;
    // Round 16 switches (0 = the search as it is). At qsearch's first ply, quiet checks that lose up to a pawn by
    // exchange too. Quiet checks at qsearch's second ply as well (the chessprogramming wiki's checks in the first
    // plies of quiescence). Internal iterative deepening (the wiki's) at expected cut nodes of depth 8 or more without
    // a hash move, in place of the reduction there: the comparison of 12-16 found a hash move at 18.4% of our nodes
    // and 22.6% of the hybrid's. The Botvinnik-Markoff extension as the wiki describes it: a node whose null move is
    // refuted by the same move that refuted the null move two plies up is a ply deeper. A second ply of internal
    // iterative reduction at expected ALL nodes of depth 8 or more, where round 15 read the first ply worth 4.6
    int r16_qs_check_sac = 0, r16_qs_checks2 = 0, r16_iid_cut = 0, r16_bm_ext = 0, r16_iir_all2 = 0;
    // Round 17 (0 = the search as it is), splits by the moving piece: a quiet move's reduction in 1024ths of a ply
    // for a king move outside check (castling apart), a rook move, a knight or bishop move and a pawn move short of
    // the seventh rank (the forensics of 11-23 rated our quiet queen, rook and king moves the most error-prone of all
    // move classes). For a quiet queen move: the history pruning
    // threshold in percent, the child futility margin and the quiet SEE threshold in centipawns
    int lmr_king = 0, lmr_rook = 0, lmr_minor = 0, lmr_pawn = 0, qq_hist = 0, qq_fut = 0, qq_see = 0;
    // Round 17 (0 = the search as it is), splits for endings of 12 men or fewer, where a centipawn means less (the
    // phase data of 12-07: a score's odds stretch from about 530 cp at 17 to 32 men to 686 at 12 and 1,112 at 8):
    // the reverse futility, child futility and razoring margins in centipawns, the null move's reduction in plies, a
    // quiet move's reduction in 1024ths of a ply and the late move pruning count in hundredths of a move
    int eg_rfp = -50, eg_fut = -50, eg_razor = 0, eg_nmp = 0, eg_lmr = 0, eg_lmp = 0;
    // Round 17, the hand-set move ordering constants no factorial has priced (the ordering fit of 12-12 found several
    // too large or of the wrong sign). For quiet moves: the counter move's bonus, a piece leaving a pawn's attack, a
    // move next to the enemy king, the centre table in percent, a pawn push attacking a piece, a pawn or knight
    // check, the low-ply history's weight in percent and the eval change's weight a centipawn. For captures: a
    // check's bonus and the exchange bar of a good capture (searched before the quiet moves). Round 18 centres that
    // bar at -50 with a step of 50, so its arms are 0 and -100: round 17's arm of +100 filed every even trade after
    // the quiet moves and read 20 below. At the gate the centre searched exactly as a bar of 0 on all 114 positions,
    // and the arm of -100 changed 91 of them
    int ord_counter = 20000, ord_escape = 15000, ord_kzone = 3000, ord_center = 100, ord_pawn_threat = 2000;
    int ord_check = 5000, ord_low_ply = 100, ord_eval_chg = 225, ord_cap_check = 200000, good_cap_see = -50;
    // Round 17 switch (0 = the search as it is): reverse futility returns the eval less its margin, as the
    // chessprogramming wiki's form does, instead of the eval
    int r17_rfp_cpw = 0;
    // Round 18, the hand-set depth gates and sizes no factorial has priced, each at the value the search had: razoring
    // up to razor_depth, the null move from nmp_min_depth and its early verification with few pieces from
    // nmp_piece_verify, internal iterative deepening from iid_depth at iid_red plies less at PV nodes, late move pruning
    // up to lmp_depth, child futility and quiet SEE pruning up to child depths fut_depth and qsee_depth, losing-capture
    // SEE pruning up to capsee_depth, LMR from depth lmr_min_depth and from move lmr_pv_moves at PV nodes, eval-change
    // ordering with fresh evals from eo_depth and from hash entries from eo_hash_depth, the singular verification at
    // sing_ver / 16 of the depth less one, the negative extension, the extensions a node may add, the aspiration
    // window's growth in 1024ths of itself, qsearch's depth cap outside check and its delta margin in centipawns, and
    // the depths the recapture reduction term and the forcing-line extension start at
    int recap_depth = 4, forced_depth = 4;
    int razor_depth = 4, nmp_min_depth = 2, nmp_piece_verify = 6, iid_depth = 4, iid_red = 2, lmp_depth = 8;
    int fut_depth = 8, qsee_depth = 8, capsee_depth = 2, lmr_min_depth = 3, lmr_pv_moves = 3, eo_depth = 11;
    int eo_hash_depth = 7, sing_ver = 8, sing_neg_ext = -2, ext_cap = 3, asp_growth = 512, qs_depth_cap = 4;
    int delta_margin = 200;
    // Round 18 switch (0 = the search as it is): enhanced transposition cutoffs as the chessprogramming wiki describes
    // them, at non-PV nodes of depth 6 or more before the quiet moves are searched: a quiet move whose child's hash
    // entry already proves, at least as deep as a full-depth search of it, that it beats beta cuts the node unsearched
    int r18_etc = 0;
    // Round 13: the extension of a cut node's TT move whose singular test failed short of beta (-1 = the search as
    // it is). Late-move cut labels put more nodes under it
    int sing_cut_ext = -3;
    // Round 11 switches (0 = the search as it is): draws return their value, a null move refuted by a mate extends
    // the node, a node in check with one legal reply is a ply deeper, ProbCut's exchange threshold in exchange units.
    // Round 12: the singular test at PV nodes, a singular TT move there a ply deeper and nothing else. The root's
    // static eval in its stack entry, so the improving and worsening tests of plies 0 to 3 read it and the reduction
    // terms whose eval lies before the root are skipped (test 537's RootEval 2). The low-ply history for plies 0 to 3
    // by from and to squares, moved down two plies a search (test 538's fix)
    int r9_draw_soft = 1, r9_mate_threat = 0, r9_one_reply = 0, r12_sing_pv1 = 0, r12_root_eval = 1;
    int r12_low_ply = 0;
    // Round 12: the children of a cut node's later moves searched as cut nodes (chessprogramming wiki's node types:
    // a cut node whose first move did not cut is acting as an all node, whose children are cut nodes)
    int r12_late_cut = 1;            // round 13's centre: on
    // Round 12: a singular node keeps its depth (its other moves are not searched a ply deeper) and the TT move takes
    // its whole extension. Deleting the node-wide ply cost 1.64 on the fail-hard qsearch (test 510), where singular
    // verdicts were 2.3 times rarer
    int r12_no_sing_depth = 0;
    // Round 13 (0 = the search as it is): the counter-move and continuation tables halved at each search as the main
    // history is, and the null move's verification searched as a cut node
    int r13_age_cont = 0, r13_null_verify_cut = 0;
    int r10_pc_see_units = 0;
    int hist_prune_scale = 100;      // history pruning's thresholds, in percent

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
};

inline constexpr SPSAOption SPSA_OPTIONS[] = {
    {"LmrScale",        &SPSAParams::lmr_scale_quiet,    20,    70},
    {"NmpBase",         &SPSAParams::nmp_base,            2,     9},
    {"RazorBase",       &SPSAParams::razor_base,        150,   500},
    {"RazorCoeff",      &SPSAParams::razor_coeff,        30,   120},
    {"RfpCoeff",        &SPSAParams::rev_fut_coeff,      30,   160},
    {"AspirationDelta", &SPSAParams::aspiration_delta,   20,   100},
    {"SingularMargin",  &SPSAParams::_singular_margin,  100,   400},
    {"RfpNotImproving", &SPSAParams::rfp_not_improving,   0,   100},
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
};

inline const SPSAOption* find_spsa_option(const std::string& name) {
    for (const SPSAOption& o : SPSA_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}

// Round 8 (measurement branch): a contrast moves one constant a step from its default, up above 0 and down below 0
// (0 leaves the default). In a mirror-design SPSA (theta0 0, c 100) the two arms play default + step against
// default - step, so Elo(up) - Elo(down) = theta / (r x c x 0.002878 x games). uci.cpp declares each as a spin
// option from -100 to 100. Every step keeps its rule meaningful (depths at least 2, reductions at least 1).
struct ContrastOption {
    const char* name;
    int SPSAParams::* field;
    int step;
};

inline constexpr ContrastOption CONTRAST_OPTIONS[] = {
    {"CxLmrNotImp",     &SPSAParams::lmr_not_improving,    256},
    {"CxLmrDeepWorse",  &SPSAParams::lmr_deep_worsening,   256},
    {"CxLmrTtMove",     &SPSAParams::lmr_tt_move,          256},
    {"CxLmrKiller",     &SPSAParams::lmr_killer,           256},
    {"CxLmrCheck",      &SPSAParams::lmr_check,            256},
    {"CxLmrPromo",      &SPSAParams::lmr_promo,            512},
    {"CxLmrPawn7",      &SPSAParams::lmr_pawn7,            512},
    {"CxLmrCastle",     &SPSAParams::lmr_castle,           512},
    {"CxLmrTtCap",      &SPSAParams::lmr_tt_capture,       256},
    {"CxLmrRecap",      &SPSAParams::lmr_recapture,        256},
    {"CxTripleExt",     &SPSAParams::triple_ext_margin,     16},
    {"CxReUpBase",      &SPSAParams::research_up_base,      24},
    {"CxReUpDepth",     &SPSAParams::research_up_depth,      3},
    {"CxReDown",        &SPSAParams::research_down,          6},
    {"CxIirDepth",      &SPSAParams::iir_depth,              1},
    {"CxIirCutDepth",   &SPSAParams::iir_cut_depth,          1},
    {"CxSingDepth",     &SPSAParams::singular_depth,         1},
    {"CxSingTtSlack",   &SPSAParams::singular_tt_slack,      1},
    {"CxPcDepth",       &SPSAParams::probcut_depth,          1},
    {"CxPcRed",         &SPSAParams::probcut_reduction,      1},
    {"CxCheckExtSee",   &SPSAParams::check_ext_see,         60},
    {"CxHindUp",        &SPSAParams::hind_up,                1},
    {"CxHindDown",      &SPSAParams::hind_down,              1},
    {"CxHindDownEval",  &SPSAParams::hind_down_eval,        50},
    {"CxLmpImp",        &SPSAParams::lmp_improving,         50},
    {"CxLosingCapRed",  &SPSAParams::losing_cap_reduction,   1},
    {"CxRfpDepth",      &SPSAParams::rfp_depth,              1},
    {"CxNmpVerify",     &SPSAParams::nmp_verify_depth,       2},
    {"CxForcedLine",    &SPSAParams::forced_line_plies,      1},
    {"CxNull",          &SPSAParams::r8_null,                1},
    // On fail-soft: the constants that read a returned value's margin (round 7's steps)
    {"CxSingMargin",    &SPSAParams::_singular_margin,      30},
    {"CxDextMargin",    &SPSAParams::dext_margin,            4},
    {"CxCorrWeightMax", &SPSAParams::corr_weight_max,        4},
    {"CxQsSeeCoeff",    &SPSAParams::qs_see_coeff,          15},
    {"CxSibLmr",        &SPSAParams::sib_lmr,              128},
    {"CxSibLmp",        &SPSAParams::sib_lmp,              256},
    {"CxSibFut",        &SPSAParams::sib_fut,              128},
    // Round 13: the cut-node constants under late-move cut labels, and the queen splits
    {"CxLmrCutNode",    &SPSAParams::lmr_cut_node,         512},
    {"CxSingCutExt",    &SPSAParams::sing_cut_ext,           1},
    {"CxQueensLmr",     &SPSAParams::q_lmr,                256},
    {"CxQueenQuietLmr", &SPSAParams::qq_lmr,               256},
    {"CxQueensRfp",     &SPSAParams::q_rfp,                 24},
    {"CxQueensFut",     &SPSAParams::q_fut,                 24},
    {"CxQueensRazor",   &SPSAParams::q_razor,               60},
    {"CxQueensNmp",     &SPSAParams::q_nmp,                  1},
    {"CxQueensLmp",     &SPSAParams::q_lmp,                100},
    {"CxSibSee",        &SPSAParams::sib_see,               16},
    {"CxSibHist",       &SPSAParams::sib_hist,               5},
    {"SwQsChecks",      &SPSAParams::r15_qs_checks,          1},
    {"SwRecapExt",      &SPSAParams::r15_recap_ext,          1},
    {"SwPawn7Ext",      &SPSAParams::r15_pawn7_ext,          1},
    {"SwTtLabel",       &SPSAParams::r15_tt_label,           1},
    {"CxQueensPc",      &SPSAParams::q_pc,                  30},
    {"CxQueensSing",    &SPSAParams::q_sing,                40},
    {"CxQueensAsp",     &SPSAParams::q_asp,                 10},
    {"CxAllLmp",        &SPSAParams::all_lmp,              100},
    {"SwPvLmp",         &SPSAParams::r15_pv_lmp,             1},
    {"SwPvHist",        &SPSAParams::r15_pv_hist,            1},
    {"SwPvFut",         &SPSAParams::r15_pv_fut,             1},
    {"SwPvSee",         &SPSAParams::r15_pv_see,             1},
    {"SwPvCapSee",      &SPSAParams::r15_pv_capsee,          1},
    {"SwFutD0",         &SPSAParams::r15_fut_d0,             1},
    {"SwCapFut",        &SPSAParams::r15_cap_fut,            1},
    {"SwCutDeep",       &SPSAParams::r15_cut_deep,           1},
    {"SwIirNoAll",      &SPSAParams::r15_iir_no_all,         1},
    // Round 16: queen splits of seven more rules, and five switches
    {"CxQueensCapSee",  &SPSAParams::q_capsee,             100},
    {"CxQueensHist",    &SPSAParams::q_hist,                20},
    {"CxQueensChkExt",  &SPSAParams::q_chkext,              60},
    {"CxQueensIir",     &SPSAParams::q_iir,                  1},
    {"CxQueensCut",     &SPSAParams::q_cut,                512},
    {"CxQueensDext",    &SPSAParams::q_dext,                 4},
    {"CxQueensReDown",  &SPSAParams::q_redown,               6},
    {"SwQsCheckSac",    &SPSAParams::r16_qs_check_sac,       1},
    {"SwQsChecks2",     &SPSAParams::r16_qs_checks2,         1},
    {"SwIidCut",        &SPSAParams::r16_iid_cut,            1},
    {"SwBmExt",         &SPSAParams::r16_bm_ext,             1},
    {"SwIirAll2",       &SPSAParams::r16_iir_all2,           1},
    // Round 17: splits by the moving piece, splits for endings, the ordering constants and one switch
    {"CxLmrKing",       &SPSAParams::lmr_king,             512},
    {"CxLmrRook",       &SPSAParams::lmr_rook,             512},
    {"CxLmrMinor",      &SPSAParams::lmr_minor,            512},
    {"CxLmrPawn",       &SPSAParams::lmr_pawn,             512},
    {"CxQqHist",        &SPSAParams::qq_hist,               30},
    {"CxQqFut",         &SPSAParams::qq_fut,                48},
    {"CxQqSee",         &SPSAParams::qq_see,               100},
    {"CxEgRfp",         &SPSAParams::eg_rfp,                50},
    {"CxEgFut",         &SPSAParams::eg_fut,                50},
    {"CxEgRazor",       &SPSAParams::eg_razor,              80},
    {"CxEgNmp",         &SPSAParams::eg_nmp,                 1},
    {"CxEgLmr",         &SPSAParams::eg_lmr,               512},
    {"CxEgLmp",         &SPSAParams::eg_lmp,               100},
    {"CxOrdCounter",    &SPSAParams::ord_counter,        20000},
    {"CxOrdEscape",     &SPSAParams::ord_escape,         10000},
    {"CxOrdKzone",      &SPSAParams::ord_kzone,           3000},
    {"CxOrdCenter",     &SPSAParams::ord_center,           100},
    {"CxOrdPawnThr",    &SPSAParams::ord_pawn_threat,     6000},
    {"CxOrdCheck",      &SPSAParams::ord_check,           5000},
    {"CxOrdLowPly",     &SPSAParams::ord_low_ply,           50},
    {"CxOrdEvalChg",    &SPSAParams::ord_eval_chg,          75},
    {"CxOrdCapCheck",   &SPSAParams::ord_cap_check,     200000},
    {"CxGoodCapSee",    &SPSAParams::good_cap_see,          50},
    {"SwRfpCpw",        &SPSAParams::r17_rfp_cpw,            1},
    // Round 18: the hand-set depth gates and sizes, and enhanced transposition cutoffs
    {"CxRazorDepth",    &SPSAParams::razor_depth,            1},
    {"CxNmpMinDepth",   &SPSAParams::nmp_min_depth,          1},
    {"CxNmpPieceVer",   &SPSAParams::nmp_piece_verify,       2},
    {"CxIidDepth",      &SPSAParams::iid_depth,              1},
    {"CxIidRed",        &SPSAParams::iid_red,                1},
    {"CxLmpDepth",      &SPSAParams::lmp_depth,              2},
    {"CxFutDepth",      &SPSAParams::fut_depth,              2},
    {"CxQSeeDepth",     &SPSAParams::qsee_depth,             2},
    {"CxCapSeeDepth",   &SPSAParams::capsee_depth,           1},
    {"CxLmrMinDepth",   &SPSAParams::lmr_min_depth,          1},
    {"CxLmrPvMoves",    &SPSAParams::lmr_pv_moves,           1},
    {"CxEoDepth",       &SPSAParams::eo_depth,               2},
    {"CxEoHashDepth",   &SPSAParams::eo_hash_depth,          2},
    {"CxSingVer",       &SPSAParams::sing_ver,               2},
    {"CxSingNegExt",    &SPSAParams::sing_neg_ext,           1},
    {"CxExtCap",        &SPSAParams::ext_cap,                1},
    {"CxAspGrowth",     &SPSAParams::asp_growth,           256},
    {"CxQsDepthCap",    &SPSAParams::qs_depth_cap,           1},
    {"CxDeltaMargin",   &SPSAParams::delta_margin,         200},
    {"CxRecapDepth",    &SPSAParams::recap_depth,            1},
    {"CxForcedDepth",   &SPSAParams::forced_depth,           1},
    {"SwEtc",           &SPSAParams::r18_etc,                1},
    // Round 15: the tuned constants rounds 12 to 14 left out, re-measured on today's search (fail-soft qsearch, the
    // butterfly history and PR #210 moved the tree since rounds 5 to 7 put them on their plateau)
    {"CxLmrScale",      &SPSAParams::lmr_scale_quiet,        2},
    {"CxNmpBase",       &SPSAParams::nmp_base,               1},
    {"CxRazorBase",     &SPSAParams::razor_base,            40},
    {"CxRazorCoeff",    &SPSAParams::razor_coeff,           10},
    {"CxRfpCoeff",      &SPSAParams::rev_fut_coeff,          8},
    {"CxAspDelta",      &SPSAParams::aspiration_delta,       8},
    {"CxRfpNotImp",     &SPSAParams::rfp_not_improving,     10},
    {"CxLmpBase",       &SPSAParams::lmp_base,              40},
    {"CxLmpCoeff",      &SPSAParams::lmp_coeff,             12},
    {"CxPcMargin",      &SPSAParams::probcut_margin,        20},
    {"CxNmpDepthDiv",   &SPSAParams::nmp_depth_div,         30},
    {"CxNmpEvalDiv",    &SPSAParams::nmp_eval_div,          30},
    {"CxLmrTtPv",       &SPSAParams::lmr_ttpv,             512},
    {"CxNmpShallowM",   &SPSAParams::nmp_shallow_margin,    15},
    {"CxNmpShallowD",   &SPSAParams::nmp_shallow_depth,      1},
    {"CxTtSlack",       &SPSAParams::tt_store_slack,         1},
    {"CxExtPathCap",    &SPSAParams::ext_path_cap,           2},
    {"CxChildFut",      &SPSAParams::child_fut_margin,      20},
    // The exchange counts whole pieces (a pawn 100, a minor about 220 to 330 net of a pawn), so each step must cross
    // one of those levels or its two arms search alike (a 25 step on -50 changed none of 54 searches)
    {"CxQuietSee1",     &SPSAParams::quiet_see1,            50},
    {"CxQuietSee2",     &SPSAParams::quiet_see2,            50},
    {"CxQuietSee3",     &SPSAParams::quiet_see3,           100},
    {"CxQuietSee4",     &SPSAParams::quiet_see4,           100},
    {"CxQuietSee5",     &SPSAParams::quiet_see5,           100},
    {"CxCapSee1",       &SPSAParams::capture_see1,         100},
    {"CxCapSee2",       &SPSAParams::capture_see2,          50},
    // Round 11 additions: switches (step 1 from 0: on above 0) and the history constants under the butterfly table.
    // Round 12's catastrophic switches SwOneReply (-4.55) and SwSingPv1 (-10.13) stay off and out of the list
    {"SwDrawSoft",      &SPSAParams::r9_draw_soft,           1},
    {"SwMateThreat",    &SPSAParams::r9_mate_threat,         1},
    {"SwRootEval",      &SPSAParams::r12_root_eval,          1},
    {"SwLowPly",        &SPSAParams::r12_low_ply,            1},
    {"SwLateCut",       &SPSAParams::r12_late_cut,           1},
    {"SwNoSingDepth",   &SPSAParams::r12_no_sing_depth,      1},
    {"SwAgeCont",       &SPSAParams::r13_age_cont,           1},
    {"SwNullVerifyCut", &SPSAParams::r13_null_verify_cut,    1},
    {"SwPcSeeUnits",    &SPSAParams::r10_pc_see_units,       1},
    {"CxLmrHistDiv",    &SPSAParams::lmr_hist_div,         800},
    {"CxHistQuad",      &SPSAParams::hist_bonus_quad,        5},
    {"CxHistLin",       &SPSAParams::hist_bonus_lin,        40},
    {"CxHistOffset",    &SPSAParams::hist_bonus_offset,     30},
    {"CxHistPrune",     &SPSAParams::hist_prune_scale,      20},
};

inline const ContrastOption* find_contrast_option(const std::string& name) {
    for (const ContrastOption& o : CONTRAST_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}
