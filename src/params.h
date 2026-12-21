#pragma once

#include "types.h"

// =====================================================================================================================
// SPSA search constants
// =====================================================================================================================

// Runtime-tunable search constants. Each field is also a UCI spin option (see
// uci.cpp), so OpenBench SPSA can tune it directly. A spsa_params.txt in the
// working directory (the first 7 integers, one per line, in field order) is
// read once at startup. UCI options set afterwards take precedence.
#include <cstdio>
#include <string>

struct SPSAParams {
    // LMR reduction scale (reduction = scale^2 * ln(depth) * ln(moves) / 1024)
    int lmr_scale_quiet  = 32;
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

    static constexpr int COUNT = 7;  // fields read from and written to spsa_params.txt

    // Reverse futility: extra margin when neither side's eval trend helps us
    int rfp_not_improving = 26;
    // Late move pruning, in hundredths of a move: the count is
    // (lmp_base + 100 if improving + depth^2 * lmp_coeff) / 100
    int lmp_base         = 193;
    int lmp_coeff        = 94;
    // ProbCut: rbeta = beta + probcut_margin
    int probcut_margin   = 173;
    // Null-move R: the depth term is depth * 100 / nmp_depth_div, the eval
    // term min((eval - beta) / nmp_eval_div, 3)
    int nmp_depth_div    = 239;
    int nmp_eval_div     = 214;
    // LMR: history adjustment = clamp(history / lmr_hist_div, -3, 3). The
    // cut-node and ttPv adjustments are in 1024ths of a ply
    int lmr_hist_div     = 7894;
    int lmr_cut_node     = 1533;
    int lmr_ttpv         = 2101;
    // Double singular extension when the verification fails by more than
    // depth * dext_margin / 16
    int dext_margin      = 16;
    // History bonus: min(quad * d^2 + lin * d - offset, 8192). The malus is
    // its negative
    int hist_bonus_quad  = 15;
    int hist_bonus_lin   = 406;
    int hist_bonus_offset = 58;
    // Qsearch skips captures with SEE below qs_see_coeff * depth (depth <= 0)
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
    // The sibling margin: how far below alpha the moves searched so far failed, min(alpha - best, 512) / 64. A late
    // quiet move's reduction moves by sib_lmr 1024ths of a ply per unit, and child futility judges a late quiet move
    // by an eval moved sib_fut 1024ths of the way toward the best searched value when that lies below the eval (a
    // negative sib_fut moves it away). Both negative: once the searched moves fail far below alpha, the later ones
    // are reduced and pruned less.
    int sib_lmr = -523, sib_fut = -176;
    // With both queens on the board: reverse futility's margin in centipawns (negative: tighter), late move
    // pruning's count in hundredths of a move and ProbCut's margin in centipawns (positive: more moves, a higher bar)
    int queens_rfp = -24, queens_lmp = 133, queens_pc = 83;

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
    {"HistBonusLin",    &SPSAParams::hist_bonus_lin,      0,   800},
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
    {"SibLmr",          &SPSAParams::sib_lmr,         -1024,  1024},
    {"SibFut",          &SPSAParams::sib_fut,         -1024,  1024},
    {"QueensRfp",       &SPSAParams::queens_rfp,       -200,   200},
    {"QueensLmp",       &SPSAParams::queens_lmp,       -300,   300},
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
