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
    int lmr_scale_quiet  = 30;
    // Null-move pruning reduction base: R = nmp_base + the depth and eval terms below
    int nmp_base         = 7;
    // Razoring: prune if eval + razor_base + depth^2 * razor_coeff < alpha
    int razor_base       = 285;
    int razor_coeff      = 57;
    // Reverse futility (static null move): prune if eval - rev_fut_coeff * depth >= beta
    int rev_fut_coeff    = 66;
    // Aspiration window initial half-size
    int aspiration_delta = 49;
    // Singular extension margin: sBeta = tt_value - depth * _singular_margin / 320
    int _singular_margin = 201;

    static constexpr int COUNT = 7;  // fields read from and written to spsa_params.txt

    // Reverse futility: extra margin when neither side's eval trend helps us
    int rfp_not_improving = 26;
    // Late move pruning, in hundredths of a move: the count is
    // (lmp_base + 100 if improving + depth^2 * lmp_coeff) / 100
    int lmp_base         = 233;
    int lmp_coeff        = 94;
    // ProbCut: rbeta = beta + probcut_margin
    int probcut_margin   = 132;
    // Null-move R: the depth term is depth * 100 / nmp_depth_div, the eval
    // term min((eval - beta) / nmp_eval_div, 3)
    int nmp_depth_div    = 239;
    int nmp_eval_div     = 214;
    // LMR: history adjustment = clamp(history / lmr_hist_div, -3, 3). The
    // cut-node and ttPv adjustments are in 1024ths of a ply
    int lmr_hist_div     = 4694;
    int lmr_cut_node     = 1021;
    int lmr_ttpv         = 2101;
    // Double singular extension when the verification fails by more than
    // depth * dext_margin / 16
    int dext_margin      = 16;
    // History bonus: min(quad * d^2 + lin * d - offset, 8192). The malus is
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
    int tt_store_slack = 5;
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
    int capture_see1 = -150, capture_see2 = -200;

    // Measurement only (probe branch lmr-oracle, never merged). A reduced move that fails low at a node of
    // remaining depth ora_depth or more is searched again unreduced for free, and searched again for real only
    // when that free search raises alpha. 0 = off, the search is main's.
    int ora_depth = 0;
    // With ora_sel 1 the oracle probes only the fail-lows whose re-check score (lmr-recheck's 18-term model)
    // reaches ora_sel_bias, in 1/1024 of a logit: what the misses that selector can find are worth.
    int ora_sel = 0, ora_sel_bias = -3912;
    // ora_slice limits the oracle's probes to one slice of the reduced fail-lows, to price that slice's misses: 1 an
    // expected-cut node whose reduced value is exactly alpha (a fail-hard bound that says nothing of the margin), 2 a PV
    // node, 3 an expected-ALL node, 4 a PV node at exactly alpha, 5 an expected-ALL node at exactly alpha. 0 = all.
    int ora_slice = 0;
    // ora_apply 0 logs the oracle's misses without searching them again, so the tree stays main's exactly (the probes
    // count no nodes, store nothing and restore the learned tables). ora_extras 0 skips the logged line's ladder and
    // margin probes (their columns then read -1 and 0). Each node that logged a line also writes an end line when it
    // fails low, and every line carries the node's id, so a log splits into whole nodes.
    int ora_apply = 1, ora_extras = 1;
    // The null move's oracle (measurement only). When the null move cuts at a node of remaining depth ora_nmp_depth
    // or more, the node is first searched in full without the null move, for free. Only when that search does not
    // reach beta, a false cut, is the node searched for real. 0 = off.
    int ora_nmp_depth = 0;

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
    {"OracleLmrDepth",  &SPSAParams::ora_depth,           0,    64},
    {"OracleSel",       &SPSAParams::ora_sel,             0,     1},
    {"OracleSelBias",   &SPSAParams::ora_sel_bias,   -16384, 16384},
    {"OracleSlice",     &SPSAParams::ora_slice,           0,     5},
    {"OracleApply",     &SPSAParams::ora_apply,           0,     1},
    {"OracleExtras",    &SPSAParams::ora_extras,          0,     1},
    {"OracleNmpDepth",  &SPSAParams::ora_nmp_depth,       0,    64},
};

inline const SPSAOption* find_spsa_option(const std::string& name) {
    for (const SPSAOption& o : SPSA_OPTIONS)
        if (name == o.name) return &o;
    return nullptr;
}
