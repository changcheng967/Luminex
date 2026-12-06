#pragma once

#include "position.h"

// =====================================================================================================================
// The hand-crafted evaluation
// =====================================================================================================================

namespace luminex {

class Position;

// Piece-square tables (MG and EG phases)
extern Score PST_MG_TABLE[2][8][64];
extern Score PST_EG_TABLE[2][8][64];

// Main evaluation function
Value evaluate(const Position& pos, bool tactical_only = false);

// Endgames the material settles. A bare king on one side: mating material against it is a known win
// (VALUE_KNOWN_WIN plus a gradient toward the mate), K+P vs K comes from the exact bitbase, wrong-bishop rook
// pawns with the king in the corner and no mating material are draws. A queen against one rook, bishop or
// knight gets the same gradient at the net's level. Sets value (side-to-move relative) and returns true
// there, false everywhere else. evaluate() returns this value first, and the search takes it as it is: no
// 50-move damping, no correction.
bool known_endgame(const Position& pos, Value& value);

// Evaluation scaling
int scale_factor(const Position& pos, Value eg);

// Initialize evaluation tables
void init_evaluation();

// Sync mutable eval arrays from g_params (for tuner)
void sync_eval_params();

} // namespace luminex

// =====================================================================================================================
// The evaluation's feature index space
// =====================================================================================================================

// The HCE feature-index space shared by evaluation.cpp and the fitted coefficients below
// (gen_fitted.py generated them).
//
// The index space IS the solver space: MG block 0..631, EG block 632..1263, then
// the two tempo features.
// The fitted coefficients (next) define FE_MG / FE_EG holding the CURRENT coefficient
// for every feature (engine defaults until a distillation fit is applied).
// Keeping one numbering across engine + tracer + solver means the --verify
// invariants revalidate the engine against whatever fit is applied.
//
// KNIGHT_PAWN, TRADEDOWN and ROOK_PAWN through OVERLOAD3 (602-603, 607-628) have
// weight 0 in both phases of this fit, so evaluation.cpp does not compute them: a fit
// that gives one of them a weight needs its term written back into evaluate().

namespace luminex {
namespace feat {
constexpr int PST            = 0;    // 384: pt*64 + relsq (relsq = sq^56 for black)
constexpr int MAT            = 384;  // 6
constexpr int MOB_N          = 390;  // 9
constexpr int MOB_B          = 399;  // 14
constexpr int MOB_R          = 413;  // 15
constexpr int MOB_Q          = 428;  // 28
constexpr int PAWN_DOUBLED   = 456;
constexpr int PAWN_ISOLATED  = 457;
constexpr int PAWN_CONNECTED = 458;  // +7 (r-1)
constexpr int PAWN_PHALANX   = 465;  // +7 (r-1)
constexpr int PAWN_LEVER     = 472;  // +7 (r-1)
constexpr int PAWN_LEVER_C   = 479;
constexpr int PAWN_BACKWARD  = 480;
constexpr int PAWN_CAND      = 481;  // +14: sup*7 + (r-1)
constexpr int PAWN_PASSED    = 495;  // +7 (r-1)
constexpr int PP_CONNECTED   = 502;  // +7 (r-1), value = n_connected
constexpr int PP_ROOK_BEHIND = 509;
constexpr int PP_ENEMY_ROOK  = 510;
constexpr int PP_KING_PROX   = 511;  // value = (their_kdist - our_kdist)
constexpr int PP_UNREACH_S   = 512;  // value = unreachable delta (<=4)
constexpr int PP_UNREACH_B   = 513;  // value = unreachable delta (>4)
constexpr int PP_BLOCKADE    = 514;  // +7 (r-1)
constexpr int PP_STOP_OWN    = 521;
constexpr int PP_STOP_ATT    = 522;
constexpr int PP_SAFE        = 523;  // +7 (r-1)
constexpr int PP_CLEAR       = 530;  // +7 (r-1)
constexpr int OUTPOST_N      = 537;  // +3 (kr-3)
constexpr int TRAPPED_N      = 540;
constexpr int FAR_N          = 541;
constexpr int FAR_B          = 542;
constexpr int BSC            = 543;  // +7 (same-color pawn count, capped 6)
constexpr int BISH_LONG      = 550;
constexpr int OUTPOST_B      = 551;
constexpr int ROOK_OPEN      = 552;
constexpr int ROOK_SEMI      = 553;
constexpr int ROOK_7TH       = 554;
constexpr int ROOK_XRAY_Q    = 555;
constexpr int FAR_R          = 556;
constexpr int ROOK_TRAP_C    = 557;
constexpr int ROOK_TRAP_NC   = 558;
constexpr int ROOK_BLOCKED   = 559;
constexpr int FAR_Q          = 560;
constexpr int SHIELD_R1      = 561;
constexpr int SHIELD_R2      = 562;
constexpr int SHIELD_R3      = 563;
constexpr int OPEN_KFILE     = 564;
constexpr int OPEN_ADJ       = 565;  // value = # adjacent open files
constexpr int STORM          = 566;  // value = sum(pr-3) over storm pawns
constexpr int CASTLED        = 567;
constexpr int NOCASTLE       = 568;
constexpr int THR            = 569;  // +25: attacker(P..Q)*5 + target(P..Q)
constexpr int HANG_PAWN      = 594;
constexpr int HANG_PIECE     = 595;
constexpr int PINNED         = 596;
constexpr int SPACE_OWN      = 597;
constexpr int SPACE_OPP      = 598;
constexpr int IMBAL_CONST    = 599;
constexpr int IMBAL_PAWN     = 600;  // value = pawn count of bishop side
constexpr int BISHOP_PAIR    = 601;
constexpr int KNIGHT_PAWN    = 602;  // value = knights * (total_pawns - 8)
constexpr int TRADEDOWN      = 603;  // EG only, value = diff*simpl/256
constexpr int KS_AU          = 604;  // value = attack-unit danger (pre-flight)
constexpr int KS_FLIGHT1     = 605;
constexpr int KS_FLIGHT2     = 606;
constexpr int ROOK_PAWN      = 607;  // value = rooks * pawns (per side)
constexpr int NN_PAIR        = 608;  // both knights present (per side)
constexpr int NB_PAIR        = 609;  // knight + bishop present (per side)
constexpr int SHIELD_KF_R1   = 610;  // +3 (r-1): own pawn on (king file, rel-rank r)
constexpr int SHIELD_ADJ_R1  = 613;  // +3 (r-1): own pawns on (kf+-1, r), value = count
constexpr int SHIELD_EXT_R1  = 616;  // +3 (r-1): own pawns on (kf+-2, r), value = count
constexpr int HOLE_KF        = 619;  // no own pawn anywhere on king file
constexpr int HOLE_ADJ       = 620;  // value = # adjacent files with no own pawn
constexpr int KS_AUB8        = 621;  // +5: attack_units >= T (T=8,16,24,32,40)
constexpr int VOL_CTX        = 626;  // value = tension x clamped material margin (context eval)
constexpr int OVERLOAD2      = 627;  // own pieces solely defending >= 2 attacked targets
constexpr int OVERLOAD3      = 628;  // own pieces solely defending >= 3 attacked targets
constexpr int RAZOR_HANGAU   = 629;  // value = enemy-hanging-count * min(au,48)/16 (razor class)
constexpr int RAZOR_THRAU    = 630;  // value = our-threat-count * min(au,48)/16
constexpr int RAZOR_MATAU    = 631;  // value = clamp(npm_diff,+-400)/100 * min(au,48)/16 (sac compensation)
constexpr int NPHASE         = 632;
constexpr int TEMPO_MG       = 2 * NPHASE;      // value = +ph / -ph
constexpr int TEMPO_EG       = 2 * NPHASE + 1;  // value = +(24-ph) / -(24-ph)
constexpr int NFEAT          = 2 * NPHASE + 2;
} // namespace feat
} // namespace luminex

// =====================================================================================================================
// The evaluation's fitted coefficients
// =====================================================================================================================

// GENERATED by gen_fitted.py from coefs_razor_iso1e7.txt -- do not edit by hand.
// FE_MG/FE_EG: current coefficient of every eval feature, solver-index space
// (the part before), which evaluation.cpp reads.

namespace luminex {

inline int FE_MG[632] = {
        32,     32,     32,     32,     32,     32,     32,     32,
       -12,     -5,     -3,     -5,     -2,      0,     -3,    -17,
       -14,     -5,     -1,     -3,      2,     -1,     -1,    -13,
       -11,     -6,      4,     12,     14,      5,     -3,     -6,
        -8,      2,      9,     23,     26,     17,      3,      3,
        -5,     15,     19,     28,     30,     27,     20,     17,
        50,     41,     50,     46,     41,     41,     26,     34,
        32,     32,     32,     32,     32,     32,     32,     32,
       -37,    -26,    -12,     -6,     -5,    -17,    -30,    -49,
       -16,     -2,      0,      8,      8,     -2,     -4,    -15,
       -11,      3,     11,     19,     20,     11,      3,    -10,
        -2,      4,     15,     26,     26,     18,     12,      1,
         0,      6,      9,     27,     26,     18,     16,     12,
        -1,     -8,    -11,      6,      5,     -2,      4,     16,
       -10,     -8,      8,    -13,      0,      7,     -6,      8,
       -81,     -7,    -28,    -10,      3,    -26,     12,    -53,
        -5,     13,     -8,     -4,     -7,    -13,      6,    -20,
         0,      5,     14,      5,      8,      8,      7,      0,
        -2,      9,     10,     14,     12,      9,     10,     -2,
        -2,     -4,      6,     13,     12,      3,     -1,     -2,
        -7,      6,     -1,      9,     12,      6,      7,      2,
        -7,      4,    -21,      0,     -2,    -28,     17,     11,
        -8,    -15,     -1,    -28,    -41,     -2,    -38,      2,
       -16,      5,    -24,    -19,     -1,    -47,     24,     11,
       -15,     -7,     -7,      1,     -3,      0,     -2,    -18,
       -18,    -11,     -4,      2,      1,     -3,     -7,    -20,
       -13,     -5,     -4,      1,      2,     -3,      0,    -11,
       -13,     -5,      0,      4,      3,     -2,      1,     -9,
       -10,     -1,      2,      6,      9,      7,     10,     -1,
        -5,      4,      4,     11,     12,     13,     15,      9,
        -6,     -1,      3,      5,      4,      0,      5,      6,
        -5,      5,     -9,    -26,    -27,    -10,     17,     15,
        -3,     -7,     -4,      2,      3,     -9,    -11,     -3,
        -8,     -5,      1,      8,      8,     -2,     -7,     -7,
        -8,     -4,      3,      5,      5,      4,     -2,     -4,
       -11,     -9,     -4,      3,      3,      1,      0,     -7,
       -12,     -6,     -5,      0,      8,      5,      6,      4,
        -8,    -11,     -7,      2,      7,      3,     13,     14,
       -13,    -15,     -8,    -17,    -14,     -5,     -4,     14,
       -12,     -3,     -2,    -55,      7,     13,     19,     19,
        25,     25,     -5,    -35,    -32,     -9,     15,     23,
        24,      7,    -19,    -39,    -39,    -21,      8,     19,
        -8,    -17,    -36,    -56,    -56,    -38,    -20,    -12,
       -15,    -19,    -34,    -55,    -56,    -37,    -22,    -19,
        -5,     -4,    -21,    -41,    -39,    -16,      0,     -2,
         1,     11,     -4,    -22,    -20,      1,     14,      8,
        13,     20,     11,     -3,     -2,     10,     21,     15,
        18,     33,     31,      7,     14,     27,     35,     22,
        85, /*MAT+pawn*/    315, /*MAT+knight*/    337, /*MAT+bishop*/    469, /*MAT+rook*/    882, /*MAT+queen*/      0, /*MAT+king*/    -49,    -36,
       -24,    -13,     -3,      7,     16,     22,     20,    -49,
       -42,    -31,    -25,    -20,    -16,    -13,    -10,     -8,
        -6,     -1,      2,      9,      1,    -31,    -27,    -25,
       -21,    -18,    -17,    -13,     -9,     -6,     -3,     -1,
         0,      2,      3,     -3,    -35,    -30,    -26,    -24,
       -22,    -19,    -16,    -14,    -13,    -11,    -10,    -10,
        -9,     -9,     -8,     -7,     -5,     -3,      1,      5,
         8,     12,     18,     21,     26,     32,     27,     41,
       -12, /*pawn_doubled*/     -9, /*pawn_isolated*/      8,     11,      9,     16,     23,     47,
         0,      4,      7,     15,     22,     36,     43,      0,
        14,      7,     13,     13,      6,     16,      0,      3, /*pawn_lever_c*/
        -4, /*pawn_backward*/     -9,    -16,    -21,    -24,    -11,      0,      0,
        -8,    -22,    -13,     -5,     11,      0,      0,     -5,
        -4,      2,     15,     37,     77,      0,      6,     -3,
       -12,    -17,    -26,    -52,      0,      8, /*pp_rook_behind*/    -28, /*pp_enemy_rook*/      0, /*pp_king_prox*/
         0, /*pp_unreach_s*/      0, /*pp_unreach_b*/     -5,    -10,    -10,     -8,    -13,    -38,
         0,    -11, /*pp_stop_own*/     -6, /*pp_stop_att*/     -3,     -8,    -14,    -14,     -9,
        13,      0,      0,      0,      0,      0,      0,      0,
         0,     15,     24,     39,      1, /*trapped_n*/    -16, /*far_n*/     -9, /*far_b*/      5,
        10,      7,      2,     -2,     -6,     -8,      7, /*bish_long*/     25, /*outpost_b*/
         7, /*rook_open*/      9, /*rook_semi*/      4, /*rook_7th*/     12, /*rook_xray_q*/    -10, /*far_r*/    -10, /*rook_trap_c*/    -39, /*rook_trap_nc*/     -6, /*rook_blocked*/
        -8, /*far_q*/     18, /*shield_r1*/     10, /*shield_r2*/      7, /*shield_r3*/    -38, /*open_kfile*/    -21, /*open_adj*/     -7, /*storm*/     25, /*castled*/
       -15, /*nocastle*/     -3,     59,     66,     97,    101,      5,     -7,
        23,     43,     54,      6,     22,    139,     48,     49,
         2,     18,     21,     68,     72,      2,     11,     15,
         7,    -21,      2, /*hang_pawn*/     23, /*hang_piece*/     13, /*pinned*/      2, /*space_own*/     -3, /*space_opp*/     17, /*imbal_const*/
        -4, /*imbal_pawn*/     25, /*bishop_pair*/      0, /*knight_pawn*/      0, /*tradedown*/      0, /*ks_au*/     48, /*ks_flight1*/     11, /*ks_flight2*/      0, /*rook_pawn*/
         0, /*nn_pair*/      0, /*nb_pair*/      0, /*shield_kf_r1*/      0, /*shield_kf_r2*/      0, /*shield_kf_r3*/      0, /*shield_adj_r1*/      0, /*shield_adj_r2*/      0, /*shield_adj_r3*/
         0, /*shield_ext_r1*/      0, /*shield_ext_r2*/      0, /*shield_ext_r3*/      0, /*hole_kf*/      0, /*hole_adj*/      0, /*ks_aub8*/      0, /*ks_aub16*/      0, /*ks_aub24*/
         0, /*ks_aub32*/      0, /*ks_aub40*/      0,      0,      0,     -4,      0,    -15,
};

inline int FE_EG[632] = {
         9,      9,      9,      9,      9,      9,      9,      9,
        -3,      0,      7,     -2,      5,      8,      3,     -9,
        -6,     -2,      1,     -1,      2,      3,      0,     -4,
        -4,      3,      5,      3,      4,      6,      4,      2,
         5,     16,     17,     20,     21,     17,     17,     14,
        20,     43,     45,     47,     47,     46,     42,     35,
        71,     78,     83,     78,     77,     81,     77,     70,
         9,      9,      9,      9,      9,      9,      9,      9,
       -37,     -7,     -8,     -2,     -1,     -7,     -7,    -32,
       -18,     -3,     -2,      4,      4,     -1,     -1,    -10,
        -5,     -2,     -2,      7,      8,      0,      1,      0,
         0,      3,      5,     12,     14,      6,      8,      6,
         0,      2,      5,     13,     14,      8,      9,      6,
        -2,      0,      3,      7,      9,      6,      4,      3,
        -8,     -1,      1,     11,     10,      1,     -1,     -4,
       -43,    -14,     -8,     -4,     -2,     -6,    -14,    -41,
        -6,     -2,     -2,     -5,     -8,     -4,     -8,    -12,
        -5,     -6,      1,      0,     -1,     -3,     -9,    -11,
        -3,      5,      0,      5,      5,     -2,      1,     -5,
        -5,     -2,      2,      3,      3,      0,     -1,     -6,
        -4,      1,      2,      4,      5,      4,      4,     -1,
        -1,      2,      2,      4,      5,      5,      5,      4,
        -2,     -1,      5,      6,      6,      3,      1,      0,
        -9,     -2,      0,     -3,     -5,     -1,     -2,     -7,
       -10,     -7,     -4,     -6,     -6,     -6,     -7,    -11,
       -13,     -9,     -3,     -2,     -2,     -6,    -13,    -16,
        -3,      0,      2,      1,      0,      2,      0,     -5,
         3,      9,     10,      8,      9,     11,      9,      1,
        10,     13,     13,     13,     13,     16,     14,      9,
        15,     16,     18,     17,     19,     21,     18,     14,
        11,     17,     16,     17,     17,     16,     18,     12,
        12,     17,     19,     19,     21,     20,     18,     13,
       -23,    -15,    -16,    -21,    -23,    -33,    -29,    -24,
       -17,    -14,     -9,    -10,    -12,    -18,    -26,    -18,
        -8,      1,      0,      0,      1,      3,      4,     -3,
        -2,      1,      5,     10,     12,     12,     11,     15,
        -1,      4,     11,     17,     22,     18,     20,     23,
         0,      4,     10,     20,     21,     16,     15,     24,
         4,      6,     15,     20,     23,     15,      6,     19,
       -12,     -1,      3,     14,     14,      6,      2,      1,
       -26,    -18,    -22,     -9,    -10,    -14,    -34,    -33,
       -10,     -7,     -3,      5,      6,     -3,     -7,    -13,
        -8,      0,      5,     12,     11,      5,     -2,     -9,
         1,      9,     15,     20,     20,     14,      8,      0,
         9,     17,     20,     25,     25,     21,     16,      7,
         7,     18,     22,     27,     25,     22,     18,      6,
        -2,     17,     18,     22,     22,     17,     18,     -1,
       -18,     12,     13,     13,     13,     14,     15,    -13,
        99, /*MAT+pawn*/    287, /*MAT+knight*/    306, /*MAT+bishop*/    520, /*MAT+rook*/    922, /*MAT+queen*/      0, /*MAT+king*/    -56,    -31,
       -19,     -9,      2,     14,     25,     36,     47,    -50,
       -40,    -34,    -28,    -21,    -14,     -6,      0,      7,
        12,     21,     25,     35,     38,    -32,    -28,    -23,
       -17,    -14,    -11,     -7,     -2,      5,     12,     17,
        22,     26,     29,     38,   -104,    -71,    -53,    -46,
       -38,    -32,    -29,    -26,    -24,    -23,    -20,    -17,
       -13,     -8,     -4,      1,      7,     11,     16,     19,
        22,     24,     30,     31,     36,     40,     32,     39,
       -16, /*pawn_doubled*/    -14, /*pawn_isolated*/      5,      9,      3,      6,     16,     16,
         0,      4,      9,     17,     40,     78,    136,      0,
         0,      0,      0,      0,      0,      0,      0,      0, /*pawn_lever_c*/
         0, /*pawn_backward*/     23,     13,      7,     21,     28,      0,      0,
        10,      8,     20,     41,     75,      0,      0,     18,
        24,     42,     70,    116,    192,      0,      8,     15,
        23,     25,     20,     18,      0,     26, /*pp_rook_behind*/    -23, /*pp_enemy_rook*/      8, /*pp_king_prox*/
        16, /*pp_unreach_s*/     20, /*pp_unreach_b*/      2,     -7,    -16,    -32,    -54,    -86,
         0,     -1, /*pp_stop_own*/     -5, /*pp_stop_att*/      8,      6,      7,     10,     15,
        29,      0,     10,     10,     13,     18,     24,     39,
         0,      5,      8,     13,     14, /*trapped_n*/     -6, /*far_n*/     -8, /*far_b*/     25,
        21,     15,      9,      4,      1,      4,     10, /*bish_long*/     16, /*outpost_b*/
        24, /*rook_open*/     14, /*rook_semi*/     15, /*rook_7th*/     20, /*rook_xray_q*/     -7, /*far_r*/    -10, /*rook_trap_c*/      8, /*rook_trap_nc*/     -6, /*rook_blocked*/
        -2, /*far_q*/      0, /*shield_r1*/      0, /*shield_r2*/      0, /*shield_r3*/      0, /*open_kfile*/      0, /*open_adj*/      0, /*storm*/      1, /*castled*/
        -1, /*nocastle*/    -31,     66,     90,    128,    360,     12,    -17,
        26,     63,    254,     10,     23,     86,     70,    246,
         6,     22,     25,     61,    168,     -3,      6,      6,
         5,    -57,     31, /*hang_pawn*/     25, /*hang_piece*/      2, /*pinned*/      0, /*space_own*/      0, /*space_opp*/     36, /*imbal_const*/
        -5, /*imbal_pawn*/     73, /*bishop_pair*/      0, /*knight_pawn*/      0, /*tradedown*/      1, /*ks_au*/     23, /*ks_flight1*/      7, /*ks_flight2*/      0, /*rook_pawn*/
         0, /*nn_pair*/      0, /*nb_pair*/      0, /*shield_kf_r1*/      0, /*shield_kf_r2*/      0, /*shield_kf_r3*/      0, /*shield_adj_r1*/      0, /*shield_adj_r2*/      0, /*shield_adj_r3*/
         0, /*shield_ext_r1*/      0, /*shield_ext_r2*/      0, /*shield_ext_r3*/      0, /*hole_kf*/      0, /*hole_adj*/      0, /*ks_aub8*/      0, /*ks_aub16*/      0, /*ks_aub24*/
         0, /*ks_aub32*/      0, /*ks_aub40*/      0,      0,      0,    -10,      1,      2,
};

} // namespace luminex

// =====================================================================================================================
// The evaluation's tuner parameters
// =====================================================================================================================

#include <array>
#include <cstddef>

namespace luminex {

// 148 tunable parameters: material (10) + mobility tables (132) + eval bonuses (6)
//
// Architecture: mobility uses non-linear lookup tables instead of linear
// base+slope formulas. Each mobility level has an independently tunable
// value, capturing diminishing returns without assuming a functional form.
//
// Knight: 9 entries (mob 0-8)  × 2 phases = 18 params
// Bishop: 14 entries (mob 0-13) × 2 phases = 28 params
// Rook:   15 entries (mob 0-14) × 2 phases = 30 params
// Queen:  28 entries (mob 0-27) × 2 phases = 56 params
//                                        Total = 132 mobility params

enum ParamIdx : size_t {
    // Material values (10)
    PAWN_VALUE_MG = 0,
    PAWN_VALUE_EG,
    KNIGHT_VALUE_MG,
    KNIGHT_VALUE_EG,
    BISHOP_VALUE_MG,
    BISHOP_VALUE_EG,
    ROOK_VALUE_MG,
    ROOK_VALUE_EG,
    QUEEN_VALUE_MG,
    QUEEN_VALUE_EG,

    // Knight mobility table MG (9 entries, mob 0-8)
    KNIGHT_MOB_MG_0,
    KNIGHT_MOB_MG_1,
    KNIGHT_MOB_MG_2,
    KNIGHT_MOB_MG_3,
    KNIGHT_MOB_MG_4,
    KNIGHT_MOB_MG_5,
    KNIGHT_MOB_MG_6,
    KNIGHT_MOB_MG_7,
    KNIGHT_MOB_MG_8,

    // Knight mobility table EG (9 entries, mob 0-8)
    KNIGHT_MOB_EG_0,
    KNIGHT_MOB_EG_1,
    KNIGHT_MOB_EG_2,
    KNIGHT_MOB_EG_3,
    KNIGHT_MOB_EG_4,
    KNIGHT_MOB_EG_5,
    KNIGHT_MOB_EG_6,
    KNIGHT_MOB_EG_7,
    KNIGHT_MOB_EG_8,

    // Bishop mobility table MG (14 entries, mob 0-13)
    BISHOP_MOB_MG_0,
    BISHOP_MOB_MG_1,
    BISHOP_MOB_MG_2,
    BISHOP_MOB_MG_3,
    BISHOP_MOB_MG_4,
    BISHOP_MOB_MG_5,
    BISHOP_MOB_MG_6,
    BISHOP_MOB_MG_7,
    BISHOP_MOB_MG_8,
    BISHOP_MOB_MG_9,
    BISHOP_MOB_MG_10,
    BISHOP_MOB_MG_11,
    BISHOP_MOB_MG_12,
    BISHOP_MOB_MG_13,

    // Bishop mobility table EG (14 entries, mob 0-13)
    BISHOP_MOB_EG_0,
    BISHOP_MOB_EG_1,
    BISHOP_MOB_EG_2,
    BISHOP_MOB_EG_3,
    BISHOP_MOB_EG_4,
    BISHOP_MOB_EG_5,
    BISHOP_MOB_EG_6,
    BISHOP_MOB_EG_7,
    BISHOP_MOB_EG_8,
    BISHOP_MOB_EG_9,
    BISHOP_MOB_EG_10,
    BISHOP_MOB_EG_11,
    BISHOP_MOB_EG_12,
    BISHOP_MOB_EG_13,

    // Rook mobility table MG (15 entries, mob 0-14)
    ROOK_MOB_MG_0,
    ROOK_MOB_MG_1,
    ROOK_MOB_MG_2,
    ROOK_MOB_MG_3,
    ROOK_MOB_MG_4,
    ROOK_MOB_MG_5,
    ROOK_MOB_MG_6,
    ROOK_MOB_MG_7,
    ROOK_MOB_MG_8,
    ROOK_MOB_MG_9,
    ROOK_MOB_MG_10,
    ROOK_MOB_MG_11,
    ROOK_MOB_MG_12,
    ROOK_MOB_MG_13,
    ROOK_MOB_MG_14,

    // Rook mobility table EG (15 entries, mob 0-14)
    ROOK_MOB_EG_0,
    ROOK_MOB_EG_1,
    ROOK_MOB_EG_2,
    ROOK_MOB_EG_3,
    ROOK_MOB_EG_4,
    ROOK_MOB_EG_5,
    ROOK_MOB_EG_6,
    ROOK_MOB_EG_7,
    ROOK_MOB_EG_8,
    ROOK_MOB_EG_9,
    ROOK_MOB_EG_10,
    ROOK_MOB_EG_11,
    ROOK_MOB_EG_12,
    ROOK_MOB_EG_13,
    ROOK_MOB_EG_14,

    // Queen mobility table MG (28 entries, mob 0-27)
    QUEEN_MOB_MG_0,
    QUEEN_MOB_MG_1,
    QUEEN_MOB_MG_2,
    QUEEN_MOB_MG_3,
    QUEEN_MOB_MG_4,
    QUEEN_MOB_MG_5,
    QUEEN_MOB_MG_6,
    QUEEN_MOB_MG_7,
    QUEEN_MOB_MG_8,
    QUEEN_MOB_MG_9,
    QUEEN_MOB_MG_10,
    QUEEN_MOB_MG_11,
    QUEEN_MOB_MG_12,
    QUEEN_MOB_MG_13,
    QUEEN_MOB_MG_14,
    QUEEN_MOB_MG_15,
    QUEEN_MOB_MG_16,
    QUEEN_MOB_MG_17,
    QUEEN_MOB_MG_18,
    QUEEN_MOB_MG_19,
    QUEEN_MOB_MG_20,
    QUEEN_MOB_MG_21,
    QUEEN_MOB_MG_22,
    QUEEN_MOB_MG_23,
    QUEEN_MOB_MG_24,
    QUEEN_MOB_MG_25,
    QUEEN_MOB_MG_26,
    QUEEN_MOB_MG_27,

    // Queen mobility table EG (28 entries, mob 0-27)
    QUEEN_MOB_EG_0,
    QUEEN_MOB_EG_1,
    QUEEN_MOB_EG_2,
    QUEEN_MOB_EG_3,
    QUEEN_MOB_EG_4,
    QUEEN_MOB_EG_5,
    QUEEN_MOB_EG_6,
    QUEEN_MOB_EG_7,
    QUEEN_MOB_EG_8,
    QUEEN_MOB_EG_9,
    QUEEN_MOB_EG_10,
    QUEEN_MOB_EG_11,
    QUEEN_MOB_EG_12,
    QUEEN_MOB_EG_13,
    QUEEN_MOB_EG_14,
    QUEEN_MOB_EG_15,
    QUEEN_MOB_EG_16,
    QUEEN_MOB_EG_17,
    QUEEN_MOB_EG_18,
    QUEEN_MOB_EG_19,
    QUEEN_MOB_EG_20,
    QUEEN_MOB_EG_21,
    QUEEN_MOB_EG_22,
    QUEEN_MOB_EG_23,
    QUEEN_MOB_EG_24,
    QUEEN_MOB_EG_25,
    QUEEN_MOB_EG_26,
    QUEEN_MOB_EG_27,

    // Bishop pair, rooks on open and half-open files (6)
    BISHOP_PAIR_MG,
    BISHOP_PAIR_EG,
    ROOK_OPEN_FILE_MG,
    ROOK_OPEN_FILE_EG,
    ROOK_SEMI_OPEN_MG,
    ROOK_SEMI_OPEN_EG,

    PARAM_COUNT = 148
};

// Mutable parameter array
extern std::array<int, PARAM_COUNT> g_params;

// Initialize g_params with current defaults (linear formula → table values)
void init_tuner_params();

// Clear pawn hash table (for tuner between positions)
void clear_pawn_table();

} // namespace luminex
