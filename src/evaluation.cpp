#include "luminex.h"
// The KPK bitbase (kpk.cpp).
bool kpk_white_wins(int wk, int bk, int pawn, int stm_white);
#include <cstring>

namespace luminex {

// ============================================================
// FITTED PARAMETERS: FE_MG/FE_EG (evaluate.h, generated offline) hold the
// coefficient of every eval feature in the
// solver index space (evaluate.h). init_fitted_eval()
// pushes them into the runtime tables below, and every literal scalar
// in evaluate() reads FE directly, so applying a distillation fit is
// "regenerate the fitted coefficients + rebuild".
// ============================================================
static_assert(feat::NPHASE == 632);

// ============================================================
// Handcrafted evaluation (HCE fallback: NNUE is used when a net is
// loaded). The feature set follows Stash's evaluation (Morgan Houppin,
// GPL-3.0): far knights, bishop pawns on its colour, long diagonals,
// rook x-rays to the queen, distant pieces, hanging pawns and more.
// The values were fitted for Luminex by its own solver.
//
//   1. Piece values: classical MG/EG ratios
//   2. PST tables: square value by piece type and phase
//   3. Mobility: linear per-square value
//   4. Threats: proportional to attacker/target value gap
//   5. King safety: quadratic danger curve from attack units
//   6. Pawn structure: doubled/isolated/backward/connected/phalanx
//   7. Passed pawns: rank-scaled endgame growth
// ============================================================

// Piece material values (MG/EG split, classical ratios)
//   Pawn: 90 MG (development cost), 100 EG (full value)
//   Knight: 320 MG (3.2 pawns), 290 EG (slow piece, less valuable)
//   Bishop: 340 MG (diagonal range > L-shapes), 310 EG (long-range)
//   Rook: 500 MG (5 pawns), 530 EG (stronger with open files)
//   Queen: 960 MG (~10 pawns), 940 EG (king activity reduces power)
static int PieceValueMG[8] = { 90, 320, 340, 500, 960, 0, 0, 0 };
static int PieceValueEG[8] = { 100, 290, 310, 530, 940, 0, 0, 0 };

// ============================================================
// PIECE-SQUARE TABLES
// WHITE perspective, a1 = index 0, rows = ranks 1-8
//
// Principles for each piece type:
//   Pawn: center > wing, advancement scales with rank
//   Knight: center preferred, edges penalized
//   Bishop: long diagonals (c4,d5,e4,f5), avoid corners
//   Rook: open files, 7th rank penetration
//   Queen: restrained early, central when attacking
//   King MG: safety behind pawn shield
//   King EG: centralization critical
// ============================================================

Score PST_MG_TABLE[2][8][64] = {
    // WHITE
    {
        // PAWN MG: Central pawns control more squares. Advanced = dangerous.
        // Wing pawns penalized (less space control, harder to push).
        {
              0,   0,   0,   0,   0,   0,   0,   0,
            -15,  -5,  -5,   0,   0,  -5,  -5, -15,
            -12,  -2,   0,   5,   5,   0,  -2, -12,
             -8,   0,   5,  15,  15,   5,   0,  -8,
             -5,   5,  15,  25,  25,  15,   5,  -5,
              5,  20,  35,  45,  45,  35,  20,   5,
             50,  60,  65,  70,  70,  65,  60,  50,
              0,   0,   0,   0,   0,   0,   0,   0
        },
        // KNIGHT MG: "A knight on the rim is dim."
        // d4/d5/e4/e5 are the dream squares (outposts in center).
        // Edges and corners heavily penalized.
        {
            -70, -35, -25, -20, -20, -25, -35, -70,
            -25, -10,   0,  10,  10,   0, -10, -25,
            -15,   5,  15,  25,  25,  15,   5, -15,
            -10,  10,  25,  40,  40,  25,  10, -10,
            -10,  10,  25,  40,  40,  25,  10, -10,
            -15,   0,  15,  20,  20,  15,   0, -15,
            -30, -10,   5,  10,  10,   5, -10, -30,
            -70, -30, -25, -20, -20, -25, -30, -70
        },
        // BISHOP MG: Long diagonals are key. Developed to c4/f4/d5/e5 = strong.
        // Fianchetto squares (b2/g2) get moderate bonus.
        // Corners and back rank penalized (undeveloped).
        {
            -25, -10, -15, -10, -10, -15, -10, -25,
            -10,   5,  10,  10,  10,  10,   5, -10,
             -5,  10,  15,  15,  15,  15,  10,  -5,
             -5,  10,  15,  25,  25,  15,  10,  -5,
             -5,  10,  15,  25,  25,  15,  10,  -5,
             -5,  10,  15,  15,  15,  15,  10,  -5,
            -15,   5,   5,  10,  10,   5,   5, -15,
            -25, -10, -15, -10, -10, -15, -10, -25
        },
        // ROOK MG: Activity on open files, 7th rank is famous.
        // Central files (d/e) slightly better (control of center).
        // Trapped on back rank = penalty (handled by trapped term).
        {
            -15,  -5,  -5,   5,   5,  -5,  -5, -15,
            -20, -10,   0,  10,  10,   0, -10, -20,
            -15,  -5,   0,  10,  10,   0,  -5, -15,
            -15,  -5,   5,  15,  15,   5,  -5, -15,
            -15,  -5,   5,  15,  15,   5,  -5, -15,
            -10,   0,  10,  20,  20,  10,   0, -10,
              5,  20,  25,  35,  35,  25,  20,   5,
             10,  15,  20,  25,  25,  20,  15,  10
        },
        // QUEEN MG: Don't develop too early (risk of being attacked).
        // Central activity is strong WHEN SAFE (behind pieces).
        // Back rank is acceptable (queen is flexible).
        {
             -5, -10,  -5,   5,   5,  -5, -10,  -5,
            -10,  -5,   0,  10,  10,   0,  -5, -10,
            -10,  -5,   5,  10,  10,   5,  -5, -10,
            -15,  -5,   0,  10,  10,   0,  -5, -15,
            -10,   0,   5,  15,  15,   5,   0, -10,
             -5,   5,  10,  20,  20,  10,   5,  -5,
            -10,   0,   5,  15,  15,   5,   0, -10,
            -10,  -5,   0,   5,   5,   0,  -5, -10
        },
        // KING MG: Safety is paramount. Castled position = strong bonus.
        // g1/c1 are castled positions (highest bonus).
        // Center = dangerous (exposed to attack).
        // Higher ranks = increasingly dangerous (no shelter).
        {
             15,  10,  -5, -25, -25,  -5,  20,  15,
              5,   0, -15, -30, -30, -15,   0,   5,
            -15, -15, -20, -30, -30, -20, -15, -15,
            -25, -20, -25, -35, -35, -25, -20, -25,
            -30, -25, -25, -35, -35, -25, -25, -30,
            -35, -30, -30, -40, -40, -30, -30, -35,
            -40, -35, -30, -40, -40, -30, -35, -40,
            -45, -40, -30, -40, -40, -30, -40, -45
        },
        // NONE / ALL
        {0}, {0}
    },
    // BLACK (populated by init_evaluation via rank mirroring)
    {
        {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
    }
};

Score PST_EG_TABLE[2][8][64] = {
    // WHITE
    {
        // PAWN EG: Advancement is critical. Passed pawns win games.
        // Rank 6-7 pawns are extremely valuable (promotion threat).
        {
              0,   0,   0,   0,   0,   0,   0,   0,
            -10,  -3,  -3,   0,   0,  -3,  -3, -10,
             -5,   0,   0,   5,   5,   0,   0,  -5,
              0,   5,   8,  15,  15,   8,   5,   0,
             10,  15,  20,  30,  30,  20,  15,  10,
             30,  40,  50,  65,  65,  50,  40,  30,
             70,  80,  90, 100, 100,  90,  80,  70,
              0,   0,   0,   0,   0,   0,   0,   0
        },
        // KNIGHT EG: Centralization still matters but less extreme than MG.
        // Slow piece, vulnerable to being outmaneuvered by king.
        {
            -50, -25, -20, -15, -15, -20, -25, -50,
            -20, -10,   0,   5,   5,   0, -10, -20,
            -10,   0,  10,  15,  15,  10,   0, -10,
            -10,   5,  15,  25,  25,  15,   5, -10,
            -10,   5,  15,  25,  25,  15,   5, -10,
            -10,   0,  10,  15,  15,  10,   0, -10,
            -20, -10,   0,   5,   5,   0, -10, -20,
            -50, -25, -20, -15, -15, -20, -25, -50
        },
        // BISHOP EG: Active bishop is one of the strongest endgame pieces.
        // Centralization for maximum board coverage.
        {
            -20, -10, -10, -10, -10, -10, -10, -20,
            -10,   0,   5,   5,   5,   5,   0, -10,
             -5,   5,  10,  10,  10,  10,   5,  -5,
             -5,   5,  10,  15,  15,  10,   5,  -5,
             -5,   5,  10,  15,  15,  10,   5,  -5,
             -5,   5,  10,  10,  10,  10,   5,  -5,
            -10,   0,   5,   5,   5,   5,   0, -10,
            -20, -10, -10, -10, -10, -10, -10, -20
        },
        // ROOK EG: Activity is everything. 7th rank wins games.
        // Central files provide best cutting-off opportunities.
        {
            -10,  -5,   0,   5,   5,   0,  -5, -10,
            -10,  -5,   5,  10,  10,   5,  -5, -10,
             -5,   0,   5,  10,  10,   5,   0,  -5,
             -5,   5,  10,  15,  15,  10,   5,  -5,
              0,   5,  10,  15,  15,  10,   5,   0,
              5,  10,  15,  20,  20,  15,  10,   5,
             15,  25,  25,  30,  30,  25,  25,  15,
             10,  15,  20,  25,  25,  20,  15,  10
        },
        // QUEEN EG: Powerful everywhere. Slight central preference for
        // coordination with king and stopping passed pawns.
        {
            -10,  -5,  -5,   0,   0,  -5,  -5, -10,
             -5,   0,   5,  10,  10,   5,   0,  -5,
             -5,   5,  10,  15,  15,  10,   5,  -5,
             -5,   5,  10,  20,  20,  10,   5,  -5,
             -5,   5,  10,  20,  20,  10,   5,  -5,
             -5,   5,  10,  15,  15,  10,   5,  -5,
             -5,   0,   5,  10,  10,   5,   0,  -5,
            -10,  -5,  -5,   0,   0,  -5,  -5, -10
        },
        // KING EG: Active king is critical. Must centralize.
        // d4/d5/e4/e5 = maximum (king wants to be in the center).
        // Edge/corner = penalty (passive, can't stop passed pawns).
        {
            -40, -25, -15,  -5,  -5, -15, -25, -40,
            -20, -10,   0,  10,  10,   0, -10, -20,
            -10,   0,  10,  20,  20,  10,   0, -10,
             -5,   5,  15,  25,  25,  15,   5,  -5,
             -5,   5,  15,  25,  25,  15,   5,  -5,
            -10,   0,  10,  20,  20,  10,   0, -10,
            -20, -10,   0,  10,  10,   0, -10, -20,
            -40, -25, -15,  -5,  -5, -15, -25, -40
        },
        // NONE / ALL
        {0}, {0}
    },
    // BLACK (populated by init_evaluation via rank mirroring)
    {
        {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
    }
};

using Score = Value;

// ============================================================
// Mobility system: non-linear lookup tables
//
// First principle: the marginal value of each additional mobility
// square DECREASES (diminishing returns). Going from 0 to 1 mobility
// is ~50cp (piece was trapped). Going from 12 to 13 is ~1cp.
//
// A linear formula (base + slope * mob) assumes constant marginal
// value, which is mathematically wrong for chess. Lookup tables allow each
// mobility level to have an independently tuned value, capturing
// the true concave relationship without assuming any functional form.
//
// Tables initialized from our previous linear formula (eval-equivalent
// at start). The tuner discovers the true shape from data.
// ============================================================

// Knight: max 8 mobility squares
static int KnightMobilityMG[9] = { -60, -45, -30, -15, 0, 15, 30, 45, 60 };
static int KnightMobilityEG[9] = { -75, -57, -39, -21, -3, 15, 33, 51, 69 };
static constexpr int KNIGHT_MOB_MAX = 8;

// Bishop: max 13 mobility squares
static int BishopMobilityMG[14] = { -48, -41, -34, -27, -20, -13, -6, 1, 8, 15, 22, 29, 36, 43 };
static int BishopMobilityEG[14] = { -56, -47, -38, -29, -20, -11, -2, 7, 16, 25, 34, 43, 52, 61 };
static constexpr int BISHOP_MOB_MAX = 13;

// Rook: max 14 mobility squares
static int RookMobilityMG[15] = { -38, -33, -28, -23, -18, -13, -8, -3, 2, 7, 12, 17, 22, 27, 32 };
static int RookMobilityEG[15] = { -48, -41, -34, -27, -20, -13, -6, 1, 8, 15, 22, 29, 36, 43, 50 };
static constexpr int ROOK_MOB_MAX = 14;

// Queen: max 27 mobility squares
static int QueenMobilityMG[28] = {
    -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2,
     0,   2,   4,   6,   8,  10,  12,  14,  16,  18,  20, 22, 24, 26
};
static int QueenMobilityEG[28] = {
    -38, -35, -32, -29, -26, -23, -20, -17, -14, -11, -8, -5, -2, 1,
      4,   7,  10,  13,  16,  19,  22,  25,  28,  31,  34, 37, 40, 43
};
static constexpr int QUEEN_MOB_MAX = 27;

// ============================================================
// Threat evaluation: bonus proportional to value gap
// The cheaper the attacker, the more dangerous the threat.
// Threatening a queen with a pawn = devastating (value gap ~860).
// Threatening a knight with a queen = minor (queen already strong).
// ============================================================

// [target piece type]: P=0, N=1, B=2, R=3, Q=4, K=5
// Pawn threats: pawns attacking higher-value pieces is always strong
static int PawnThreatMG[6] = {  0, 35, 40, 60, 90, 0 };
static int PawnThreatEG[6] = {  0, 40, 45, 70,100, 0 };

// Knight threats: minor piece attacking higher-value pieces
static int KnightThreatMG[6] = { 15,  5, 20, 45, 60, 0 };
static int KnightThreatEG[6] = { 20,  5, 25, 50, 65, 0 };

// Bishop threats: similar to knight (both are minors)
static int BishopThreatMG[6] = { 15, 20,  5, 45, 60, 0 };
static int BishopThreatEG[6] = { 20, 25,  5, 50, 65, 0 };

// Rook threats: rook threatening queen is strong
static int RookThreatMG[6] = { 10, 25, 25,  5, 50, 0 };
static int RookThreatEG[6] = { 12, 30, 30,  5, 55, 0 };

// Queen threats: queen is already powerful, threats are less "extra"
static int QueenThreatMG[6] = {  5, 15, 15, 15,  5, 0 };
static int QueenThreatEG[6] = {  5, 18, 18, 18,  5, 0 };

// ============================================================
// Pawn structure constants
// ============================================================

// Self-engineered phalanx bonus (side-by-side pawns on same rank)
// Principle: connected pawns on higher ranks create space advantage
// Rank 4-5: strong duo controlling center
// Rank 6-7: extremely dangerous (both threatening promotion)
static int PhalanxMG[8] = { 0, 5, 10, 20, 40, 80, 120, 0 };
static int PhalanxEG[8] = { 0, 5, 15, 30, 60, 120, 180, 0 };

// Candidate passed pawn bonus (has enemy pawns ahead but can push through)
// [supported by own pawn?][rank]
static int CandMG[2][8] = {
    { 0, -5,  -8, -10, -12,  10, 0, 0 },   // unsupported
    { 0, -8,  -3,   2,   8,  25, 0, 0 }    // supported
};
static int CandEG[2][8] = {
    { 0,  5,  10,  20,  40,  60, 0, 0 },
    { 0, 10,  20,  40,  70, 110, 0, 0 }
};

// Base passed pawn bonus (no enemy pawns ahead at all)
// MG: cautious (can be blockaded), EG: aggressive (wins games)
static int PassedMG[8] = { 0, -8,  0, 10, 25, 50, 100, 0 };
static int PassedEG[8] = { 0, 10, 20, 40, 70,120, 200, 0 };

// ============================================================
// Pawn hash table
// ============================================================
struct PawnEntry {
    uint64_t key;
    int32_t mg, eg;
};
static constexpr int PAWN_HASH_SIZE = 16384;
static PawnEntry pawn_table[PAWN_HASH_SIZE];

// Evaluate pawn-only terms and cache in pawn_table
static void evaluate_pawns(const Position& pos, int32_t& mg_out, int32_t& eg_out) {
    uint64_t pawn_key = pos.pawn_key();
    int idx = int(pawn_key & uint64_t(PAWN_HASH_SIZE - 1));
    PawnEntry& entry = pawn_table[idx];
    if (entry.key == pawn_key) {
        mg_out = entry.mg;
        eg_out = entry.eg;
        return;
    }

    int32_t mg = 0;
    int32_t eg = 0;

    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Color them = Color(c_idx ^ 1);
        Sign sign = (c == WHITE) ? 1 : -1;
        Bitboard our_pawns = pos.pieces(c, PAWN);
        Bitboard their_pawns = pos.pieces(them, PAWN);

        // Pre-compute file counts for doubled/isolated detection
        int file_count[8] = {0};
        Bitboard tmp = our_pawns;
        while (tmp) { file_count[file_of(pop_lsb(tmp))]++; }

        // Adjacent file pawn support for connected pawn detection
        Bitboard supported_by_adj = pawn_attacks_bb(c, our_pawns);

        Bitboard pawns = our_pawns;
        while (pawns) {
            Square sq = pop_lsb(pawns);
            File f = file_of(sq);
            Rank r = relative_rank(c, sq);

            // Material + PST
            mg += sign * (PieceValueMG[PAWN] + PST_MG_TABLE[int(c)][int(PAWN)][int(sq)]);
            eg += sign * (PieceValueEG[PAWN] + PST_EG_TABLE[int(c)][int(PAWN)][int(sq)]);

            // Doubled pawn: two pawns on same file block each other
            if (file_count[f] > 1) {
                mg += sign * FE_MG[feat::PAWN_DOUBLED];
                eg += sign * FE_EG[feat::PAWN_DOUBLED];
            }

            // Isolated pawn: no friendly pawns on adjacent files
            bool left = (f > FILE_A && file_count[f - 1] > 0);
            bool right = (f < FILE_H && file_count[f + 1] > 0);
            if (!left && !right) {
                mg += sign * FE_MG[feat::PAWN_ISOLATED];
                eg += sign * FE_EG[feat::PAWN_ISOLATED];
            }

            // Connected pawn: protected by another pawn (pawn chain)
            if (square_bb(sq) & supported_by_adj) {
                mg += sign * FE_MG[feat::PAWN_CONNECTED + r - 1];
                eg += sign * FE_EG[feat::PAWN_CONNECTED + r - 1];
            }

            // Pawn phalanx: side-by-side pawns on same rank
            {
                // The adjacent files on the board only: file_bb(File(-1)) and
                // file_bb(File(8)) read past BB_FILES, whatever the build put there
                Bitboard adjacent = 0;
                if (f > FILE_A) adjacent |= file_bb(File(f - 1));
                if (f < FILE_H) adjacent |= file_bb(File(f + 1));
                Bitboard neighbors = our_pawns & adjacent;
                Bitboard same_rank = neighbors & rank_bb(rank_of(sq));
                if (same_rank) {
                    if (r >= RANK_2 && r <= RANK_7) {
                        mg += sign * PhalanxMG[r];
                        eg += sign * PhalanxEG[r];
                    }
                }
            }

            // Pawn lever: can capture an adjacent enemy pawn (gaining space)
            {
                Bitboard lever_targets = pawn_attacks_bb(c, sq) & their_pawns;
                if (lever_targets) {
                    mg += sign * FE_MG[feat::PAWN_LEVER + r - 1];
                    // Central levers (c-f files) are more valuable
                    if (f >= FILE_C && f <= FILE_F) {
                        mg += sign * FE_MG[feat::PAWN_LEVER_C];
                    }
                }
            }

            // Backward pawn: can't safely advance (push square is attacked)
            {
                Square push = relative_square(c, make_square(f, Rank(r + 1)));
                if (push < SQUARE_NONE && r >= RANK_2 && r <= RANK_5) {
                    bool push_attacked = (pawn_attacks_bb(them, their_pawns) & square_bb(push)) != 0;
                    if (push_attacked) {
                        Bitboard our_pawn_attacks = pawn_attacks_bb(c, our_pawns);
                        bool defended = (our_pawn_attacks & square_bb(push)) != 0;
                        if (!defended) {
                            mg += sign * FE_MG[feat::PAWN_BACKWARD];
                            eg += sign * FE_EG[feat::PAWN_BACKWARD];
                        }
                    }
                }
            }

            // Passed pawn detection + base bonus
            Bitboard ahead = 0;
            for (int rr = r + 1; rr <= RANK_7; ++rr) {
                Square rsq = relative_square(c, make_square(f, Rank(rr)));
                ahead |= square_bb(rsq);
                if (f > FILE_A) ahead |= square_bb(relative_square(c, make_square(File(f - 1), Rank(rr))));
                if (f < FILE_H) ahead |= square_bb(relative_square(c, make_square(File(f + 1), Rank(rr))));
            }

            // Candidate passed pawn (some stoppers but can push through)
            if ((ahead & their_pawns) && r >= RANK_2 && r <= RANK_6) {
                Bitboard stoppers = ahead & their_pawns;
                Bitboard threats = their_pawns & pawn_attacks_bb(c, sq);
                Bitboard support = our_pawns & pawn_attacks_bb(them, sq);
                Bitboard push_sq_bb = relative_square(c, make_square(f, Rank(r + 1)));
                Bitboard push_threats = their_pawns & pawn_attacks_bb(c, push_sq_bb);
                Bitboard push_support = our_pawns & pawn_attacks_bb(them, push_sq_bb);
                Bitboard leftovers = stoppers & ~(threats | push_threats);
                bool supported = popcount(support) >= popcount(threats);
                if (!leftovers && popcount(push_support) >= popcount(push_threats)) {
                    mg += sign * CandMG[supported ? 1 : 0][r];
                    eg += sign * CandEG[supported ? 1 : 0][r];
                }
            }

            // Truly passed pawn (no enemy pawns ahead or adjacent)
            if (!(ahead & their_pawns)) {
                mg += sign * PassedMG[r];
                eg += sign * PassedEG[r];
            }
        }
    }

    entry.key = pawn_key;
    entry.mg = mg;
    entry.eg = eg;
    mg_out = mg;
    eg_out = eg;
}

// ============================================================
// Known endgames: a bare king on one side
// ============================================================
// These are scored from the material alone, before the network or the hand-crafted terms see them. The net
// has hardly ever met a bare king (Leela's games end before), and its near-flat score there (+12 to +15
// pawns wherever the kings stand, on the K+R vs K of Lichess game 7KjurpKn) gives the search nothing to
// climb toward the mate: that game was drawn by the 50-move rule.
namespace {

constexpr Bitboard DARK_SQUARES = 0xAA55AA55AA55AA55ULL;   // a1, c1, ..., b2, ...: file + rank even

// A file's (or rank's) distance from the two central ones: 0 for d and e, 3 for a and h
inline int centre_dist(int x) { return std::max(3 - x, x - 4); }

// A defending king driven out of the centre: 0 in the centre, 120 in the middle of an edge, 180 in a corner
inline int edge_drive(Square k) {
    const int cf = centre_dist(file_of(k)), cr = centre_dist(rank_of(k));
    return 20 * (cf + cr) + 20 * std::max(cf, cr);
}

// The attacking king brought to the defending one: 0 at the greatest distance, 100 in opposition
inline int kings_close(Square strong_k, Square weak_k) { return 20 * (7 - distance(strong_k, weak_k)); }

// K+P vs K from the exact WDL bitbase (retrograde, verified against the lichess tablebase): a win scores
// more the further the pawn has run, a draw scores 0. Side-to-move relative.
Value kpk_value(const Position& pos) {
    bool wp = (pos.pieces(WHITE, PAWN) != 0);
    int wksq = (int)pos.king_sq(WHITE), bksq = (int)pos.king_sq(BLACK);
    int psq = (int)(wp ? lsb(pos.pieces(WHITE, PAWN)) : lsb(pos.pieces(BLACK, PAWN)));
    bool won = wp ? kpk_white_wins(wksq, bksq, psq, pos.side_to_move() == WHITE)
                  : kpk_white_wins(bksq ^ 56, wksq ^ 56, psq ^ 56, pos.side_to_move() == BLACK);
    if (won) {
        int adv = wp ? (rank_of(static_cast<Square>(psq)) - 1) : (6 - rank_of(static_cast<Square>(psq)));
        int bonus = 600 + adv * 80;
        int score = wp ? bonus : -bonus;
        return pos.side_to_move() == WHITE ? score : -score;
    }
    return VALUE_DRAW;
}

// Mating material against a bare king, from the strong side's point of view: a certain win, so
// VALUE_KNOWN_WIN plus the material, plus a gradient the search climbs to the mate. The bare king is driven
// to the edge and into a corner (with bishop and knight, toward the two corners of the bishop's colour, the
// only ones where that mate can be forced), and the attacking king comes close.
Value mating_value(const Position& pos, Color strong) {
    const Color weak = strong == WHITE ? BLACK : WHITE;
    const Square wk = pos.king_sq(weak);
    const int f = file_of(wk), r = rank_of(wk);
    const int cf = centre_dist(f), cr = centre_dist(r);
    const Bitboard bishops = pos.pieces(strong, BISHOP);
    int drive;
    if (popcount(pos.pieces(strong)) == 3 && bishops && pos.pieces(strong, KNIGHT)) {
        // Manhattan distance (0..7) to the nearer corner of the bishop's colour: a1/h8 dark, a8/h1 light
        const int corner = (bishops & DARK_SQUARES) ? std::min(f + r, 14 - f - r)
                                                    : std::min(f + 7 - r, 7 - f + r);
        drive = 40 * (7 - corner) + 10 * (cf + cr);
    } else {
        drive = edge_drive(wk);
    }
    int material = 0;
    for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
        material += popcount(pos.pieces(strong, pt)) * PieceValueEG[pt];
    return Value(VALUE_KNOWN_WIN + material + drive + kings_close(pos.king_sq(strong), wk));
}

// A queen against one rook, bishop or knight, from the queen's side: won, the rook slowly, and the net
// scores each flat (about +10 pawns against a rook and +12 against a minor, for quite different positions).
// The score keeps the net's level, so trading into or out of these endings is judged as before: 1000 against
// a rook, plus the rook-minor difference against a minor. It gains the bare-king gradient: the defending
// king driven to the edge, where the queen wins the piece with a fork or a skewer (and K+Q vs K is a known
// win), the attacking king close.
constexpr int QUEEN_VS_ROOK_BASE = 1000;
Value queen_vs_piece_value(const Position& pos, Color strong, PieceType defender) {
    const Square wk = pos.king_sq(strong == WHITE ? BLACK : WHITE);
    const int base = QUEEN_VS_ROOK_BASE + PieceValueEG[ROOK] - PieceValueEG[defender];
    return Value(base + edge_drive(wk) + kings_close(pos.king_sq(strong), wk));
}

} // namespace

bool known_endgame(const Position& pos, Value& value) {
    const bool white_bare = !more_than_one(pos.pieces(WHITE));
    const bool black_bare = !more_than_one(pos.pieces(BLACK));
    if (!white_bare && !black_bare) {
        // Each side has one piece when four are left and neither king is bare: a queen against a rook, a
        // bishop or a knight (not a queen, not a pawn)
        if (popcount(pos.pieces()) != 4 || !pos.pieces(QUEEN) || pos.pieces(PAWN)) return false;
        const Color strong = pos.pieces(WHITE, QUEEN) ? WHITE : BLACK;
        const Color weak = strong == WHITE ? BLACK : WHITE;
        if (pos.pieces(weak, QUEEN)) return false;
        const PieceType defender = pos.pieces(weak, ROOK) ? ROOK : pos.pieces(weak, BISHOP) ? BISHOP : KNIGHT;
        const Value v = queen_vs_piece_value(pos, strong, defender);
        value = pos.side_to_move() == strong ? v : -v;
        return true;
    }
    if (white_bare && black_bare) { value = VALUE_DRAW; return true; }

    const Color strong = white_bare ? BLACK : WHITE;
    const Bitboard bishops = pos.pieces(strong, BISHOP);
    const int knights = popcount(pos.pieces(strong, KNIGHT));
    const bool mating = pos.pieces(strong, QUEEN) || pos.pieces(strong, ROOK)
                     || ((bishops & DARK_SQUARES) && (bishops & ~DARK_SQUARES))
                     || (bishops && knights) || knights >= 3;
    if (mating) {
        // A stalemated bare king draws. The search sees that only at nodes that generate moves
        if (pos.side_to_move() != strong && !pos.is_check()) {
            ScoredMove moves[MAX_MOVES];
            if (generate<MOVES_LEGAL>(pos, moves) == moves) { value = VALUE_DRAW; return true; }
        }
        const Value v = mating_value(pos, strong);
        value = pos.side_to_move() == strong ? v : -v;
        return true;
    }
    // Lone minors, two knights and same-coloured bishops cannot force mate
    const Bitboard pawns = pos.pieces(strong, PAWN);
    if (!pawns) { value = VALUE_DRAW; return true; }
    if (!more_than_one(pawns) && !bishops && !knights) { value = kpk_value(pos); return true; }
    // Rook pawns on one file whose queening square no bishop of the strong side covers (all its bishops on
    // the other colour, or none): once the lone king stands on or next to that square it cannot be driven
    // out of the corner, a draw however many pawns there are. Every other bare king with pawns is the
    // evaluator's.
    if (!knights && (!(pawns & ~BB_FILE_A) || !(pawns & ~BB_FILE_H))) {
        const int file = (pawns & BB_FILE_A) ? 0 : 7;
        const Square queening = Square(file + 8 * (strong == WHITE ? 7 : 0));
        const bool dark = DARK_SQUARES & square_bb(queening);
        const bool covered = bishops & (dark ? DARK_SQUARES : ~DARK_SQUARES);
        const Color weak = strong == WHITE ? BLACK : WHITE;
        if (!covered && distance(pos.king_sq(weak), queening) <= 1) { value = VALUE_DRAW; return true; }
    }
    return false;
}

// ============================================================
// Main evaluation function
// ============================================================
Value evaluate(const Position& pos, bool tactical_only) {
    // Known endgames first, under either evaluator
    Value known;
    if (known_endgame(pos, known)) return known;

    // Optional NNUE evaluation: when a net is loaded AND the user enabled it
    // via UCI "UseNNUE", the engine uses NNUE instead of HCE. Otherwise the
    // pure hand-crafted eval below runs unchanged. NNUE is fully optional.
    if (nnue::enabled()) return nnue::evaluate(pos);

    Score mg_score = 0;
    Score eg_score = 0;

    Square ksq_arr[2] = {pos.king_sq(WHITE), pos.king_sq(BLACK)};
    int bishop_count[2] = {0, 0};

    Bitboard occupied = pos.pieces();

    // Per-piece attack maps for threats and king safety
    Bitboard attacks_by[2][7] = {};
    Bitboard all_attacks[2] = {};

    // Initialize pawn and king attacks
    for (int c = 0; c < 2; ++c) {
        attacks_by[c][PAWN] = pawn_attacks_bb(Color(c), pos.pieces(Color(c), PAWN));
        attacks_by[c][KING] = king_attacks_bb(ksq_arr[c]);
        all_attacks[c] = attacks_by[c][PAWN] | attacks_by[c][KING];
    }

    // Pawn evaluation via pawn hash table
    {
        int32_t pawn_mg = 0, pawn_eg = 0;
        evaluate_pawns(pos, pawn_mg, pawn_eg);
        mg_score += pawn_mg;
        eg_score += pawn_eg;
    }

    // Per-side counts for the razor-interaction features (E2b): enemy pieces
    // we attack, and enemy pieces hanging (attacked + undefended). Filled in
    // the threat section below, consumed by the king-safety section.
    int thr_cnt_arr[2]  = {0, 0};
    int hang_cnt_arr[2] = {0, 0};

    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Color them = Color(c_idx ^ 1);
        Sign sign = (c == WHITE) ? 1 : -1;
        Bitboard our_pawns = pos.pieces(c, PAWN);
        Bitboard their_pawns = pos.pieces(them, PAWN);

        // Mobility area: exclude squares attacked by enemy pawns
        Bitboard mob_area = tactical_only ? Bitboard(0) : ~pawn_attacks_bb(them, their_pawns);

        // -------------------------------------------------------
        // Passed pawn extra bonuses (beyond base table)
        // -------------------------------------------------------
        if (!tactical_only) {
        // First pass: collect passed pawns
        Bitboard passed_pawns_bb = BB_EMPTY;
        {
            Bitboard pawns = our_pawns;
            while (pawns) {
                Square sq = pop_lsb(pawns);
                File f = file_of(sq);
                Rank r = relative_rank(c, sq);
                Bitboard ahead = 0;
                for (int rr = r + 1; rr <= RANK_7; ++rr) {
                    Square rsq = relative_square(c, make_square(f, Rank(rr)));
                    ahead |= square_bb(rsq);
                    if (f > FILE_A) ahead |= square_bb(relative_square(c, make_square(File(f - 1), Rank(rr))));
                    if (f < FILE_H) ahead |= square_bb(relative_square(c, make_square(File(f + 1), Rank(rr))));
                }
                if (!(ahead & their_pawns)) passed_pawns_bb |= square_bb(sq);
            }
        }

        // Second pass: evaluate passed pawn bonuses
        Bitboard pp = passed_pawns_bb;
        while (pp) {
            Square sq = pop_lsb(pp);
            File f = file_of(sq);
            Rank r = relative_rank(c, sq);

            Bitboard ahead_file = 0;
            for (int rr = r + 1; rr <= RANK_7; ++rr) {
                ahead_file |= square_bb(relative_square(c, make_square(f, Rank(rr))));
            }

            int mg_passer = 0;
            int eg_passer = 0;

            // Connected passed pawns: adjacent passed pawn on same rank
            Bitboard adjacent_files = BB_EMPTY;
            if (f > FILE_A) adjacent_files |= file_bb(File(f - 1));
            if (f < FILE_H) adjacent_files |= file_bb(File(f + 1));
            Bitboard connected = passed_pawns_bb & adjacent_files & rank_bb(rank_of(sq));
            if (connected) {
                int n_connected = popcount(connected);
                mg_passer += n_connected * FE_MG[feat::PP_CONNECTED + r - 1];
                eg_passer += n_connected * FE_EG[feat::PP_CONNECTED + r - 1];
            }

            // Rook behind passed pawn: supports advance
            Bitboard behind = file_bb(f) & pos.pieces(c, ROOK);
            if (behind) {
                Square rsq2 = lsb(behind);
                bool rook_behind = (c == WHITE) ? (rank_of(rsq2) < rank_of(sq)) : (rank_of(rsq2) > rank_of(sq));
                if (rook_behind) {
                    mg_passer += FE_MG[feat::PP_ROOK_BEHIND];
                    eg_passer += FE_EG[feat::PP_ROOK_BEHIND];
                }
            }

            // Enemy rook behind: reduces bonus (can blockade)
            Bitboard enemy_behind = file_bb(f) & pos.pieces(them, ROOK);
            if (enemy_behind) {
                Square ersq = lsb(enemy_behind);
                bool enemy_rook_behind = (c == WHITE) ? (rank_of(ersq) < rank_of(sq)) : (rank_of(ersq) > rank_of(sq));
                if (enemy_rook_behind) {
                    mg_passer += FE_MG[feat::PP_ENEMY_ROOK];
                    eg_passer += FE_EG[feat::PP_ENEMY_ROOK];
                }
            }

            // King proximity (EG only): closer king = better support
            Square our_ksq = ksq_arr[c_idx];
            Square their_ksq = ksq_arr[c_idx ^ 1];
            Square promo_sq = relative_square(c, make_square(f, RANK_8));
            int our_kdist = distance(our_ksq, promo_sq);
            int their_kdist = distance(their_ksq, promo_sq);
            eg_passer += (their_kdist - our_kdist) * FE_EG[feat::PP_KING_PROX];

            // Free passed pawn: enemy king can't catch it
            if (their_kdist > our_kdist + (c == pos.side_to_move() ? 0 : 1)) {
                int unreachable = their_kdist - our_kdist;
                eg_passer += unreachable * (unreachable > 4 ? FE_EG[feat::PP_UNREACH_B]
                                                           : FE_EG[feat::PP_UNREACH_S]);
            }

            // Passed-pawn path decomposition (dominant endgame passer term in
            // strong HCE engines). Decomposes the flat rank bonus by advancement
            // potential. A rank-7 passer ranges from ~worthless (enemy blockaded)
            // to winning (clear, safe path).
            {
                Square stop_sq = relative_square(c, make_square(f, Rank(r + 1)));
                bool stop_enemy = (pos.pieces(them) & square_bb(stop_sq)) != 0;
                bool stop_own   = (pos.pieces(c)    & square_bb(stop_sq)) != 0;
                bool stop_attacked_by_enemy = (pos.attackers_to(stop_sq) & pos.pieces(them)) != 0;
                bool enemy_on_path = (ahead_file & pos.pieces(them)) != 0;

                if (stop_enemy) {
                    // Enemy piece blockading the stop square. Penalty grows sharply
                    // with rank (a blockaded rank-7 passer is nearly worthless).
                    mg_passer += FE_MG[feat::PP_BLOCKADE + r - 1];
                    eg_passer += FE_EG[feat::PP_BLOCKADE + r - 1];
                } else if (stop_own) {
                    // Own piece in front: the pawn cannot advance (mild blockade).
                    mg_passer += FE_MG[feat::PP_STOP_OWN];
                    eg_passer += FE_EG[feat::PP_STOP_OWN];
                } else if (stop_attacked_by_enemy) {
                    // Stop square empty but enemy-controlled: advancing loses the
                    // pawn or walks into a blockade.
                    mg_passer += FE_MG[feat::PP_STOP_ATT];
                    eg_passer += FE_EG[feat::PP_STOP_ATT];
                } else {
                    // Safe, mobile passer: reward advancement potential.
                    mg_passer += FE_MG[feat::PP_SAFE + r - 1];
                    eg_passer += FE_EG[feat::PP_SAFE + r - 1];
                    // Clear path to promotion (no enemy piece barring the file):
                    // extra endgame bonus, scales with rank.
                    if (!enemy_on_path) {
                        eg_passer += FE_EG[feat::PP_CLEAR + r - 1];
                    }
                }
            }

            mg_score += sign * mg_passer;
            eg_score += sign * eg_passer;
        }
        } // end !tactical_only passed pawns

        // -------------------------------------------------------
        // Per-piece: attack generation + mobility + bonuses
        // (knights, bishops, rooks, queens: attack gen dominates)
        // -------------------------------------------------------
        // -------------------------------------------------------
        Bitboard knights = pos.pieces(c, KNIGHT);
        while (knights) {
            Square sq = pop_lsb(knights);
            mg_score += sign * (PieceValueMG[KNIGHT] + PST_MG_TABLE[int(c)][int(KNIGHT)][int(sq)]);
            eg_score += sign * (PieceValueEG[KNIGHT] + PST_EG_TABLE[int(c)][int(KNIGHT)][int(sq)]);

            Bitboard attacks = knight_attacks_bb(sq);
            attacks_by[c][KNIGHT] |= attacks;
            all_attacks[c] |= attacks;

            if (!tactical_only) {
            // Mobility: lookup table (diminishing returns captured per level)
            int mob = popcount(attacks & mob_area & ~pos.pieces(c));
            mob = std::min(mob, KNIGHT_MOB_MAX);
            mg_score += sign * KnightMobilityMG[mob];
            eg_score += sign * KnightMobilityEG[mob];

            // Outpost: knight on rank 4-6, protected by own pawn,
            // not attackable by enemy pawn (permanent advantage)
            Rank kr = relative_rank(c, sq);
            if (kr >= RANK_4 && kr <= RANK_6) {
                if (pawn_attacks_bb(c, our_pawns) & square_bb(sq)) {
                    Bitboard enemy_pawn_attacks = pawn_attacks_bb(them, their_pawns);
                    if (!(enemy_pawn_attacks & square_bb(sq))) {
                        mg_score += sign * FE_MG[feat::OUTPOST_N + kr - 3];
                        eg_score += sign * FE_EG[feat::OUTPOST_N + kr - 3];
                    }
                }
            }

            // Trapped knight: 0-mobility knight is severely limited
            if (mob == 0) {
                mg_score += sign * FE_MG[feat::TRAPPED_N];
                eg_score += sign * FE_EG[feat::TRAPPED_N];
            }

            // Far from own king: harder to defend
            if (distance(sq, ksq_arr[c_idx]) > 3) {
                mg_score += sign * FE_MG[feat::FAR_N];
                eg_score += sign * FE_EG[feat::FAR_N];
            }
            } // end !tactical_only knight
        }

        // -------------------------------------------------------
        // Bishops
        // -------------------------------------------------------
        Bitboard bishops = pos.pieces(c, BISHOP);
        bishop_count[c_idx] = popcount(bishops);
        while (bishops) {
            Square sq = pop_lsb(bishops);
            mg_score += sign * (PieceValueMG[BISHOP] + PST_MG_TABLE[int(c)][int(BISHOP)][int(sq)]);
            eg_score += sign * (PieceValueEG[BISHOP] + PST_EG_TABLE[int(c)][int(BISHOP)][int(sq)]);

            Bitboard attacks = bb_diag_attacks(sq, occupied);
            attacks_by[c][BISHOP] |= attacks;
            all_attacks[c] |= attacks;

            if (!tactical_only) {
            // Mobility: lookup table (diminishing returns captured per level)
            int mob = popcount(attacks & mob_area & ~pos.pieces(c));
            mob = std::min(mob, BISHOP_MOB_MAX);
            mg_score += sign * BishopMobilityMG[mob];
            eg_score += sign * BishopMobilityEG[mob];

            // Bishop with many same-color pawns: bad bishop penalty
            {
                static constexpr Bitboard BB_DARK_SQ = 0x55AA55AA55AA55AAULL;
                static constexpr Bitboard BB_LIGHT_SQ = 0xAA55AA55AA55AA55ULL;
                bool is_dark = ((int(sq) + rank_of(sq)) % 2) == 0;
                Bitboard same_color_bb = is_dark ? BB_DARK_SQ : BB_LIGHT_SQ;
                int same_color_pawns = popcount(our_pawns & same_color_bb);
                same_color_pawns = std::min(same_color_pawns, 6);
                mg_score += sign * FE_MG[feat::BSC + same_color_pawns];
                eg_score += sign * FE_EG[feat::BSC + same_color_pawns];
            }

            // Bishop on long diagonal (sees 2+ center squares)
            if (popcount(attacks & BB_CENTER) >= 2) {
                mg_score += sign * FE_MG[feat::BISH_LONG];
                eg_score += sign * FE_EG[feat::BISH_LONG];
            }

            // Bishop outpost
            {
                Rank br = relative_rank(c, sq);
                if (br >= RANK_4 && br <= RANK_6) {
                    if ((pawn_attacks_bb(c, our_pawns) & square_bb(sq)) &&
                        !(pawn_attacks_bb(them, their_pawns) & square_bb(sq))) {
                        mg_score += sign * FE_MG[feat::OUTPOST_B];
                        eg_score += sign * FE_EG[feat::OUTPOST_B];
                    }
                }
            }

            // Far bishop penalty
            if (distance(sq, ksq_arr[c_idx]) > 3) {
                mg_score += sign * FE_MG[feat::FAR_B];
                eg_score += sign * FE_EG[feat::FAR_B];
            }
            } // end !tactical_only bishop
        }

        // -------------------------------------------------------
        // Rooks
        // -------------------------------------------------------
        Bitboard rooks = pos.pieces(c, ROOK);
        while (rooks) {
            Square sq = pop_lsb(rooks);
            mg_score += sign * (PieceValueMG[ROOK] + PST_MG_TABLE[int(c)][int(ROOK)][int(sq)]);
            eg_score += sign * (PieceValueEG[ROOK] + PST_EG_TABLE[int(c)][int(ROOK)][int(sq)]);

            // Rook mobility: exclude own rooks/queens for x-ray effect
            Bitboard attacks = rook_attacks_bb(sq, occupied ^ pos.pieces(c, ROOK) ^ pos.pieces(c, QUEEN));
            attacks_by[c][ROOK] |= attacks;
            all_attacks[c] |= attacks;

            if (!tactical_only) {
            int mob = popcount(attacks & mob_area & ~pos.pieces(c));
            mob = std::min(mob, ROOK_MOB_MAX);
            mg_score += sign * RookMobilityMG[mob];
            eg_score += sign * RookMobilityEG[mob];

            // Open / semi-open file
            File f = file_of(sq);
            if (!(pos.pieces(PAWN) & file_bb(f))) {
                mg_score += sign * FE_MG[feat::ROOK_OPEN];
                eg_score += sign * FE_EG[feat::ROOK_OPEN];
            } else if (!(our_pawns & file_bb(f))) {
                mg_score += sign * FE_MG[feat::ROOK_SEMI];
                eg_score += sign * FE_EG[feat::ROOK_SEMI];
            }

            // Rook on 7th rank
            Rank rr = relative_rank(c, rank_of(sq));
            if (rr == RANK_7) {
                mg_score += sign * FE_MG[feat::ROOK_7TH];
                eg_score += sign * FE_EG[feat::ROOK_7TH];
            }

            // Rook xray: same file as enemy queen
            if (file_bb(f) & pos.pieces(them, QUEEN)) {
                mg_score += sign * FE_MG[feat::ROOK_XRAY_Q];
                eg_score += sign * FE_EG[feat::ROOK_XRAY_Q];
            }

            // Far rook penalty
            if (distance(sq, ksq_arr[c_idx]) > 3) {
                mg_score += sign * FE_MG[feat::FAR_R];
                eg_score += sign * FE_EG[feat::FAR_R];
            }

            // Rook trapped/buried behind king
            if (rr <= RANK_2) {
                Square ksq = ksq_arr[c_idx];
                int fdist = std::abs(file_of(sq) - file_of(ksq));
                bool king_between = (c == WHITE)
                    ? (rank_of(ksq) <= rank_of(sq) && fdist <= 1)
                    : (rank_of(ksq) >= rank_of(sq) && fdist <= 1);
                if (king_between && mob <= 4) {
                    CastlingRight ks_cr = c == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE;
                    CastlingRight qs_cr = c == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE;
                    bool has_castling = pos.castling_allowed(c, ks_cr) || pos.castling_allowed(c, qs_cr);
                    if (has_castling) {
                        mg_score += sign * FE_MG[feat::ROOK_TRAP_C];
                        eg_score += sign * FE_EG[feat::ROOK_TRAP_C];
                    } else {
                        mg_score += sign * FE_MG[feat::ROOK_TRAP_NC];
                        eg_score += sign * FE_EG[feat::ROOK_TRAP_NC];
                    }
                }
            }

            // Rook on blocked file: own pawns ahead restrict activity
            {
                Bitboard ahead_pawns;
                if (c == WHITE) {
                    Bitboard below_and_same = 0;
                    for (int r = RANK_1; r <= rank_of(sq); ++r)
                        below_and_same |= rank_bb(Rank(r));
                    ahead_pawns = our_pawns & file_bb(f) & ~below_and_same;
                } else {
                    Bitboard above_and_same = 0;
                    for (int r = rank_of(sq); r <= RANK_8; ++r)
                        above_and_same |= rank_bb(Rank(r));
                    ahead_pawns = our_pawns & file_bb(f) & ~above_and_same;
                }
                if (ahead_pawns) {
                    mg_score += sign * FE_MG[feat::ROOK_BLOCKED];
                    eg_score += sign * FE_EG[feat::ROOK_BLOCKED];
                }
            }
            } // end !tactical_only rook
        }

        // -------------------------------------------------------
        // Queens
        // -------------------------------------------------------
        Bitboard queens = pos.pieces(c, QUEEN);
        while (queens) {
            Square sq = pop_lsb(queens);
            mg_score += sign * (PieceValueMG[QUEEN] + PST_MG_TABLE[int(c)][int(QUEEN)][int(sq)]);
            eg_score += sign * (PieceValueEG[QUEEN] + PST_EG_TABLE[int(c)][int(QUEEN)][int(sq)]);

            // Queen mobility: x-ray through own bishops/rooks
            Bitboard attacks = bb_diag_attacks(sq, occupied ^ pos.pieces(c, BISHOP))
                             | rook_attacks_bb(sq, occupied ^ pos.pieces(c, ROOK));
            attacks_by[c][QUEEN] |= attacks;
            all_attacks[c] |= attacks;

            if (!tactical_only) {
            int mob = popcount(attacks & mob_area & ~pos.pieces(c));
            mob = std::min(mob, QUEEN_MOB_MAX);
            mg_score += sign * QueenMobilityMG[mob];
            eg_score += sign * QueenMobilityEG[mob];

            // Far queen penalty
            if (distance(sq, ksq_arr[c_idx]) > 3) {
                mg_score += sign * FE_MG[feat::FAR_Q];
                eg_score += sign * FE_EG[feat::FAR_Q];
            }
            } // end !tactical_only queen

            // Weak queen: pinned to own king (forced passivity)
            // NOTE: pos.pinned() returns enemy sniper positions, not our pinned pieces.
            // The weak queen concept is handled implicitly by mobility (pinned queen = low mob).
            // Removing explicit penalty as block_checkers has Color issues in eval loop.
        }


        // -------------------------------------------------------
        // King
        // -------------------------------------------------------
        Square ksq = ksq_arr[c_idx];
        mg_score += sign * (PieceValueMG[KING] + PST_MG_TABLE[int(c)][int(KING)][int(ksq)]);
        eg_score += sign * (PieceValueEG[KING] + PST_EG_TABLE[int(c)][int(KING)][int(ksq)]);

        if (!tactical_only) {
        // King pawn shield (MG only: safety matters in middlegame)
        Rank krank = rank_of(ksq);
        File kfile = file_of(ksq);
        bool on_back = (c == WHITE && krank <= RANK_2) || (c == BLACK && krank >= RANK_7);
        if (on_back) {
            for (int r = 1; r <= 3; ++r) {
                int weight = (r == 1) ? FE_MG[feat::SHIELD_R1]
                             : (r == 2) ? FE_MG[feat::SHIELD_R2]
                             : FE_MG[feat::SHIELD_R3];
                for (int df = -1; df <= 1; ++df) {
                    File sf = File(int(kfile) + df);
                    if (sf < FILE_A || sf > FILE_H) continue;
                    Square shield_sq = relative_square(c, make_square(sf, Rank(r)));
                    if (our_pawns & square_bb(shield_sq)) {
                        mg_score += sign * weight;
                    }
                }
            }

            // Per-file pawn shield: resolve the file dimension the coarse
            // SHIELD_R1-3 weights collapse: king-file, adjacent, and
            // next-adjacent shelter are worth different amounts (SF's shelter
            // table is per (king_file, pawn_file, rank)). HOLE_* are the
            // own-pawn-missing flags (OPEN_KFILE/OPEN_ADJ count enemy pawns
            // as cover).
            {
                int kf_cnt[3] = {0, 0, 0}, adj_cnt[3] = {0, 0, 0}, ext_cnt[3] = {0, 0, 0};
                for (int df = -2; df <= 2; ++df) {
                    File sf = File(int(kfile) + df);
                    if (sf < FILE_A || sf > FILE_H) continue;
                    for (int r = 1; r <= 3; ++r) {
                        if (!(our_pawns & square_bb(relative_square(c, make_square(sf, Rank(r)))))) continue;
                        if (df == 0)      ++kf_cnt[r - 1];
                        else if (df == -1 || df == 1) ++adj_cnt[r - 1];
                        else              ++ext_cnt[r - 1];
                    }
                }
                int hole_kf = (our_pawns & file_bb(kfile)) ? 0 : 1;
                int hole_adj = 0;
                if (kfile > FILE_A && !(our_pawns & file_bb(File(kfile - 1)))) ++hole_adj;
                if (kfile < FILE_H && !(our_pawns & file_bb(File(kfile + 1)))) ++hole_adj;
                for (int r = 1; r <= 3; ++r) {
                    mg_score += sign * kf_cnt[r - 1]  * FE_MG[feat::SHIELD_KF_R1 + r - 1];
                    eg_score += sign * kf_cnt[r - 1]  * FE_EG[feat::SHIELD_KF_R1 + r - 1];
                    mg_score += sign * adj_cnt[r - 1] * FE_MG[feat::SHIELD_ADJ_R1 + r - 1];
                    eg_score += sign * adj_cnt[r - 1] * FE_EG[feat::SHIELD_ADJ_R1 + r - 1];
                    mg_score += sign * ext_cnt[r - 1] * FE_MG[feat::SHIELD_EXT_R1 + r - 1];
                    eg_score += sign * ext_cnt[r - 1] * FE_EG[feat::SHIELD_EXT_R1 + r - 1];
                }
                mg_score += sign * hole_kf  * FE_MG[feat::HOLE_KF];
                eg_score += sign * hole_kf  * FE_EG[feat::HOLE_KF];
                mg_score += sign * hole_adj * FE_MG[feat::HOLE_ADJ];
                eg_score += sign * hole_adj * FE_EG[feat::HOLE_ADJ];
            }

            Bitboard all_pawns = pos.pieces(PAWN);
            if (!(all_pawns & file_bb(kfile))) mg_score += sign * FE_MG[feat::OPEN_KFILE];
            if (kfile > FILE_A && !(all_pawns & file_bb(File(kfile - 1)))) mg_score += sign * FE_MG[feat::OPEN_ADJ];
            if (kfile < FILE_H && !(all_pawns & file_bb(File(kfile + 1)))) mg_score += sign * FE_MG[feat::OPEN_ADJ];

            for (int df = -1; df <= 1; ++df) {
                File storm_file = File(int(kfile) + df);
                if (storm_file < FILE_A || storm_file > FILE_H) continue;
                Bitboard enemy_file_pawns = their_pawns & file_bb(storm_file);
                while (enemy_file_pawns) {
                    Square psq = pop_lsb(enemy_file_pawns);
                    Rank pr = relative_rank(c, rank_of(psq));
                    if (pr >= RANK_4) {
                        mg_score += sign * (pr - 3) * FE_MG[feat::STORM];
                    }
                }
            }
        }

        // Castling evaluation
        bool castled = false;
        if (c == WHITE && krank == RANK_1 && (kfile == FILE_G || kfile == FILE_C)) castled = true;
        if (c == BLACK && krank == RANK_8 && (kfile == FILE_G || kfile == FILE_C)) castled = true;
        if (castled) { mg_score += sign * FE_MG[feat::CASTLED]; eg_score += sign * FE_EG[feat::CASTLED]; }

        CastlingRight ks_cr = c == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE;
        CastlingRight qs_cr = c == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE;
        if (!pos.castling_allowed(c, ks_cr) && !pos.castling_allowed(c, qs_cr) && !castled) {
            mg_score += sign * FE_MG[feat::NOCASTLE];
            eg_score += sign * FE_EG[feat::NOCASTLE];
        }
        } // end !tactical_only king

        // -------------------------------------------------------
        // Threat evaluation
        // -------------------------------------------------------
        {
            Bitboard their_pieces = pos.pieces(them);

            // Razor-interaction input (E2b): every enemy piece we attack
            thr_cnt_arr[c_idx] = popcount(their_pieces & all_attacks[c]);
            // Pawn threats: cheapest attacker = most valuable threats
            Bitboard threats = their_pieces & attacks_by[c][PAWN];
            while (threats) {
                PieceType pt = piece_type_of(pos.piece_on(pop_lsb(threats)));
                if (pt < KING) {
                    mg_score += sign * PawnThreatMG[pt];
                    eg_score += sign * PawnThreatEG[pt];
                }
            }
            // Knight threats
            threats = their_pieces & attacks_by[c][KNIGHT];
            while (threats) {
                PieceType pt = piece_type_of(pos.piece_on(pop_lsb(threats)));
                if (pt < KING) {
                    mg_score += sign * KnightThreatMG[pt];
                    eg_score += sign * KnightThreatEG[pt];
                }
            }
            // Bishop threats
            threats = their_pieces & attacks_by[c][BISHOP];
            while (threats) {
                PieceType pt = piece_type_of(pos.piece_on(pop_lsb(threats)));
                if (pt < KING) {
                    mg_score += sign * BishopThreatMG[pt];
                    eg_score += sign * BishopThreatEG[pt];
                }
            }
            // Rook threats
            threats = their_pieces & attacks_by[c][ROOK];
            while (threats) {
                PieceType pt = piece_type_of(pos.piece_on(pop_lsb(threats)));
                if (pt < KING) {
                    mg_score += sign * RookThreatMG[pt];
                    eg_score += sign * RookThreatEG[pt];
                }
            }
            // Queen threats
            threats = their_pieces & attacks_by[c][QUEEN];
            while (threats) {
                PieceType pt = piece_type_of(pos.piece_on(pop_lsb(threats)));
                if (pt < KING) {
                    mg_score += sign * QueenThreatMG[pt];
                    eg_score += sign * QueenThreatEG[pt];
                }
            }
            // Hanging pawns: enemy pawns undefended and attacked by us
            Bitboard hanging_pawns = pos.pieces(them, PAWN) & ~all_attacks[them] & all_attacks[c];
            if (hanging_pawns) {
                mg_score += sign * FE_MG[feat::HANG_PAWN] * popcount(hanging_pawns);
                eg_score += sign * FE_EG[feat::HANG_PAWN] * popcount(hanging_pawns);
            }
            // Hanging pieces: enemy minor/major pieces undefended and attacked by us
            // Principle: a loose piece must move or be captured, creating tempo advantage
            Bitboard hanging_pieces = (pos.pieces(them, KNIGHT) | pos.pieces(them, BISHOP)
                                     | pos.pieces(them, ROOK) | pos.pieces(them, QUEEN))
                                     & ~all_attacks[them] & all_attacks[c];
            if (hanging_pieces) {
                hang_cnt_arr[c_idx] = popcount(hanging_pieces);
                mg_score += sign * FE_MG[feat::HANG_PIECE] * hang_cnt_arr[c_idx];
                eg_score += sign * FE_EG[feat::HANG_PIECE] * hang_cnt_arr[c_idx];
            }
            // Pinned enemy pieces: pieces between their king and our sliders
            // Principle: a pinned piece can't move without exposing its king (Nimzowitsch)
            {
                Square their_ksq = ksq_arr[c_idx ^ 1];
                Bitboard our_sliders = (pos.pieces(c, ROOK, QUEEN) | pos.pieces(c, BISHOP, QUEEN));
                Bitboard enemy_pinned = BB_EMPTY;
                while (our_sliders) {
                    Square sniper = pop_lsb(our_sliders);
                    Bitboard ray_sniper = (piece_type_of(pos.piece_on(sniper)) == BISHOP)
                        ? bb_diag_attacks(their_ksq, Bitboard(0)) : rook_attacks_bb(their_ksq, Bitboard(0));
                    if (!(ray_sniper & square_bb(sniper))) continue;
                    Bitboard between = between_bb(their_ksq, sniper) & occupied;
                    if (between && !more_than_one(between) && (between & pos.pieces(them))) {
                        enemy_pinned |= between;
                    }
                }
                if (enemy_pinned) {
                    int pin_count = popcount(enemy_pinned);
                    mg_score += sign * pin_count * FE_MG[feat::PINNED];
                    eg_score += sign * pin_count * FE_EG[feat::PINNED];
                }
            }
        }
    }

    // -------------------------------------------------------
    // Early eval exit: if score is clearly decisive after
    // material+PST+pawns+threats+mobility, skip expensive
    // positional terms (space, king safety).
    // Remaining terms typically add +-150cp max.
    // -------------------------------------------------------
    if (!tactical_only) {
        int quick_phase = popcount(pos.pieces(KNIGHT)) + popcount(pos.pieces(BISHOP))
                        + popcount(pos.pieces(ROOK)) * 2 + popcount(pos.pieces(QUEEN)) * 4;
        quick_phase = std::min(24, quick_phase);
        int quick_score = (mg_score * quick_phase + eg_score * (24 - quick_phase)) / 24;
        if (quick_score > 500 || quick_score < -500) {
            // Skip space, imbalance calc, king safety (position is decisive)
            int sf = scale_factor(pos, eg_score);
            Score eg_scaled = eg_score * sf / 32;
            Score score = (mg_score * quick_phase + eg_scaled * (24 - quick_phase)) / 24;
            Score tempo = (15 * quick_phase + 5 * (24 - quick_phase)) / 24;
            score += (pos.side_to_move() == WHITE) ? tempo : -tempo;
            return pos.side_to_move() == WHITE ? score : -score;
        }
    }

    // -------------------------------------------------------
    // Space: control of central squares behind our pawns
    // -------------------------------------------------------
    if (!tactical_only) {
    {
        int space[2] = {0, 0};
        int pawn_count[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            Bitboard our_pawns = pos.pieces(Color(c), PAWN);
            pawn_count[c] = popcount(our_pawns);
            Bitboard our_pawn_attacks = pawn_attacks_bb(Color(c), our_pawns);
            Bitboard their_pawn_attacks = pawn_attacks_bb(Color(c ^ 1), pos.pieces(Color(c ^ 1), PAWN));
            Bitboard space_area = (BB_FILE_C | BB_FILE_D | BB_FILE_E | BB_FILE_F)
                                 & (our_pawn_attacks & ~their_pawn_attacks);
            space[c] = popcount(space_area);
        }
        if (pawn_count[WHITE] > pawn_count[BLACK]) {
            mg_score += space[WHITE] * FE_MG[feat::SPACE_OWN] + space[BLACK] * FE_MG[feat::SPACE_OPP];
        } else if (pawn_count[BLACK] > pawn_count[WHITE]) {
            mg_score -= space[BLACK] * FE_MG[feat::SPACE_OWN] + space[WHITE] * FE_MG[feat::SPACE_OPP];
        }
    }
    } // end !tactical_only space

    // -------------------------------------------------------
    // Material imbalance: bishop value increases with fewer pawns
    // Principle: in open positions (few pawns), bishops shine
    // -------------------------------------------------------
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Sign sign = (c_idx == 0) ? 1 : -1;
        int pawns = popcount(pos.pieces(c, PAWN));
        int bishops = bishop_count[c_idx];
        if (bishops >= 1) {
            mg_score += sign * (FE_MG[feat::IMBAL_CONST] + pawns * FE_MG[feat::IMBAL_PAWN]);
            eg_score += sign * (FE_EG[feat::IMBAL_CONST] + pawns * FE_EG[feat::IMBAL_PAWN]);
        }
    }

    // Bishop pair: two bishops cover both color complexes
    if (bishop_count[WHITE] >= 2) { mg_score += FE_MG[feat::BISHOP_PAIR]; eg_score += FE_EG[feat::BISHOP_PAIR]; }
    if (bishop_count[BLACK] >= 2) { mg_score -= FE_MG[feat::BISHOP_PAIR]; eg_score -= FE_EG[feat::BISHOP_PAIR]; }

    // Imbalance polynomial: pairwise piece-count interactions the linear
    // material terms cannot express. Rooks devalue with own pawns (they want
    // open files). NN pair lacks square-color coverage. N+B complements.
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Sign sign = (c_idx == 0) ? 1 : -1;
        int rooks = popcount(pos.pieces(c, ROOK));
        int pawns = popcount(pos.pieces(c, PAWN));
        int knights = popcount(pos.pieces(c, KNIGHT));
        mg_score += sign * rooks * pawns * FE_MG[feat::ROOK_PAWN];
        eg_score += sign * rooks * pawns * FE_EG[feat::ROOK_PAWN];
        if (knights >= 2) { mg_score += sign * FE_MG[feat::NN_PAIR]; eg_score += sign * FE_EG[feat::NN_PAIR]; }
        if (knights >= 1 && bishop_count[c_idx] >= 1) { mg_score += sign * FE_MG[feat::NB_PAIR]; eg_score += sign * FE_EG[feat::NB_PAIR]; }
    }

    // Overloaded defenders (rung 8): a piece that is the SOLE defender of
    // 2+ own attacked pieces carries a latent tactic, the punch corpus's
    // dominant motif (mutual back-rank defenders, pawn-fork victims).
    // Prices the structural weakness before the tactic exists, the regime
    // where all engines' depth-limited evals agree and lose (gap analysis).
    if (!tactical_only) {
        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            Color c = Color(c_idx);
            Color them = Color(c_idx ^ 1);
            Sign sign = (c_idx == 0) ? 1 : -1;
            Bitboard attacked_ours = pos.pieces(c) & all_attacks[them];
            attacked_ours &= ~(pos.pieces(c, PAWN) | pos.pieces(c, KING));
            int loads[64] = {0};
            Bitboard scan = attacked_ours;
            while (scan) {
                Square t = pop_lsb(scan);
                Bitboard defs = pos.attackers_to(t) & pos.pieces(c) & ~pos.pieces(c, KING);
                if (popcount(defs) == 1) ++loads[int(lsb(defs))];
            }
            int over2 = 0, over3 = 0;
            for (int s = 0; s < 64; ++s) {
                if (loads[s] >= 3) ++over3;
                else if (loads[s] == 2) ++over2;
            }
            if (over2) { mg_score -= sign * over2 * FE_MG[feat::OVERLOAD2]; eg_score -= sign * over2 * FE_EG[feat::OVERLOAD2]; }
            if (over3) { mg_score -= sign * over3 * FE_MG[feat::OVERLOAD3]; eg_score -= sign * over3 * FE_EG[feat::OVERLOAD3]; }
        }
    }

    // Knight bonus with many pawns: knights can jump over pawn chains,
    // making them relatively stronger in closed positions (many pawns).
    // Bishop advantage with few pawns is already handled by imbalance term.
    {
        int w_pawns = popcount(pos.pieces(WHITE, PAWN));
        int b_pawns = popcount(pos.pieces(BLACK, PAWN));
        int total_pawns = w_pawns + b_pawns;
        // With 16 pawns (impossible): max bonus. With 0 pawns: no bonus.
        int knight_adj = total_pawns - 8;  // -8 to +8 range (typical: 0 to 8)
        int w_knights = popcount(pos.pieces(WHITE, KNIGHT));
        int b_knights = popcount(pos.pieces(BLACK, KNIGHT));
        if (knight_adj > 0) {
            mg_score += w_knights * knight_adj * FE_MG[feat::KNIGHT_PAWN];
            mg_score -= b_knights * knight_adj * FE_MG[feat::KNIGHT_PAWN];
            eg_score += w_knights * knight_adj * FE_EG[feat::KNIGHT_PAWN];
            eg_score -= b_knights * knight_adj * FE_EG[feat::KNIGHT_PAWN];
        }
    }

    // -------------------------------------------------------
    // Trade-down bonus (Kaufman): the side ahead in non-pawn material benefits
    // as pieces come off the board (simplifying toward a winning endgame).
    // Aids conversion, the documented late-game weakness. EG-only, symmetric.
    // -------------------------------------------------------
    {
        int w_np_mat = popcount(pos.pieces(WHITE, KNIGHT)) * PieceValueEG[KNIGHT]
                     + popcount(pos.pieces(WHITE, BISHOP)) * PieceValueEG[BISHOP]
                     + popcount(pos.pieces(WHITE, ROOK))   * PieceValueEG[ROOK]
                     + popcount(pos.pieces(WHITE, QUEEN))  * PieceValueEG[QUEEN];
        int b_np_mat = popcount(pos.pieces(BLACK, KNIGHT)) * PieceValueEG[KNIGHT]
                     + popcount(pos.pieces(BLACK, BISHOP)) * PieceValueEG[BISHOP]
                     + popcount(pos.pieces(BLACK, ROOK))   * PieceValueEG[ROOK]
                     + popcount(pos.pieces(BLACK, QUEEN))  * PieceValueEG[QUEEN];
        int nonpawn_pieces = popcount(pos.pieces(KNIGHT)) + popcount(pos.pieces(BISHOP))
                           + popcount(pos.pieces(ROOK))   + popcount(pos.pieces(QUEEN));
        int simplification = 14 - nonpawn_pieces;  // 0 at start position, grows as pieces trade
        if (simplification > 0) {
            int diff = w_np_mat - b_np_mat;  // white-relative non-pawn material
            eg_score += FE_EG[feat::TRADEDOWN] * (diff * simplification / 256);
        }
    }

    // -------------------------------------------------------
    // King safety: sigmoid danger model (Hill equation)
    // Selective: skip if no enemy minor/major pieces near king zone
    // -------------------------------------------------------
    int ks_au_arr[2] = {0, 0};  // per-side attack units (context eval input)
    if (!tactical_only) {
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Color them = Color(c_idx ^ 1);
        Sign sign = (c_idx == 0) ? 1 : -1;
        Square our_ksq = ksq_arr[c_idx];

        // King zone: king attacks + one rank toward enemy
        Bitboard king_zone = king_attacks_bb(our_ksq) | square_bb(our_ksq);
        Rank fwd = (c == WHITE) ? Rank(rank_of(our_ksq) + 1) : Rank(rank_of(our_ksq) - 1);
        if (fwd >= RANK_1 && fwd <= RANK_8) {
            for (File f = FILE_A; f <= FILE_H; f = File(f + 1)) {
                king_zone |= square_bb(make_square(f, fwd));
            }
        }

        // Fast pre-check: are there enemy minor/major pieces near king?
        Bitboard enemy_pieces_near = pos.pieces(them) & king_zone;
        enemy_pieces_near &= ~(pos.pieces(them, PAWN) | pos.pieces(them, KING));
        if (!enemy_pieces_near) continue;

        int attack_units = 0;
        int attacker_count = 0;

        // Safe squares: not defended by our pawns
        Bitboard our_pawn_attacks = pawn_attacks_bb(c, pos.pieces(c, PAWN));
        Bitboard safe = ~our_pawn_attacks;

        // Precompute king check rays (invariant across piece loops)
        Bitboard king_diag_rays = bb_diag_attacks(our_ksq, Bitboard(0));
        Bitboard king_orth_rays = rook_attacks_bb(our_ksq, Bitboard(0));

        // Pawn attacks on king zone
        Bitboard enemy_pawns = pos.pieces(them, PAWN);
        Bitboard ep = enemy_pawns;
        while (ep) {
            Square psq = pop_lsb(ep);
            if (pawn_attacks_bb(them, square_bb(psq)) & king_zone) {
                attack_units += 2;
                attacker_count++;
            }
        }

        // Knight attacks + safe check bonus
        Bitboard enemy_kn = pos.pieces(them, KNIGHT);
        while (enemy_kn) {
            Square ksq2 = pop_lsb(enemy_kn);
            Bitboard kn_attacks = knight_attacks_bb(ksq2);
            if (kn_attacks & king_zone) {
                attack_units += 4;
                attacker_count++;
            }
            Bitboard kn_checks = kn_attacks & king_attacks_bb(our_ksq);
            if (kn_checks & safe) attack_units += 10;
        }

        // Bishop attacks + safe check bonus
        Bitboard enemy_bi = pos.pieces(them, BISHOP);
        while (enemy_bi) {
            Square bsq = pop_lsb(enemy_bi);
            Bitboard bi_attacks = bishop_attacks_bb(bsq, occupied);
            if (bi_attacks & king_zone) {
                attack_units += 3;
                attacker_count++;
            }
            Bitboard bi_checks = bi_attacks & king_diag_rays;
            if (bi_checks & safe) attack_units += 8;
        }

        // Rook attacks + safe check bonus
        Bitboard enemy_ro = pos.pieces(them, ROOK);
        while (enemy_ro) {
            Square rsq = pop_lsb(enemy_ro);
            Bitboard ro_attacks = rook_attacks_bb(rsq, occupied);
            if (ro_attacks & king_zone) {
                attack_units += 5;
                attacker_count++;
            }
            Bitboard ro_checks = ro_attacks & king_orth_rays;
            if (ro_checks & safe) attack_units += 12;
        }

        // Queen attacks + safe check bonus
        Bitboard enemy_qu = pos.pieces(them, QUEEN);
        while (enemy_qu) {
            Square qsq = pop_lsb(enemy_qu);
            Bitboard qu_attacks = queen_attacks_bb(qsq, occupied);
            if (qu_attacks & king_zone) {
                attack_units += 7;
                attacker_count++;
            }
            Bitboard qu_checks = qu_attacks & (king_diag_rays | king_orth_rays);
            if (qu_checks & safe) attack_units += 16;
        }

        // Only evaluate king safety if 2+ attackers
        if (attacker_count >= 2) {
            // Quadratic danger: au^2 / 8 (no hard cap, grows naturally)
            int au_pos = std::max(0, attack_units);
            ks_au_arr[c_idx] = au_pos;
            int au_danger_mg = (au_pos * au_pos) / 8;
            int danger_eg = au_pos / 2;

            // No queen: much less dangerous
            if (!enemy_qu) au_danger_mg = au_danger_mg / 4;
            // No queen and no rook: even less dangerous
            if (!enemy_qu && !enemy_ro) au_danger_mg = au_danger_mg / 4;

            // King flight: fewer safe escape squares = more dangerous
            Bitboard king_moves = king_attacks_bb(our_ksq);
            Bitboard safe_king_squares = king_moves & ~pos.pieces(c) & ~all_attacks[them];
            int flight = popcount(safe_king_squares);
            int flight_mg = (flight <= 1) ? FE_MG[feat::KS_FLIGHT1]
                          : (flight == 2) ? FE_MG[feat::KS_FLIGHT2] : 0;
            int flight_eg = (flight <= 1) ? FE_EG[feat::KS_FLIGHT1]
                          : (flight == 2) ? FE_EG[feat::KS_FLIGHT2] : 0;

            mg_score -= sign * (FE_MG[feat::KS_AU] * au_danger_mg + flight_mg);
            eg_score -= sign * (FE_EG[feat::KS_AU] * danger_eg + flight_eg);

            // Danger-curve shape correction: cumulative attack-unit buckets
            // let the fit steepen/flatten the hand-shaped au^2/8 curve in
            // the tail (measured: our eval ~2x compressed vs Stash on sharp
            // sac positions, the rare high-AU regime the global fit
            // underweights). Buckets apply BEFORE the no-queen softening.
            for (int t = 0; t < 5; ++t) {
                if (au_pos >= 8 * (t + 1)) {
                    mg_score -= sign * FE_MG[feat::KS_AUB8 + t];
                    eg_score -= sign * FE_EG[feat::KS_AUB8 + t];
                }
            }

            // Razor-class interactions (E2b): products of the threat state and
            // king danger that the linear basis cannot express. Defender is c
            // (sign), and attacker is them. au_b caps the danger lever at 48 units.
            // E0 oracle: unrestricted interactions buy -13% MAE in the |y|>300
            // bands, the razor class where 75% of our losses begin.
            {
                int att = c_idx ^ 1;
                int au_b = std::min(au_pos, 48) / 16;
                if (au_b > 0) {
                    int hang_v = hang_cnt_arr[att] * au_b;
                    int thr_v  = thr_cnt_arr[att] * au_b;
                    int margin = 0;
                    for (int pt = PAWN; pt <= QUEEN; ++pt) {
                        margin += PieceValueMG[pt]
                            * (popcount(pos.pieces(them, PieceType(pt)))
                             - popcount(pos.pieces(c, PieceType(pt))));
                    }
                    margin = std::max(-400, std::min(400, margin));
                    int mat_v = margin / 100 * au_b;
                    if (hang_v) { mg_score -= sign * FE_MG[feat::RAZOR_HANGAU] * hang_v;
                                  eg_score -= sign * FE_EG[feat::RAZOR_HANGAU] * hang_v; }
                    if (thr_v)  { mg_score -= sign * FE_MG[feat::RAZOR_THRAU] * thr_v;
                                  eg_score -= sign * FE_EG[feat::RAZOR_THRAU] * thr_v; }
                    if (mat_v)  { mg_score -= sign * FE_MG[feat::RAZOR_MATAU] * mat_v;
                                  eg_score -= sign * FE_EG[feat::RAZOR_MATAU] * mat_v; }
                }
            }
        }
    }
    // Context eval (rung 5a, Innovation v22 Pathway D): volatility x margin.
    // Attack tension is outcome VARIANCE (measured: 45% of losses start from
    // WON positions entered into punch exchanges). When ahead, drain tension.
    // When behind, create it. The margin-sign interaction is unreachable by the
    // linear basis (why pure accuracy fixes read neutral). MG only.
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        Color c = Color(c_idx);
        Sign sign = (c_idx == 0) ? 1 : -1;
        Color them = Color(c_idx ^ 1);
        int mat_margin = 0;
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            mat_margin += PieceValueMG[pt]
                * (popcount(pos.pieces(c, PieceType(pt))) - popcount(pos.pieces(them, PieceType(pt))));
        }
        int margin_term = std::max(-600, std::min(600, mat_margin));
        // Per-side danger: when AHEAD, weight OWN king's danger (fear for your
        // king while winning). When BEHIND, weight the OPPONENT'S (prize your
        // initiative). Shared tension conflates these and penalizes the
        // ahead side for its own winning attacks (edge-case audit 5.0).
        int au_relevant = (margin_term > 0) ? ks_au_arr[c_idx] : ks_au_arr[c_idx ^ 1];
        if (margin_term == 0 || au_relevant == 0) continue;
        int v = std::min(60, au_relevant) * margin_term / 900;  // |v| <= 40
        mg_score -= sign * FE_MG[feat::VOL_CTX] * v;
    }
    } // end !tactical_only king safety

    // -------------------------------------------------------
    // Phase calculation and score interpolation
    // -------------------------------------------------------
    int phase = popcount(pos.pieces(KNIGHT)) + popcount(pos.pieces(BISHOP))
              + popcount(pos.pieces(ROOK)) * 2 + popcount(pos.pieces(QUEEN)) * 4;
    phase = std::min(24, phase);

    // Interpolate MG/EG with endgame scaling
    int sf = scale_factor(pos, eg_score);
    Score eg_scaled = eg_score * sf / 32;
    Score score = (mg_score * phase + eg_scaled * (24 - phase)) / 24;

    // Tempo bonus: having the move is worth ~15cp in MG, ~5cp in EG
    Score tempo = (15 * phase + 5 * (24 - phase)) / 24;
    score += (pos.side_to_move() == WHITE) ? tempo : -tempo;

    return pos.side_to_move() == WHITE ? score : -score;
}

// ============================================================
// Endgame scaling
// ============================================================
int scale_factor(const Position& pos, [[maybe_unused]] Value eg) {
    int wp = popcount(pos.pieces(WHITE, PAWN));
    int bp = popcount(pos.pieces(BLACK, PAWN));
    int total_pawns = wp + bp;

    // No pawns: harder to win without passed pawns
    if (total_pawns == 0) {
        int piece_count = popcount(pos.pieces()) - 4;
        return std::min(16 + piece_count * 2, 32);
    }

    // Opposite-colored bishops: drawish
    int wb = popcount(pos.pieces(WHITE, BISHOP));
    int bb = popcount(pos.pieces(BLACK, BISHOP));
    if (wb == 1 && bb == 1) {
        Square wb_sq = lsb(pos.pieces(WHITE, BISHOP));
        Square bb_sq = lsb(pos.pieces(BLACK, BISHOP));
        bool wb_light = ((int(wb_sq) + (wb_sq / 8)) % 2) == 0;
        bool bb_light = ((int(bb_sq) + (bb_sq / 8)) % 2) == 0;
        if (wb_light != bb_light) {
            int piece_count = popcount(pos.pieces()) - 4;
            if (piece_count > 0) {
                return std::min(18 + piece_count * 2, 32);
            } else {
                return std::min(18 + total_pawns, 32);
            }
        }
    }

    // Lone queen vs multiple minor pieces
    int w_queens = popcount(pos.pieces(WHITE, QUEEN));
    int b_queens = popcount(pos.pieces(BLACK, QUEEN));
    int w_minors = popcount(pos.pieces(WHITE, KNIGHT)) + popcount(pos.pieces(WHITE, BISHOP));
    int b_minors = popcount(pos.pieces(BLACK, KNIGHT)) + popcount(pos.pieces(BLACK, BISHOP));
    if (w_queens == 1 && b_queens == 0 && b_minors >= 2 && wp == 0) return 20;
    if (b_queens == 1 && w_queens == 0 && w_minors >= 2 && bp == 0) return 20;

    return 32;
}

// ============================================================
// Initialization: mirror PST tables for BLACK
// ============================================================

// Push the fitted coefficients (FE_MG/FE_EG) into the runtime tables. The
// static initializers above are the pre-fit defaults. This runs first in
// init_evaluation(), so the tables always reflect the fitted coefficients.
static void init_fitted_eval() {
    using namespace feat;
    for (int pt = 0; pt < 5; ++pt) {
        PieceValueMG[pt] = FE_MG[MAT + pt];
        PieceValueEG[pt] = FE_EG[MAT + pt];
    }
    for (int pt = 0; pt < 6; ++pt)
        for (int s = 0; s < 64; ++s) {
            PST_MG_TABLE[WHITE][pt][s] = FE_MG[PST + pt * 64 + s];
            PST_EG_TABLE[WHITE][pt][s] = FE_EG[PST + pt * 64 + s];
        }
    for (int i = 0; i < 9;  ++i) { KnightMobilityMG[i] = FE_MG[MOB_N + i]; KnightMobilityEG[i] = FE_EG[MOB_N + i]; }
    for (int i = 0; i < 14; ++i) { BishopMobilityMG[i] = FE_MG[MOB_B + i]; BishopMobilityEG[i] = FE_EG[MOB_B + i]; }
    for (int i = 0; i < 15; ++i) { RookMobilityMG[i]   = FE_MG[MOB_R + i]; RookMobilityEG[i]   = FE_EG[MOB_R + i]; }
    for (int i = 0; i < 28; ++i) { QueenMobilityMG[i]  = FE_MG[MOB_Q + i]; QueenMobilityEG[i]  = FE_EG[MOB_Q + i]; }

    int* thr_mg[5] = { PawnThreatMG, KnightThreatMG, BishopThreatMG, RookThreatMG, QueenThreatMG };
    int* thr_eg[5] = { PawnThreatEG, KnightThreatEG, BishopThreatEG, RookThreatEG, QueenThreatEG };
    for (int a = 0; a < 5; ++a)
        for (int p = 0; p < 5; ++p) {
            thr_mg[a][p] = FE_MG[THR + a * 5 + p];
            thr_eg[a][p] = FE_EG[THR + a * 5 + p];
        }

    // Phalanx/Passed fire up to relative rank 7 (7th-rank pawns). Cand is
    // guarded r<=6 by construction.
    for (int r = 1; r <= 7; ++r) {
        PhalanxMG[r] = FE_MG[PAWN_PHALANX + r - 1];
        PhalanxEG[r] = FE_EG[PAWN_PHALANX + r - 1];
        PassedMG[r]  = FE_MG[PAWN_PASSED + r - 1];
        PassedEG[r]  = FE_EG[PAWN_PASSED + r - 1];
    }
    for (int sup = 0; sup < 2; ++sup)
        for (int r = 1; r <= 6; ++r) {
            CandMG[sup][r] = FE_MG[PAWN_CAND + sup * 7 + r - 1];
            CandEG[sup][r] = FE_EG[PAWN_CAND + sup * 7 + r - 1];
        }
}

void init_evaluation() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    init_fitted_eval();

    // BLACK PST = mirror of WHITE (flip ranks)
    for (int pt = 0; pt < 8; ++pt) {
        for (int s = 0; s < 64; ++s) {
            PST_MG_TABLE[BLACK][pt][s] = PST_MG_TABLE[WHITE][pt][s ^ 56];
            PST_EG_TABLE[BLACK][pt][s] = PST_EG_TABLE[WHITE][pt][s ^ 56];
        }
    }

    std::memset(pawn_table, 0, sizeof(pawn_table));
}

// Sync mutable arrays from g_params (called by tuner before each MSE computation)
void sync_eval_params() {
    PieceValueMG[PAWN]   = g_params[PAWN_VALUE_MG];
    PieceValueEG[PAWN]   = g_params[PAWN_VALUE_EG];
    PieceValueMG[KNIGHT] = g_params[KNIGHT_VALUE_MG];
    PieceValueEG[KNIGHT] = g_params[KNIGHT_VALUE_EG];
    PieceValueMG[BISHOP] = g_params[BISHOP_VALUE_MG];
    PieceValueEG[BISHOP] = g_params[BISHOP_VALUE_EG];
    PieceValueMG[ROOK]   = g_params[ROOK_VALUE_MG];
    PieceValueEG[ROOK]   = g_params[ROOK_VALUE_EG];
    PieceValueMG[QUEEN]  = g_params[QUEEN_VALUE_MG];
    PieceValueEG[QUEEN]  = g_params[QUEEN_VALUE_EG];

    // Mobility lookup tables
    for (int i = 0; i < 9; i++) {
        KnightMobilityMG[i] = g_params[KNIGHT_MOB_MG_0 + i];
        KnightMobilityEG[i] = g_params[KNIGHT_MOB_EG_0 + i];
    }
    for (int i = 0; i < 14; i++) {
        BishopMobilityMG[i] = g_params[BISHOP_MOB_MG_0 + i];
        BishopMobilityEG[i] = g_params[BISHOP_MOB_EG_0 + i];
    }
    for (int i = 0; i < 15; i++) {
        RookMobilityMG[i] = g_params[ROOK_MOB_MG_0 + i];
        RookMobilityEG[i] = g_params[ROOK_MOB_EG_0 + i];
    }
    for (int i = 0; i < 28; i++) {
        QueenMobilityMG[i] = g_params[QUEEN_MOB_MG_0 + i];
        QueenMobilityEG[i] = g_params[QUEEN_MOB_EG_0 + i];
    }
}

void clear_pawn_table() {
    std::memset(pawn_table, 0, sizeof(pawn_table));
}

} // namespace luminex

// =====================================================================================================================
// The tuner parameters' values
// =====================================================================================================================

#include <cstring>

namespace luminex {

std::array<int, PARAM_COUNT> g_params;

void init_tuner_params() {
    // Material values
    g_params[PAWN_VALUE_MG]   = 90;
    g_params[PAWN_VALUE_EG]   = 100;
    g_params[KNIGHT_VALUE_MG] = 320;
    g_params[KNIGHT_VALUE_EG] = 290;
    g_params[BISHOP_VALUE_MG] = 340;
    g_params[BISHOP_VALUE_EG] = 310;
    g_params[ROOK_VALUE_MG]   = 500;
    g_params[ROOK_VALUE_EG]   = 530;
    g_params[QUEEN_VALUE_MG]  = 960;
    g_params[QUEEN_VALUE_EG]  = 940;

    // Knight mobility tables: -60 + 15*i (MG), -75 + 18*i (EG)
    for (int i = 0; i < 9; i++) {
        g_params[KNIGHT_MOB_MG_0 + i] = -60 + 15 * i;
        g_params[KNIGHT_MOB_EG_0 + i] = -75 + 18 * i;
    }

    // Bishop mobility tables: -48 + 7*i (MG), -56 + 9*i (EG)
    for (int i = 0; i < 14; i++) {
        g_params[BISHOP_MOB_MG_0 + i] = -48 + 7 * i;
        g_params[BISHOP_MOB_EG_0 + i] = -56 + 9 * i;
    }

    // Rook mobility tables: -38 + 5*i (MG), -48 + 7*i (EG)
    for (int i = 0; i < 15; i++) {
        g_params[ROOK_MOB_MG_0 + i] = -38 + 5 * i;
        g_params[ROOK_MOB_EG_0 + i] = -48 + 7 * i;
    }

    // Queen mobility tables: -28 + 2*i (MG), -38 + 3*i (EG)
    for (int i = 0; i < 28; i++) {
        g_params[QUEEN_MOB_MG_0 + i] = -28 + 2 * i;
        g_params[QUEEN_MOB_EG_0 + i] = -38 + 3 * i;
    }

    // Bishop pair, rooks on open and half-open files
    g_params[BISHOP_PAIR_MG]    = 40;
    g_params[BISHOP_PAIR_EG]    = 100;
    g_params[ROOK_OPEN_FILE_MG] = 25;
    g_params[ROOK_OPEN_FILE_EG] = 40;
    g_params[ROOK_SEMI_OPEN_MG] = 15;
    g_params[ROOK_SEMI_OPEN_EG] = 20;
}

} // namespace luminex
