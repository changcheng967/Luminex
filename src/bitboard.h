#pragma once

#include "types.h"

// =====================================================================================================================
// Bitboards
// =====================================================================================================================

#include <algorithm>
#include <array>
#include <bit>      // std::countr_zero, std::countl_zero, std::popcount (C++20)
#include <cstdint>
#include <utility>  // std::to_underlying (C++23)

namespace luminex {

using Bitboard = uint64_t;

constexpr Bitboard BB_EMPTY = 0ULL;
constexpr Bitboard BB_ALL = ~BB_EMPTY;

// Individual squares
constexpr Bitboard BB_SQUARES[64] = {
    0x0000000000000001ULL, 0x0000000000000002ULL, 0x0000000000000004ULL, 0x0000000000000008ULL,
    0x0000000000000010ULL, 0x0000000000000020ULL, 0x0000000000000040ULL, 0x0000000000000080ULL,
    0x0000000000000100ULL, 0x0000000000000200ULL, 0x0000000000000400ULL, 0x0000000000000800ULL,
    0x0000000000001000ULL, 0x0000000000002000ULL, 0x0000000000004000ULL, 0x0000000000008000ULL,
    0x0000000000010000ULL, 0x0000000000020000ULL, 0x0000000000040000ULL, 0x0000000000080000ULL,
    0x0000000000100000ULL, 0x0000000000200000ULL, 0x0000000000400000ULL, 0x0000000000800000ULL,
    0x0000000001000000ULL, 0x0000000002000000ULL, 0x0000000004000000ULL, 0x0000000008000000ULL,
    0x0000000010000000ULL, 0x0000000020000000ULL, 0x0000000040000000ULL, 0x0000000080000000ULL,
    0x0000000100000000ULL, 0x0000000200000000ULL, 0x0000000400000000ULL, 0x0000000800000000ULL,
    0x0000001000000000ULL, 0x0000002000000000ULL, 0x0000004000000000ULL, 0x0000008000000000ULL,
    0x0000010000000000ULL, 0x0000020000000000ULL, 0x0000040000000000ULL, 0x0000080000000000ULL,
    0x0000100000000000ULL, 0x0000200000000000ULL, 0x0000400000000000ULL, 0x0000800000000000ULL,
    0x0001000000000000ULL, 0x0002000000000000ULL, 0x0004000000000000ULL, 0x0008000000000000ULL,
    0x0010000000000000ULL, 0x0020000000000000ULL, 0x0040000000000000ULL, 0x0080000000000000ULL,
    0x0100000000000000ULL, 0x0200000000000000ULL, 0x0400000000000000ULL, 0x0800000000000000ULL,
    0x1000000000000000ULL, 0x2000000000000000ULL, 0x4000000000000000ULL, 0x8000000000000000ULL
};

// Ranks
constexpr Bitboard BB_RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard BB_RANK_2 = 0x000000000000FF00ULL;
constexpr Bitboard BB_RANK_3 = 0x0000000000FF0000ULL;
constexpr Bitboard BB_RANK_4 = 0x00000000FF000000ULL;
constexpr Bitboard BB_RANK_5 = 0x000000FF00000000ULL;
constexpr Bitboard BB_RANK_6 = 0x0000FF0000000000ULL;
constexpr Bitboard BB_RANK_7 = 0x00FF000000000000ULL;
constexpr Bitboard BB_RANK_8 = 0xFF00000000000000ULL;

constexpr Bitboard BB_RANKS[8] = {
    BB_RANK_1, BB_RANK_2, BB_RANK_3, BB_RANK_4,
    BB_RANK_5, BB_RANK_6, BB_RANK_7, BB_RANK_8
};

// Files
constexpr Bitboard BB_FILE_A = 0x0101010101010101ULL;
constexpr Bitboard BB_FILE_B = 0x0202020202020202ULL;
constexpr Bitboard BB_FILE_C = 0x0404040404040404ULL;
constexpr Bitboard BB_FILE_D = 0x0808080808080808ULL;
constexpr Bitboard BB_FILE_E = 0x1010101010101010ULL;
constexpr Bitboard BB_FILE_F = 0x2020202020202020ULL;
constexpr Bitboard BB_FILE_G = 0x4040404040404040ULL;
constexpr Bitboard BB_FILE_H = 0x8080808080808080ULL;

constexpr Bitboard BB_FILES[8] = {
    BB_FILE_A, BB_FILE_B, BB_FILE_C, BB_FILE_D,
    BB_FILE_E, BB_FILE_F, BB_FILE_G, BB_FILE_H
};

// Edges and center
constexpr Bitboard BB_EDGE = BB_FILE_A | BB_FILE_H | BB_RANK_1 | BB_RANK_8;
constexpr Bitboard BB_CENTER = BB_SQUARES[D4] | BB_SQUARES[E4] | BB_SQUARES[D5] | BB_SQUARES[E5];
constexpr Bitboard BB_BIG_CENTER = (BB_RANK_4 | BB_RANK_5) & (BB_FILE_D | BB_FILE_E | BB_FILE_C | BB_FILE_F);

// Diagonals
constexpr Bitboard BB_DIAGONAL_A1H8 = 0x8040201008040201ULL;
constexpr Bitboard BB_DIAGONAL_H1A8 = 0x0102040810204080ULL;

// Corners
constexpr Bitboard BB_CORNERS = BB_SQUARES[A1] | BB_SQUARES[H1] | BB_SQUARES[A8] | BB_SQUARES[H8];

// Bitboard utility functions
constexpr Bitboard square_bb(Square s) {
    return (s >= 0 && s < 64) ? BB_SQUARES[s] : BB_EMPTY;
}
// Bit scans and counts from <bit>: constexpr on every compiler, and one
// instruction each with BMI1 and POPCNT (tzcnt, lzcnt and popcnt in x86-64-v3).
constexpr Square lsb(Bitboard b) { return static_cast<Square>(std::countr_zero(b)); }
constexpr Square msb(Bitboard b) { return static_cast<Square>(63 - std::countl_zero(b)); }
constexpr int popcount(Bitboard b) { return std::popcount(b); }
constexpr Bitboard square_bb(File f, Rank r) { return BB_SQUARES[make_square(f, r)]; }
constexpr Bitboard rank_bb(Rank r) { return BB_RANKS[r]; }
constexpr Bitboard file_bb(File f) { return BB_FILES[f]; }

inline Square pop_lsb(Bitboard& b) {
    [[assume(b != 0)]];  // every caller invokes pop_lsb only on a non-empty bitboard
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

constexpr Bitboard shift_n(Bitboard b) { return b << 8; }
constexpr Bitboard shift_s(Bitboard b) { return b >> 8; }
constexpr Bitboard shift_e(Bitboard b) { return (b << 1) & ~BB_FILE_A; }
constexpr Bitboard shift_w(Bitboard b) { return (b >> 1) & ~BB_FILE_H; }
constexpr Bitboard shift_ne(Bitboard b) { return (b << 9) & ~BB_FILE_A; }
constexpr Bitboard shift_nw(Bitboard b) { return (b << 7) & ~BB_FILE_H; }
constexpr Bitboard shift_se(Bitboard b) { return (b >> 7) & ~BB_FILE_A; }
constexpr Bitboard shift_sw(Bitboard b) { return (b >> 9) & ~BB_FILE_H; }

constexpr Bitboard pawn_attacks_bb(Color c, Bitboard b) {
    return c == WHITE ?
        ((b << 7) & ~BB_FILE_H) | ((b << 9) & ~BB_FILE_A) :
        ((b >> 7) & ~BB_FILE_A) | ((b >> 9) & ~BB_FILE_H);
}

// Pawn, knight and king attacks from one square: tables built at compile time
// from the shift formulas below, so each lookup is one load. The formulas took
// 6 to 15 shifts and masks a call, and attackers_to (for legal and SEE) calls
// all three for every square it asks about. Entry 64 is SQUARE_NONE's, empty
// as square_bb makes it.
namespace attack_tables {
constexpr Bitboard pawn_from(Color c, Square s) { return pawn_attacks_bb(c, square_bb(s)); }
constexpr Bitboard knight_from(Square s) {
    const Bitboard b = square_bb(s);
    return (((b << 17) | (b >> 15)) & ~BB_FILE_A)
         | (((b << 10) | (b >> 6))  & ~(BB_FILE_A | BB_FILE_B))
         | (((b << 6)  | (b >> 10)) & ~(BB_FILE_G | BB_FILE_H))
         | (((b << 15) | (b >> 17)) & ~BB_FILE_H);
}
constexpr Bitboard king_from(Square s) {
    const Bitboard b = square_bb(s);
    return ((b << 8) | (b >> 8))
         | ((b << 7) & ~BB_FILE_H) | ((b << 9) & ~BB_FILE_A)
         | ((b >> 7) & ~BB_FILE_A) | ((b >> 9) & ~BB_FILE_H)
         | ((b << 1) & ~BB_FILE_A) | ((b >> 1) & ~BB_FILE_H);
}
inline constexpr std::array<std::array<Bitboard, 65>, 2> PAWN = [] {
    std::array<std::array<Bitboard, 65>, 2> t{};
    for (int s = 0; s <= 64; ++s) {
        t[0][s] = pawn_from(WHITE, Square(s));
        t[1][s] = pawn_from(BLACK, Square(s));
    }
    return t;
}();
inline constexpr std::array<Bitboard, 65> KNIGHT = [] {
    std::array<Bitboard, 65> t{};
    for (int s = 0; s <= 64; ++s) t[s] = knight_from(Square(s));
    return t;
}();
inline constexpr std::array<Bitboard, 65> KING = [] {
    std::array<Bitboard, 65> t{};
    for (int s = 0; s <= 64; ++s) t[s] = king_from(Square(s));
    return t;
}();
}  // namespace attack_tables

constexpr Bitboard pawn_attacks_bb(Color c, Square s) { return attack_tables::PAWN[c == WHITE ? 0 : 1][s]; }
constexpr Bitboard knight_attacks_bb(Square s) { return attack_tables::KNIGHT[s]; }
constexpr Bitboard king_attacks_bb(Square s) { return attack_tables::KING[s]; }

// The squares strictly between two squares on one rank, file or diagonal
// (empty for any other pair), built at compile time: there is no init call to
// forget (a program that skipped one would generate illegal moves on pins).
inline constexpr std::array<std::array<Bitboard, 64>, 64> BetweenBB = [] {
    std::array<std::array<Bitboard, 64>, 64> t{};
    for (int s1 = 0; s1 < 64; ++s1)
        for (int s2 = 0; s2 < 64; ++s2) {
            const int df = s2 % 8 - s1 % 8, dr = s2 / 8 - s1 / 8;
            const int adf = df < 0 ? -df : df, adr = dr < 0 ? -dr : dr;
            if ((df == 0 && dr == 0) || (df != 0 && dr != 0 && adf != adr)) continue;
            const int step = ((dr > 0) - (dr < 0)) * 8 + ((df > 0) - (df < 0));
            Bitboard b = 0;
            for (int s = s1 + step; s != s2; s += step) b |= Bitboard(1) << s;
            t[s1][s2] = b;
        }
    return t;
}();

constexpr Bitboard between_bb(Square s1, Square s2) {
    return BetweenBB[std::to_underlying(s1)][std::to_underlying(s2)];
}

// Distance between squares
inline int distance(Square s1, Square s2) {
    int f = std::abs(int(file_of(s1)) - int(file_of(s2)));
    int r = std::abs(int(rank_of(s1)) - int(rank_of(s2)));
    return (f > r) ? f : r;
}

// Check if more than one bit is set
constexpr bool more_than_one(Bitboard b) {
    return b & (b - 1);
}

// ============================================================
// Magic Bitboard tables for sliding piece attacks
// ============================================================

// A slider's attack set is looked up by hashing the occupancy of the
// squares on its lines (the multiply-shift technique known as magic
// bitboards). Luminex's layout: each square's entry is 24 bytes, beside its
// neighbours', and indexes one exact-size table holding every rook attack
// set, then every bishop one. The multipliers are our own search's.
struct SliderHash {
    Bitboard mask;     // the squares whose occupancy changes the attack set
    Bitboard factor;   // multiplies that occupancy into a perfect index
    uint32_t offset;   // this square's first slot in SliderAttacks
    uint32_t shift;    // 64 less the index's bits
};

constexpr int ROOK_ATTACK_SLOTS = 102400;    // sum over squares of 2^(mask bits)
constexpr int BISHOP_ATTACK_SLOTS = 5248;
extern SliderHash RookHash[64];
extern SliderHash BishopHash[64];
extern Bitboard SliderAttacks[ROOK_ATTACK_SLOTS + BISHOP_ATTACK_SLOTS];

inline Bitboard rook_attacks_bb(Square s, Bitboard occupied) {
    const SliderHash& h = RookHash[int(s)];
    return SliderAttacks[h.offset + uint32_t(((occupied & h.mask) * h.factor) >> h.shift)];
}

inline Bitboard bishop_attacks_bb(Square s, Bitboard occupied) {
    const SliderHash& h = BishopHash[int(s)];
    return SliderAttacks[h.offset + uint32_t(((occupied & h.mask) * h.factor) >> h.shift)];
}

inline Bitboard rook_attacks_bb(Square s) {
    return rank_bb(rank_of(s)) | file_bb(file_of(s));
}

inline Bitboard bishop_attacks_bb(Square s) {
    Bitboard attacks = BB_EMPTY;
    for (int d : {-1, 1}) {
        for (int dr : {-1, 1}) {
            Square sq = s;
            while (true) {
                int f = file_of(sq) + d;
                int r = rank_of(sq) + dr;
                if (f < 0 || f > 7 || r < 0 || r > 7) break;
                sq = make_square(File(f), Rank(r));
                attacks |= square_bb(sq);
            }
        }
    }
    return attacks;
}

inline Bitboard queen_attacks_bb(Square s, Bitboard occupied) {
    return rook_attacks_bb(s, occupied) | bishop_attacks_bb(s, occupied);
}

inline Bitboard queen_attacks_bb(Square s) {
    return rook_attacks_bb(s) | bishop_attacks_bb(s);
}

// Aliases of rook_attacks_bb (whole rook attacks, not one line)
inline Bitboard bb_rank_attacks(Square s, Bitboard occupied) {
    return rook_attacks_bb(s, occupied);
}

inline Bitboard bb_file_attacks(Square s, Bitboard occupied) {
    return rook_attacks_bb(s, occupied);
}

inline Bitboard bb_diag_attacks(Square s, Bitboard occupied) {
    return bishop_attacks_bb(s, occupied);
}

// Initialize magic bitboard tables. Call once at startup
void init_magic_bitboards();

} // namespace luminex
