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
// from the shift formulas below, so each lookup is one load. Entry 64 is
// SQUARE_NONE's, empty as square_bb makes it.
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

constexpr bool more_than_one(Bitboard b) {
    return b & (b - 1);
}

// Sliding pieces. Their attacks are computed, not looked up: a table of every attack set takes 860 KB, more than a core's
// second-level cache, and pushes the network's rows and the histories out of it. These two take 2.5 KB.
namespace attack_tables {
// The four lines through a square, without the square itself
struct alignas(32) Lines { Bitboard rank, file, rising, falling; };
inline constexpr std::array<Lines, 64> LINES = [] {
    std::array<Lines, 64> t{};
    for (int s = 0; s < 64; ++s)
        for (int o = 0; o < 64; ++o) {
            const int df = o % 8 - s % 8, dr = o / 8 - s / 8;
            if (o == s) continue;
            if (dr == 0) t[s].rank |= Bitboard(1) << o;
            if (df == 0) t[s].file |= Bitboard(1) << o;
            if (df == dr) t[s].rising |= Bitboard(1) << o;
            if (df == -dr) t[s].falling |= Bitboard(1) << o;
        }
    return t;
}();
// What a rook on a file sees along its rank, by what stands on the files b to g
inline constexpr std::array<std::array<uint8_t, 8>, 64> RANK = [] {
    std::array<std::array<uint8_t, 8>, 64> t{};
    for (int inner = 0; inner < 64; ++inner)
        for (int f = 0; f < 8; ++f)
            for (int way = -1; way <= 1; way += 2)
                for (int g = f + way; g >= 0 && g < 8; g += way) {
                    t[inner][f] |= uint8_t(1 << g);
                    if (inner << 1 >> g & 1) break;
                }
    return t;
}();
}  // namespace attack_tables

// The squares a slider sees along one line (hyperbola quintessence, as the chessprogramming wiki gives it): subtracting the
// slider's bit from the line's pieces changes every bit up to the first piece above it, and the same on the board with its
// bytes swapped finds the first one below.
constexpr Bitboard line_attacks_bb(Bitboard line, Bitboard occupied, Bitboard slider) {
    const Bitboard on_line = occupied & line;
    return ((on_line - slider) ^ std::byteswap(std::byteswap(on_line) - std::byteswap(slider))) & line;
}

constexpr Bitboard rook_attacks_bb(Square s, Bitboard occupied) {
    const int sq = int(s), rank = sq & 56;
    return line_attacks_bb(attack_tables::LINES[sq].file, occupied, Bitboard(1) << sq)
         | Bitboard(attack_tables::RANK[occupied >> (rank + 1) & 63][sq & 7]) << rank;
}

constexpr Bitboard bishop_attacks_bb(Square s, Bitboard occupied) {
    const attack_tables::Lines& l = attack_tables::LINES[int(s)];
    const Bitboard slider = Bitboard(1) << int(s);
    return line_attacks_bb(l.rising, occupied, slider) | line_attacks_bb(l.falling, occupied, slider);
}

constexpr Bitboard queen_attacks_bb(Square s, Bitboard occupied) {
    return rook_attacks_bb(s, occupied) | bishop_attacks_bb(s, occupied);
}

// The same on an empty board
constexpr Bitboard rook_attacks_bb(Square s) {
    return attack_tables::LINES[int(s)].rank | attack_tables::LINES[int(s)].file;
}

constexpr Bitboard bishop_attacks_bb(Square s) {
    return attack_tables::LINES[int(s)].rising | attack_tables::LINES[int(s)].falling;
}

} // namespace luminex
