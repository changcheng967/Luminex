#pragma once

#include "types.h"

// =====================================================================================================================
// Bitboards
// =====================================================================================================================

#include <algorithm>
#include <array>
#include <bit>      // std::countr_zero, std::popcount (C++20)
#include <cstdint>
#include <utility>  // std::to_underlying (C++23)

namespace luminex {

using Bitboard = uint64_t;

constexpr Bitboard BB_EMPTY = 0ULL;
constexpr Bitboard BB_ALL = ~BB_EMPTY;

// Ranks
constexpr Bitboard BB_RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard BB_RANK_2 = 0x000000000000FF00ULL;
constexpr Bitboard BB_RANK_3 = 0x0000000000FF0000ULL;
constexpr Bitboard BB_RANK_4 = 0x00000000FF000000ULL;
constexpr Bitboard BB_RANK_5 = 0x000000FF00000000ULL;
constexpr Bitboard BB_RANK_6 = 0x0000FF0000000000ULL;
constexpr Bitboard BB_RANK_7 = 0x00FF000000000000ULL;
constexpr Bitboard BB_RANK_8 = 0xFF00000000000000ULL;

// Files
constexpr Bitboard BB_FILE_A = 0x0101010101010101ULL;
constexpr Bitboard BB_FILE_B = 0x0202020202020202ULL;
constexpr Bitboard BB_FILE_C = 0x0404040404040404ULL;
constexpr Bitboard BB_FILE_D = 0x0808080808080808ULL;
constexpr Bitboard BB_FILE_E = 0x1010101010101010ULL;
constexpr Bitboard BB_FILE_F = 0x2020202020202020ULL;
constexpr Bitboard BB_FILE_G = 0x4040404040404040ULL;
constexpr Bitboard BB_FILE_H = 0x8080808080808080ULL;

constexpr Bitboard BB_CENTER = (BB_FILE_D | BB_FILE_E) & (BB_RANK_4 | BB_RANK_5);

// Bitboard utility functions. A square's bit is none for SQUARE_NONE
constexpr Bitboard square_bb(Square s) { return Bitboard(is_ok(s)) << (s & 63); }
constexpr Bitboard rank_bb(Rank r) { return BB_RANK_1 << 8 * r; }
constexpr Bitboard file_bb(File f) { return BB_FILE_A << f; }
// Bit scans and counts from <bit>: constexpr on every compiler, and one
// instruction each with BMI1 and POPCNT (tzcnt and popcnt in x86-64-v3).
constexpr Square lsb(Bitboard b) { return static_cast<Square>(std::countr_zero(b)); }
constexpr int popcount(Bitboard b) { return std::popcount(b); }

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

constexpr Bitboard pawn_attacks_bb(Color c, Bitboard b) {
    return c == WHITE ?
        ((b << 7) & ~BB_FILE_H) | ((b << 9) & ~BB_FILE_A) :
        ((b >> 7) & ~BB_FILE_A) | ((b >> 9) & ~BB_FILE_H);
}

// Pawn, knight and king attacks from one square: tables built at compile time
// from shifts of its bit, so each lookup is one load. Entry 64 is
// SQUARE_NONE's, empty as square_bb makes it.
namespace attack_tables {
template <class Attacks>
constexpr std::array<Bitboard, 65> by_square(Attacks attacks) {
    std::array<Bitboard, 65> t{};
    for (int s = 0; s <= 64; ++s) t[s] = attacks(square_bb(Square(s)));
    return t;
}
inline constexpr std::array<Bitboard, 65> PAWN[2] = {by_square([](Bitboard b) { return pawn_attacks_bb(WHITE, b); }),
                                                     by_square([](Bitboard b) { return pawn_attacks_bb(BLACK, b); })};
inline constexpr std::array<Bitboard, 65> KNIGHT = by_square([](Bitboard b) {
    return (((b << 17) | (b >> 15)) & ~BB_FILE_A)
         | (((b << 10) | (b >> 6))  & ~(BB_FILE_A | BB_FILE_B))
         | (((b << 6)  | (b >> 10)) & ~(BB_FILE_G | BB_FILE_H))
         | (((b << 15) | (b >> 17)) & ~BB_FILE_H);
});
inline constexpr std::array<Bitboard, 65> KING = by_square([](Bitboard b) {
    const Bitboard row = b | shift_e(b) | shift_w(b);
    return (row | shift_n(row) | shift_s(row)) & ~b;
});
}  // namespace attack_tables

constexpr Bitboard pawn_attacks_bb(Color c, Square s) { return attack_tables::PAWN[c][s]; }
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
    return std::max(std::abs(file_of(s1) - file_of(s2)), std::abs(rank_of(s1) - rank_of(s2)));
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

// What a knight, bishop, rook, queen or king attacks
constexpr Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {
    switch (pt) {
        case KNIGHT: return knight_attacks_bb(s);
        case BISHOP: return bishop_attacks_bb(s, occupied);
        case ROOK: return rook_attacks_bb(s, occupied);
        case QUEEN: return queen_attacks_bb(s, occupied);
        default: return king_attacks_bb(s);
    }
}

// The same on an empty board
constexpr Bitboard rook_attacks_bb(Square s) {
    return attack_tables::LINES[int(s)].rank | attack_tables::LINES[int(s)].file;
}

constexpr Bitboard bishop_attacks_bb(Square s) {
    return attack_tables::LINES[int(s)].rising | attack_tables::LINES[int(s)].falling;
}

} // namespace luminex
