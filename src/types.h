#pragma once

// The Microsoft C runtime deprecates fopen, fscanf and getenv in favour of its own _s variants. CMake defines
// this for Windows targets, and this covers builds and editors without CMake's definitions.
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

// =====================================================================================================================
// Types
// =====================================================================================================================

#include <cstdint>
#include <iostream>
#include <cstdlib>
#include <utility>  // std::to_underlying, std::unreachable (C++23)
#include <format>   // std::format, std::formatter (C++20/23)
#include <string>   // std::string (to_uci_string + std::formatter<Move>)

namespace luminex {

// Basic types
using Key = uint64_t;
using Value = int32_t;  // int16_t can overflow
using Depth = int;
using Direction = int;

// Forward declarations
class Move;

// Constants
constexpr int MAX_PLY = 246;
constexpr int MAX_MOVES = 512;

// The move sets the generator produces: legal moves, captures and
// promotions, quiet moves, evasions of a check, every pseudo-legal move
// outside check, and captures and quiets together
enum MoveSet : int {
    MOVES_LEGAL,
    MOVES_CAPTURES,
    MOVES_QUIETS,
    MOVES_EVASIONS,
    MOVES_PSEUDO,
    MOVES_ALL
};

// Piece types
enum PieceType : uint8_t {
    PAWN,
    KNIGHT,
    BISHOP,
    ROOK,
    QUEEN,
    KING,
    PT_NONE = 255,  // not 6, which would conflict with piece values
    ALL_PIECES = 7
};

// Colors
enum Color : uint8_t {
    WHITE,
    BLACK,
    NO_COLOR = 2
};

// Castling rights
enum CastlingRight : uint8_t {
    WHITE_KINGSIDE  = 1 << 0,
    WHITE_QUEENSIDE = 1 << 1,
    BLACK_KINGSIDE  = 1 << 2,
    BLACK_QUEENSIDE = 1 << 3
};

// Bound type for transposition table
enum Bound : uint8_t {
    BOUND_NONE,
    BOUND_LOWER,
    BOUND_UPPER,
    BOUND_EXACT = BOUND_LOWER | BOUND_UPPER
};

// File and Rank
enum File : uint8_t { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, FILE_NONE = 8 };
enum Rank : uint8_t { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_NONE = 8 };

// Square representation
enum Square : uint8_t {
    A1, B1, C1, D1, E1, F1, G1, H1,
    A2, B2, C2, D2, E2, F2, G2, H2,
    A3, B3, C3, D3, E3, F3, G3, H3,
    A4, B4, C4, D4, E4, F4, G4, H4,
    A5, B5, C5, D5, E5, F5, G5, H5,
    A6, B6, C6, D6, E6, F6, G6, H6,
    A7, B7, C7, D7, E7, F7, G7, H7,
    A8, B8, C8, D8, E8, F8, G8, H8,
    SQUARE_NONE = 64
};

// Piece encoding
enum Piece : uint8_t {
    WHITE_PAWN = 0, WHITE_KNIGHT, WHITE_BISHOP, WHITE_ROOK, WHITE_QUEEN, WHITE_KING,
    BLACK_PAWN = 6, BLACK_KNIGHT, BLACK_BISHOP, BLACK_ROOK, BLACK_QUEEN, BLACK_KING,
    NO_PIECE = 12
};

constexpr Piece make_piece(Color c, PieceType pt) { return static_cast<Piece>(std::to_underlying(c) * 6 + std::to_underlying(pt)); }
// One comparison gives both, where a division and its remainder took the multiplier. p is a piece, not NO_PIECE
constexpr Color piece_color(Piece p) { return p >= BLACK_PAWN ? BLACK : WHITE; }
constexpr PieceType piece_kind(Piece p) { return static_cast<PieceType>(p >= BLACK_PAWN ? p - 6 : p); }
constexpr PieceType piece_type_of(Piece p) { return p == NO_PIECE ? PT_NONE : piece_kind(p); }
constexpr Color color_of_piece(Piece p) { return p == NO_PIECE ? NO_COLOR : piece_color(p); }

// Move flags (16-bit move encoding: from(6) to(6) flags(4))
// Bits 0-5: destination square
// Bits 6-11: source square
// Bits 12-15: flags (direct value, not bitmask)
enum MoveFlag : uint16_t {
    // Bits 15:14 layout
    // 00xx: special quiet moves (00, 01, 02, 03)
    // 01xx: captures (04, 05)
    // 10xx: promotions (06, 07, 08, 09)
    // 11xx: capture + promotions (10, 11, 12, 13)

    MF_QUIET = 0x0000,
    MF_DOUBLE_PAWN = 0x1000,
    MF_CASTLING_KING = 0x2000,
    MF_CASTLING_QUEEN = 0x3000,

    MF_CAPTURE = 0x4000,
    MF_EN_PASSANT = 0x5000,

    MF_PROMO_KNIGHT = 0x8000,
    MF_PROMO_BISHOP = 0x9000,
    MF_PROMO_ROOK = 0xA000,
    MF_PROMO_QUEEN = 0xB000,

    MF_CAPTURE_PROMO_KNIGHT = 0xC000,
    MF_CAPTURE_PROMO_BISHOP = 0xD000,
    MF_CAPTURE_PROMO_ROOK = 0xE000,
    MF_CAPTURE_PROMO_QUEEN = 0xF000
};

// Move representation (16 bits)
class Move {
    uint16_t data_;

public:
    constexpr Move() : data_(0) {}
    constexpr Move(uint16_t data) : data_(data) {}
    constexpr Move(Square from, Square to, uint16_t flags = MF_QUIET)
        : data_(static_cast<uint16_t>(from) << 6 | static_cast<uint16_t>(to) | flags) {}

    constexpr Square from() const { return static_cast<Square>((data_ >> 6) & 0x3F); }
    constexpr Square to() const { return static_cast<Square>(data_ & 0x3F); }
    constexpr uint16_t flags() const { return data_ & 0xF000; }
    constexpr uint16_t raw() const { return data_; }

    static constexpr Move promotion(Square from, Square to, PieceType pt, bool isCapture = false) {
        uint16_t promo_flag = isCapture ? 0xC000 : 0x8000;  // Base for knight promo
        if (pt == KNIGHT) promo_flag += 0;
        else if (pt == BISHOP) promo_flag += 0x1000;
        else if (pt == ROOK) promo_flag += 0x2000;
        else if (pt == QUEEN) promo_flag += 0x3000;
        return Move(from, to, promo_flag);
    }

    constexpr bool is_capture() const {
        uint16_t f = flags();
        return (f & 0xC000) == 0x4000 || (f & 0xC000) == 0xC000;  // 0x4xxx or 0xCxxx-Fxxx
    }

    constexpr bool is_promotion() const {
        return (flags() & 0xC000) >= 0x8000;  // 0x8xxx to 0xFxxx
    }

    constexpr bool is_castling() const {
        uint16_t f = flags();
        return f == MF_CASTLING_KING || f == MF_CASTLING_QUEEN;
    }

    constexpr bool is_en_passant() const { return flags() == MF_EN_PASSANT; }

    constexpr PieceType promotion_type() const {
        uint16_t f = flags();
        if ((f & 0xC000) < 0x8000) return PT_NONE;  // Not a promotion
        uint16_t low_bits = f & 0x3000;  // Bits 12-13
        switch (low_bits) {
            case 0x0000: return KNIGHT;
            case 0x1000: return BISHOP;
            case 0x2000: return ROOK;
            case 0x3000: return QUEEN;
        }
        std::unreachable();  // low_bits is masked to 2 bits, so the four cases above are exhaustive
    }

    friend constexpr bool operator==(const Move&, const Move&) = default;
    constexpr explicit operator bool() const { return data_ != 0; }
};

static_assert(sizeof(Move) == 2, "Move should be 2 bytes");

constexpr Move MOVE_NONE;
constexpr Move MOVE_NULL{0x1F};  // Sentinel distinct from MOVE_NONE (0) for null moves

// Depth constants
constexpr Depth DEPTH_ZERO = 0;
constexpr Depth DEPTH_MAX = MAX_PLY;
constexpr Depth DEPTH_QS = -1;
constexpr Depth DEPTH_QS_CHECKS = -2;

// Value constants
constexpr Value VALUE_ZERO = 0;
constexpr Value VALUE_DRAW = 0;
constexpr Value VALUE_INFINITE = 30000;
constexpr Value VALUE_MATE = 29000;
constexpr Value VALUE_MATE_IN_MAX_PLY = VALUE_MATE - 256;
constexpr Value VALUE_KNOWN_WIN = 15000;

// Piece values for evaluation
constexpr Value PAWN_VALUE   = 100;
constexpr Value KNIGHT_VALUE = 330;
constexpr Value BISHOP_VALUE = 330;
constexpr Value ROOK_VALUE   = 500;
constexpr Value QUEEN_VALUE  = 1000;

// Piece-square table values
constexpr Value PST_MG = 0;
constexpr Value PST_EG = 1;

// Utility functions
constexpr Color operator~(Color c) { return static_cast<Color>(c ^ 1); }
constexpr Square make_square(File f, Rank r) { return static_cast<Square>(r * 8 + f); }
constexpr File file_of(Square s) { return static_cast<File>(s % 8); }
constexpr Rank rank_of(Square s) { return static_cast<Rank>(s / 8); }
constexpr bool is_ok(Square s) { return s < SQUARE_NONE; }

constexpr Square relative_square(Color c, Square s) {
    return static_cast<Square>(s ^ (c * 56));
}

constexpr Rank relative_rank(Color c, Rank r) {
    return static_cast<Rank>(r ^ (c * 7));
}

constexpr Rank relative_rank(Color c, Square s) {
    return relative_rank(c, rank_of(s));
}

constexpr Square flip_rank(Square s) {
    return static_cast<Square>(s ^ 56);
}

constexpr Square flip_file(Square s) {
    return static_cast<Square>(s ^ 7);
}

inline char piece_char(Color c, PieceType pt) {
    constexpr char chars[2][7] = {
        {'P', 'N', 'B', 'R', 'Q', 'K', ' '},
        {'p', 'n', 'b', 'r', 'q', 'k', ' '}
    };
    return chars[c][pt];
}

inline char file_char(File f) { return 'a' + f; }
inline char rank_char(Rank r) { return '1' + r; }

inline std::ostream& operator<<(std::ostream& os, Square s) {
    if (is_ok(s)) os << file_char(file_of(s)) << rank_char(rank_of(s));
    else os << "-";
    return os;
}

// UCI move string (e.g. "e2e4", "e7e8q", "0000" for none). Shared by operator<<
// and the std::formatter<luminex::Move> specialization defined below.
inline std::string to_uci_string(Move m) {
    if (!m) return "0000";
    std::string s;
    s += file_char(file_of(m.from()));
    s += rank_char(rank_of(m.from()));
    s += file_char(file_of(m.to()));
    s += rank_char(rank_of(m.to()));
    if (m.is_promotion()) {
        constexpr char promo_chars[] = {'n', 'b', 'r', 'q'};
        s += promo_chars[(m.flags() & 0x3000) >> 12];
    }
    return s;
}

inline std::ostream& operator<<(std::ostream& os, Move m) {
    return os << to_uci_string(m);
}

using Score = Value;
using Sign = int;

} // namespace luminex

// C++20/23: enable std::format / std::print with luminex::Move (formats as the UCI string).
// Must live in namespace std and be visible before any std::format use of Move.
namespace std {
template <>
struct formatter<luminex::Move> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }
    auto format(const luminex::Move& m, format_context& ctx) const {
        return std::format_to(ctx.out(), "{}", luminex::to_uci_string(m));
    }
};
} // namespace std
