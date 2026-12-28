#include "bitboard.h"
#include <array>

// =====================================================================================================================
// King and pawn against king
// =====================================================================================================================

namespace luminex {
namespace {

// The squares that a king on any square of b attacks
constexpr Bitboard around(Bitboard b) {
    const Bitboard beside = shift_e(b) | shift_w(b);
    return beside | shift_n(b | beside) | shift_s(b | beside);
}

// Where the black king is lost, by the side to move, White's pawn and his king. Solved backwards (the chessprogramming
// wiki's retrograde analysis): White wins with a move to a won position, Black loses when every move of his leads to one.
// The ranks from the seventh down, since a pawn only goes up, and each until nothing changes
struct Kpk {
    std::array<std::array<std::array<Bitboard, 64>, 64>, 2> lost{};

    Kpk() {
        for (int pawn = H7; pawn >= A2; --pawn)
            while (grows(Square(pawn))) {}
    }

    bool grows(Square pawn) {
        const Square up = Square(pawn + 8);
        const Bitboard checks = pawn_attacks_bb(WHITE, pawn);
        bool grown = false;
        for (int k = 0; k < 64; ++k) {
            const Square king = Square(k);
            if (king == pawn) continue;
            const Bitboard near = king_attacks_bb(king), barred = near | square_bb(king);
            Bitboard white = 0;
            if (king != up && pawn >= A7) {   // a new queen wins unless she is taken
                white = ~square_bb(up) & ~(near & square_bb(up) ? 0 : king_attacks_bb(up));
            } else if (king != up) {
                white = lost[BLACK][up][king];
                if (pawn <= H2 && king != up + 8) white |= lost[BLACK][up + 8][king] & ~square_bb(up);
            }
            for (Bitboard b = near & ~square_bb(pawn); b;) white |= lost[BLACK][pawn][pop_lsb(b)];
            white &= ~(barred | square_bb(pawn) | checks);

            const Bitboard moves = ~(barred | checks);   // the black king may go there, and take the pawn
            const Bitboard black = ~(barred | square_bb(pawn) | around(moves & ~white)) & (checks | around(moves));
            grown |= white != lost[WHITE][pawn][king] || black != lost[BLACK][pawn][king];
            lost[WHITE][pawn][king] = white;
            lost[BLACK][pawn][king] = black;
        }
        return grown;
    }
};

} // namespace
} // namespace luminex

bool kpk_white_wins(int wk, int bk, int pawn, int stm_white) {
    using namespace luminex;
    static const Kpk kpk;   // solved at the first question, in a fifth of a millisecond
    return kpk.lost[stm_white ? WHITE : BLACK][pawn][wk] & square_bb(Square(bk));
}
