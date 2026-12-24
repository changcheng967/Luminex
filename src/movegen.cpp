#include "luminex.h"

// =====================================================================================================================
// Move generation
// =====================================================================================================================

namespace luminex {

// The moves of a set, by the piece that moves: pawns, knights, bishops, rooks, queens and the king, each kind from the
// square a1 upwards, and a piece's captures before its quiet moves. The order is a part of the search, where moves of
// equal scores keep it.
template<MoveSet T>
ScoredMove* generate_moves(const Position& pos, ScoredMove* list) {
    constexpr bool CAPTURES = T != MOVES_QUIETS, QUIETS = T != MOVES_CAPTURES;
    const Color us = pos.side_to_move(), them = Color(us ^ 1);
    const Square ksq = pos.king_sq(us);
    const Bitboard empty = ~pos.pieces(), prey = pos.pieces(them) & ~pos.pieces(KING);

    // In check a piece other than the king must take the one checker or close its line
    Bitboard reach = BB_ALL;
    if constexpr (T == MOVES_EVASIONS)
        reach = more_than_one(pos.checkers()) ? BB_EMPTY : between_bb(ksq, lsb(pos.checkers())) | pos.checkers();

    const auto add = [&](Square from, Square to, uint16_t flags) { (list++)->move = Move(from, to, flags); };
    // The quiet moves are written four at a time and the list then grows by their number, since no processor can guess how
    // many a piece has. What stands beyond that number is written over later or lies past the end of the list
    const auto add_all = [&](Square from, Bitboard takes, Bitboard steps) {
        if constexpr (CAPTURES) while (takes) add(from, pop_lsb(takes), MF_CAPTURE);
        if constexpr (QUIETS) {
            ScoredMove* at = list;
            list += popcount(steps);
            do {
                for (int i = 0; i < 4; ++i, ++at, steps &= steps - 1)
                    at->move = Move(uint16_t(int(from) << 6 | (std::countr_zero(steps) & 63) | MF_QUIET));
            } while (steps);
        }
    };

    // Pawns, those that can move at all. An en passant capture may answer a check from beside its destination, so it
    // is left to legal()
    const Bitboard pawns = pos.pieces(us, PAWN);
    const Bitboard last = us == WHITE ? BB_RANK_8 : BB_RANK_1;
    const Bitboard pawn_prey = (prey & reach) | square_bb(pos.ep_square());
    const int up = us == WHITE ? 8 : -8;
    const auto back = [&](Bitboard b) { return us == WHITE ? shift_s(b) : shift_n(b); };
    Bitboard movers = back(QUIETS ? empty : empty & last);
    if constexpr (CAPTURES) movers |= pawn_attacks_bb(them, pawn_prey);
    for (Bitboard b = pawns & movers; b;) {
        const Square from = pop_lsb(b), to = Square(from + up);
        if (empty & square_bb(to)) {
            if (last & square_bb(to)) {
                if (reach & square_bb(to)) {
                    // A queen promotion gains material like a capture, so it is
                    // generated with the captures (main-search noisy stage and
                    // qsearch), while underpromotions stay with the quiet moves.
                    if constexpr (CAPTURES) add(from, to, MF_PROMO_QUEEN);
                    if constexpr (QUIETS) {
                        add(from, to, MF_PROMO_ROOK);
                        add(from, to, MF_PROMO_BISHOP);
                        add(from, to, MF_PROMO_KNIGHT);
                    }
                }
            } else if constexpr (QUIETS) {
                if (reach & square_bb(to)) add(from, to, MF_QUIET);
                const Square two = Square(to + up);
                if (relative_rank(us, from) == RANK_2 && (empty & reach & square_bb(two))) add(from, two, MF_DOUBLE_PAWN);
            }
        }
        if constexpr (CAPTURES) {
            for (Bitboard takes = pawn_attacks_bb(us, from) & pawn_prey; takes;) {
                const Square victim = pop_lsb(takes);
                if (last & square_bb(victim)) {
                    add(from, victim, MF_CAPTURE_PROMO_QUEEN);
                    add(from, victim, MF_CAPTURE_PROMO_ROOK);
                    add(from, victim, MF_CAPTURE_PROMO_BISHOP);
                    add(from, victim, MF_CAPTURE_PROMO_KNIGHT);
                } else {
                    add(from, victim, victim == pos.ep_square() ? MF_EN_PASSANT : MF_CAPTURE);
                }
            }
        }
    }

    // Pieces
    const auto add_kind = [&](PieceType kind, auto attacks_from) {
        for (Bitboard b = pos.pieces(us, kind); b;) {
            const Square from = pop_lsb(b);
            const Bitboard attacks = attacks_from(from) & reach;
            add_all(from, attacks & prey, attacks & empty);
        }
    };
    add_kind(KNIGHT, [](Square s) { return knight_attacks_bb(s); });
    add_kind(BISHOP, [&](Square s) { return bishop_attacks_bb(s, ~empty); });
    add_kind(ROOK, [&](Square s) { return rook_attacks_bb(s, ~empty); });
    add_kind(QUEEN, [&](Square s) { return queen_attacks_bb(s, ~empty); });
    add_all(ksq, king_attacks_bb(ksq) & prey, king_attacks_bb(ksq) & empty);

    // Castling, out of check, with the king and the rook on their first squares. legal() checks the path
    if constexpr (QUIETS && T != MOVES_EVASIONS) {
        if (pos.castling_rights() && !pos.checkers() && ksq == relative_square(us, E1)) {
            const Piece rook = make_piece(us, ROOK);
            if (pos.castling_allowed(us, us == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE)
                && pos.piece_on(relative_square(us, H1)) == rook)
                add(ksq, relative_square(us, G1), MF_CASTLING_KING);
            if (pos.castling_allowed(us, us == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE)
                && pos.piece_on(relative_square(us, A1)) == rook)
                add(ksq, relative_square(us, C1), MF_CASTLING_QUEEN);
        }
    }

    return list;
}

template<MoveSet T>
ScoredMove* generate(const Position& pos, ScoredMove* moveList) {
    if constexpr (T == MOVES_LEGAL) {
        ScoredMove* start = moveList;
        ScoredMove* end;

        if (pos.is_check()) {
            end = generate_moves<MOVES_EVASIONS>(pos, moveList);
        } else {
            end = generate_moves<MOVES_PSEUDO>(pos, moveList);
        }

        // Keep the legal ones, in generation order. A move is illegal only when
        // the king makes it, a piece that shields the king does, or it takes en
        // passant: the evasions answer the check already.
        const Bitboard doubtful = pos.king_blockers() | square_bb(pos.king_sq(pos.side_to_move()));
        ScoredMove* legal_end = start;
        for (ScoredMove* it = start; it != end; ++it) {
            const Move m = it->move;
            if ((doubtful & square_bb(m.from())) || m.is_en_passant())
                if (!pos.legal(m, true)) continue;   // generate_moves emitted it pseudo-legal
            *(legal_end++) = *it;
        }
        return legal_end;
    } else {
        return generate_moves<T>(pos, moveList);
    }
}

// Explicit template instantiations
template ScoredMove* generate<MOVES_LEGAL>(const Position& pos, ScoredMove* moveList);
template ScoredMove* generate<MOVES_CAPTURES>(const Position& pos, ScoredMove* moveList);
template ScoredMove* generate<MOVES_QUIETS>(const Position& pos, ScoredMove* moveList);

} // namespace luminex
