#include "luminex.h"

// =====================================================================================================================
// Move generation
// =====================================================================================================================

namespace luminex {

// Move generation implementation

template<MoveSet T>
ScoredMove* generate_moves(const Position& pos, ScoredMove* moveList) {
    Color us = pos.side_to_move();
    Color them = Color(us ^ 1);  // Switch color by XORing with 1
    Square ksq = pos.king_sq(us);

    [[maybe_unused]] const Bitboard pinned = pos.pinned();
    const Bitboard checkers = pos.checkers();

    // Generate moves for each piece type
    // Pawns
    Bitboard pawns = pos.pieces(us, PAWN);
    Direction NORTH = us == WHITE ? 8 : -8;

    while (pawns) {
        Square from = pop_lsb(pawns);
        Square to = Square(from + NORTH);

        // Single pawn push
        if (!(pos.pieces() & square_bb(to))) {
            if (relative_rank(us, to) == RANK_8) {
                // A queen promotion gains material like a capture, so it is
                // generated with the captures (main-search noisy stage and
                // qsearch), while underpromotions stay with the quiet moves.
                if constexpr (T != MOVES_QUIETS) {
                    (moveList++)->move = Move(from, to, MF_PROMO_QUEEN);
                }
                if constexpr (T != MOVES_CAPTURES) {
                    (moveList++)->move = Move(from, to, MF_PROMO_ROOK);
                    (moveList++)->move = Move(from, to, MF_PROMO_BISHOP);
                    (moveList++)->move = Move(from, to, MF_PROMO_KNIGHT);
                }
            } else {
                if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
                    (moveList++)->move = Move(from, to, MF_QUIET);
                }

                // Double pawn push
                if (relative_rank(us, from) == RANK_2) {
                    Square to2 = Square(from + NORTH * 2);
                    if (!(pos.pieces() & square_bb(to2))) {
                        if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
                            (moveList++)->move = Move(from, to2, MF_DOUBLE_PAWN);
                        }
                    }
                }
            }
        }

        // Pawn captures
        // Exclude enemy king from captures
        Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
        // Only include EP square if it's actually set (not SQUARE_NONE)
        // square_bb(SQUARE_NONE) where SQUARE_NONE=64 causes UB: 1ULL << 64
        Bitboard ep_bb = BB_EMPTY;
        if (pos.ep_square() != SQUARE_NONE) {
            ep_bb = square_bb(pos.ep_square());
        }
        Bitboard targets = their_pieces | ep_bb;
        Bitboard attacks = pawn_attacks_bb(us, from) & targets;

        while (attacks) {
            Square cap_to = pop_lsb(attacks);

            if (relative_rank(us, cap_to) == RANK_8) {
                // Promotion capture
                if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
                    (moveList++)->move = Move(from, cap_to, MF_CAPTURE_PROMO_QUEEN);
                    (moveList++)->move = Move(from, cap_to, MF_CAPTURE_PROMO_ROOK);
                    (moveList++)->move = Move(from, cap_to, MF_CAPTURE_PROMO_BISHOP);
                    (moveList++)->move = Move(from, cap_to, MF_CAPTURE_PROMO_KNIGHT);
                }
            } else if (cap_to == pos.ep_square()) {
                // En passant
                if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
                    (moveList++)->move = Move(from, cap_to, MF_EN_PASSANT);
                }
            } else {
                // Normal capture
                if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
                    (moveList++)->move = Move(from, cap_to, MF_CAPTURE);
                }
            }
        }
    }

    // Knights
    Bitboard knights = pos.pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        // Captures: enemy pieces except king
        Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
        Bitboard attacks = knight_attacks_bb(from) & their_pieces;
        // Quiets: empty squares only
        Bitboard quiets = knight_attacks_bb(from) & ~pos.pieces();

        // Captures
        if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            while (attacks) {
                Square to = pop_lsb(attacks);
                (moveList++)->move = Move(from, to, MF_CAPTURE);
            }
        }

        // Quiets
        if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            quiets &= ~pos.pieces(us);
            while (quiets) {
                Square to = pop_lsb(quiets);
                (moveList++)->move = Move(from, to, MF_QUIET);
            }
        }
    }

    // Bishops
    Bitboard bishops = pos.pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard all_attacks = bishop_attacks_bb(from, pos.pieces());
        // Captures: enemy pieces except king
        Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
        Bitboard attacks = all_attacks & their_pieces;
        // Quiets: empty squares only
        Bitboard quiets = all_attacks & ~pos.pieces();

        // Captures
        if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            while (attacks) {
                Square to = pop_lsb(attacks);
                (moveList++)->move = Move(from, to, MF_CAPTURE);
            }
        }

        // Quiets
        if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            quiets &= ~pos.pieces(us);
            while (quiets) {
                Square to = pop_lsb(quiets);
                (moveList++)->move = Move(from, to, MF_QUIET);
            }
        }
    }

    // Rooks
    Bitboard rooks = pos.pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard all_attacks = rook_attacks_bb(from, pos.pieces());
        // Captures: enemy pieces except king (kings cannot be captured)
        Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
        Bitboard attacks = all_attacks & their_pieces;
        // Quiets: empty squares only (king squares are NOT valid destinations)
        Bitboard quiets = all_attacks & ~pos.pieces();

        // Captures
        if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            while (attacks) {
                Square to = pop_lsb(attacks);
                (moveList++)->move = Move(from, to, MF_CAPTURE);
            }
        }

        // Quiets
        if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            quiets &= ~pos.pieces(us);
            while (quiets) {
                Square to = pop_lsb(quiets);
                (moveList++)->move = Move(from, to, MF_QUIET);
            }
        }
    }

    // Queens
    Bitboard queens = pos.pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard all_attacks = queen_attacks_bb(from, pos.pieces());
        // Captures: enemy pieces except king
        Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
        Bitboard attacks = all_attacks & their_pieces;
        // Quiets: empty squares only
        Bitboard quiets = all_attacks & ~pos.pieces();

        // Captures
        if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            while (attacks) {
                Square to = pop_lsb(attacks);
                (moveList++)->move = Move(from, to, MF_CAPTURE);
            }
        }

        // Quiets
        if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
            quiets &= ~pos.pieces(us);
            while (quiets) {
                Square to = pop_lsb(quiets);
                (moveList++)->move = Move(from, to, MF_QUIET);
            }
        }
    }

    // King
    // Exclude enemy king from captures (king cannot capture enemy king)
    Bitboard their_pieces = pos.pieces(them) & ~pos.pieces(them, KING);
    Bitboard king_attacks = king_attacks_bb(ksq) & their_pieces;
    Bitboard king_quiets = king_attacks_bb(ksq) & ~pos.pieces();

    // King captures
    if constexpr (T == MOVES_CAPTURES || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
        while (king_attacks) {
            Square to = pop_lsb(king_attacks);
            (moveList++)->move = Move(ksq, to, MF_CAPTURE);
        }
    }

    // King quiets
    if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_EVASIONS || T == MOVES_PSEUDO) {
        king_quiets &= ~pos.pieces(us);
        while (king_quiets) {
            Square to = pop_lsb(king_quiets);
            (moveList++)->move = Move(ksq, to, MF_QUIET);
        }
    }

    // Castling (only when not in check and not generating evasions)
    if constexpr (T == MOVES_QUIETS || T == MOVES_ALL || T == MOVES_LEGAL || T == MOVES_PSEUDO) {
        if (!checkers) {
            // Castling needs the king on e1 / e8
            bool king_on_start = (us == WHITE && ksq == E1) || (us == BLACK && ksq == E8);
            if (!king_on_start) {
                // None, whatever the castling rights say
            } else {
                // Kingside
                CastlingRight king_side = us == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE;
                if (pos.castling_allowed(us, king_side)) {
                    // and the rook on its square
                    Square rook_sq = Square(us == WHITE ? H1 : H8);
                    if (pos.piece_on(rook_sq) == make_piece(us, ROOK)) {
                        Square to = Square(us == WHITE ? G1 : G8);
                        (moveList++)->move = Move(ksq, to, MF_CASTLING_KING);
                    }
                }
                // Queenside
                CastlingRight queen_side = us == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE;
                if (pos.castling_allowed(us, queen_side)) {
                    // and the rook on its square
                    Square rook_sq = Square(us == WHITE ? A1 : A8);
                    if (pos.piece_on(rook_sq) == make_piece(us, ROOK)) {
                        Square to = Square(us == WHITE ? C1 : C8);
                        (moveList++)->move = Move(ksq, to, MF_CASTLING_QUEEN);
                    }
                }
            }
        }
    }

    return moveList;
}

template<MoveSet T>
ScoredMove* generate(const Position& pos, ScoredMove* moveList) {
    if constexpr (T == MOVES_LEGAL) {
        ScoredMove* start = moveList;
        ScoredMove* end;

        // When in check, use evasion generation, otherwise use non-evasion
        if (pos.is_check()) {
            end = generate_moves<MOVES_EVASIONS>(pos, moveList);
        } else {
            end = generate_moves<MOVES_PSEUDO>(pos, moveList);
        }

        // Keep the legal ones, in generation order. Outside check a move of a
        // piece that is not pinned is legal, unless the king makes it or it
        // takes en passant. A pinned piece's move is legal exactly when it stays
        // on the line through its king (towards the pinner or back towards the
        // king). Kings, en passant and every move in check take the full test.
        const bool in_check = pos.is_check();
        const Color us = pos.side_to_move();
        const Square ksq = pos.king_sq(us);
        const Bitboard pinned = pos.king_blockers() & pos.pieces(us);
        ScoredMove* legal_end = start;
        for (ScoredMove* it = start; it != end; ++it) {
            const Move m = it->move;
            const Square from = m.from(), to = m.to();
            bool keep;
            if (in_check || from == ksq || m.is_en_passant())
                keep = pos.legal(m, true);   // generate_moves emitted it pseudo-legal
            else if (!(pinned & square_bb(from)))
                keep = true;
            else
                keep = (between_bb(ksq, to) & square_bb(from)) || (between_bb(ksq, from) & square_bb(to));
            if (keep) *(legal_end++) = *it;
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
template ScoredMove* generate<MOVES_EVASIONS>(const Position& pos, ScoredMove* moveList);
template ScoredMove* generate<MOVES_ALL>(const Position& pos, ScoredMove* moveList);

} // namespace luminex
