#include "luminex.h"
#include <cassert>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

namespace {
#ifndef NDEBUG
// Global debug log for board corruption (debug builds only)
std::ofstream board_debug_log;
bool board_debug_initialized = false;

void init_board_debug() {
    if (!board_debug_initialized) {
        board_debug_log.open("board_corruption.txt", std::ios::out | std::ios::trunc);
        board_debug_initialized = true;
    }
}
#endif
}

namespace luminex {

// Zobrist keys
namespace Zobrist {

Key psq[2][8][64]; // piece-square keys
Key en_passant[8]; // en passant file keys
Key castling[4];   // castling rights keys
Key side;          // side to move

void init() {
    // Simple initialization using splitmix64
    uint64_t x = 0x9e3779b97f4a7c15ULL;

    auto next = [&]() {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 8; ++pt) {
            for (int s = 0; s < 64; ++s) {
                psq[c][pt][s] = next();
            }
        }
    }

    for (int f = 0; f < 8; ++f) {
        en_passant[f] = next();
    }

    for (int i = 0; i < 4; ++i) {
        castling[i] = next();
    }

    side = next();
}

} // namespace Zobrist

// Position implementation

Position::Position(const Position& other) {
    *this = other;
}

Position& Position::operator=(const Position& other) {
    if (this == &other) return *this;
    std::memcpy(pieces_by_type, other.pieces_by_type, sizeof pieces_by_type);
    std::memcpy(pieces_by_color, other.pieces_by_color, sizeof pieces_by_color);
    std::memcpy(board, other.board, sizeof board);
    std::memcpy(king_square, other.king_square, sizeof king_square);
    side_to_move_ = other.side_to_move_;
    game_ply_ = other.game_ply_;
    st_ply = other.st_ply;
    std::copy(other.state_stack, other.state_stack + st_ply + 1, state_stack);
    st_ = &state_stack[st_ply];
    std::memcpy(castling_rights_, other.castling_rights_, sizeof castling_rights_);
    std::memcpy(castling_rook_square_, other.castling_rook_square_, sizeof castling_rook_square_);
    std::memcpy(castling_path_, other.castling_path_, sizeof castling_path_);
    history_size = other.history_size;
    std::copy(other.position_history, other.position_history + history_size, position_history);
    root_history_size_ = other.root_history_size_;
    return *this;
}

// The FEN is read and checked whole before the position changes, so a refused
// one leaves it as it was. Refused: a board that is not 8 ranks of 8 squares in
// piece letters and the digits 1-8, a side to move other than w or b, castling
// other than '-' or letters of KQkq, an en passant field other than '-' or a
// square, and clocks no game can have. Refused too are boards no game reaches
// that the engine's code takes for granted: a side without exactly one king, a
// pawn on the first or last rank (no game has one; the generator would push a
// pawn on its last rank off the board), more pieces than a side's missing
// pawns could have promoted to (move lists
// are sized for chess), and the side not to move in check (a pseudo-legal
// move could take its king). Missing trailing fields take their defaults,
// w - - 0 1. A castling right or an en passant square the board does not
// support is not a right the position has: it is dropped, as do_move drops it.
bool Position::set(const std::string& fen, std::string* why) {
    const auto refuse = [why](const char* reason) {
        if (why) *why = reason;
        return false;
    };

    std::istringstream ss(fen);
    std::string field[6];
    int fields = 0;
    while (fields < 6 && ss >> field[fields]) ++fields;
    if (fields == 0) return refuse("no board");

    // The board, from a8 rank by rank
    Piece placed[SQUARE_NONE];
    std::fill(std::begin(placed), std::end(placed), NO_PIECE);
    int rank = 7, file = 0;
    for (const char c : field[0]) {
        if (c == '/') {
            if (file != 8 || rank == 0) return refuse("the board is not 8 ranks of 8 squares");
            --rank;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += c - '0';
            if (file > 8) return refuse("the board is not 8 ranks of 8 squares");
        } else {
            const size_t letter = std::string_view("PNBRQKpnbrqk").find(c);   // Piece order
            if (letter == std::string_view::npos)
                return refuse("the board has a character that is no piece letter, digit 1-8 or '/'");
            if (file == 8) return refuse("the board is not 8 ranks of 8 squares");
            placed[rank * 8 + file++] = Piece(letter);
        }
    }
    if (rank != 0 || file != 8) return refuse("the board is not 8 ranks of 8 squares");

    int count[NO_PIECE] = {};
    Bitboard by_piece[NO_PIECE] = {};
    Bitboard occupied = 0;
    for (int s = 0; s < SQUARE_NONE; ++s) {
        if (placed[s] == NO_PIECE) continue;
        ++count[placed[s]];
        by_piece[placed[s]] |= square_bb(Square(s));
        occupied |= square_bb(Square(s));
    }
    if (count[WHITE_KING] != 1 || count[BLACK_KING] != 1)
        return refuse("a side has no king or more than one");
    if ((by_piece[WHITE_PAWN] | by_piece[BLACK_PAWN]) & (BB_RANK_1 | BB_RANK_8))
        return refuse("a pawn stands on the first or last rank");
    for (const Color c : {WHITE, BLACK}) {
        const auto promoted = [&](PieceType pt, int at_start) {
            return std::max(0, count[make_piece(c, pt)] - at_start);
        };
        if (count[make_piece(c, PAWN)] + promoted(KNIGHT, 2) + promoted(BISHOP, 2) + promoted(ROOK, 2)
            + promoted(QUEEN, 1) > 8)
            return refuse("a side has more pieces than its missing pawns could have promoted to");
    }

    const std::string side = fields > 1 ? field[1] : "w";
    if (side != "w" && side != "b") return refuse("the side to move is not w or b");
    const Color us = side == "w" ? WHITE : BLACK, them = Color(us ^ 1);
    const Square their_king = lsb(by_piece[make_piece(them, KING)]);
    if ((pawn_attacks_bb(them, their_king) & by_piece[make_piece(us, PAWN)])
        | (knight_attacks_bb(their_king) & by_piece[make_piece(us, KNIGHT)])
        | (king_attacks_bb(their_king) & by_piece[make_piece(us, KING)])
        | (bishop_attacks_bb(their_king, occupied) & (by_piece[make_piece(us, BISHOP)] | by_piece[make_piece(us, QUEEN)]))
        | (rook_attacks_bb(their_king, occupied) & (by_piece[make_piece(us, ROOK)] | by_piece[make_piece(us, QUEEN)])))
        return refuse("the side not to move is in check");

    int rights = 0;
    const std::string castling = fields > 2 ? field[2] : "-";
    if (castling != "-") {
        for (const char c : castling) {
            switch (c) {
                case 'K': rights |= WHITE_KINGSIDE; break;
                case 'Q': rights |= WHITE_QUEENSIDE; break;
                case 'k': rights |= BLACK_KINGSIDE; break;
                case 'q': rights |= BLACK_QUEENSIDE; break;
                default: return refuse("the castling field is not '-' or letters of KQkq");
            }
        }
    }
    // A right needs its king and its rook on their squares, as do_move keeps it
    if (placed[E1] != WHITE_KING) rights &= ~(WHITE_KINGSIDE | WHITE_QUEENSIDE);
    if (placed[H1] != WHITE_ROOK) rights &= ~WHITE_KINGSIDE;
    if (placed[A1] != WHITE_ROOK) rights &= ~WHITE_QUEENSIDE;
    if (placed[E8] != BLACK_KING) rights &= ~(BLACK_KINGSIDE | BLACK_QUEENSIDE);
    if (placed[H8] != BLACK_ROOK) rights &= ~BLACK_KINGSIDE;
    if (placed[A8] != BLACK_ROOK) rights &= ~BLACK_QUEENSIDE;

    Square ep = SQUARE_NONE;
    const std::string ep_field = fields > 3 ? field[3] : "-";
    if (ep_field != "-") {
        if (ep_field.size() != 2 || ep_field[0] < 'a' || ep_field[0] > 'h' || ep_field[1] < '1' || ep_field[1] > '8')
            return refuse("the en passant field is not '-' or a square");
        ep = make_square(File(ep_field[0] - 'a'), Rank(ep_field[1] - '1'));
        // As do_move sets it: the square a pawn of the side that just moved
        // passed in a double push (empty, the pawn's start behind it empty, the
        // pawn in front of it), when a pawn of the side to move can take there.
        // Kept for any other, it would be XORed out of the key by the next move
        // without ever having been XORed in.
        const int up = us == WHITE ? 8 : -8;   // the way the side to move's pawns go
        const bool pushed = relative_rank(us, ep) == RANK_6 && placed[ep] == NO_PIECE
                         && placed[ep + up] == NO_PIECE && placed[ep - up] == make_piece(them, PAWN);
        if (!pushed || !(pawn_attacks_bb(them, square_bb(ep)) & by_piece[make_piece(us, PAWN)]))
            ep = SQUARE_NONE;
    }

    // The clocks are counts. The halfmove clock (plies since the last capture
    // or pawn move) may hold any count, as the moves of a position command
    // add to it: from 100 on, every value means the 50-move rule applies. The
    // move number starts at 1 (a 0, which some tools write, reads as 1), and
    // no game under the 75-move rule reaches move 10,000.
    int clocks[2] = {0, 1};
    for (int i = 0; i < 2 && 4 + i < fields; ++i) {
        const std::string& text = field[4 + i];
        int v = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), v);
        if (error != std::errc() || end != text.data() + text.size() || v < 0 || (i == 1 && v > 10000))
            return refuse(i == 0 ? "the halfmove clock is not a count"
                                 : "the move number is not a number from 0 to 10000");
        clocks[i] = i == 1 ? std::max(v, 1) : v;
    }

    // The FEN is good: the position becomes it
    std::fill(std::begin(board), std::end(board), NO_PIECE);
    std::fill(std::begin(pieces_by_type), std::end(pieces_by_type), Bitboard(0));
    std::fill(std::begin(pieces_by_color), std::end(pieces_by_color), Bitboard(0));
    king_square[WHITE] = SQUARE_NONE;
    king_square[BLACK] = SQUARE_NONE;
    for (int s = 0; s < SQUARE_NONE; ++s)
        if (placed[s] != NO_PIECE)
            put_piece(color_of_piece(placed[s]), piece_type_of(placed[s]), Square(s));
    side_to_move_ = us;
    castling_rights_[WHITE] = rights & (WHITE_KINGSIDE | WHITE_QUEENSIDE);
    castling_rights_[BLACK] = rights & (BLACK_KINGSIDE | BLACK_QUEENSIDE);

    // Initialize castling rook squares
    castling_rook_square_[WHITE][0] = H1;
    castling_rook_square_[WHITE][1] = A1;
    castling_rook_square_[BLACK][0] = H8;
    castling_rook_square_[BLACK][1] = A8;

    castling_path_[WHITE][0] = 0;
    castling_path_[WHITE][1] = 0;
    castling_path_[BLACK][0] = 0;
    castling_path_[BLACK][1] = 0;

    // The state stack starts over with this position's state
    st_ply = 0;
    st_ = &state_stack[0];
    *st_ = StateInfo{};
    st_->ep_square = ep;
    st_->castling_rights = rights;
    st_->halfmove_clock = clocks[0];

    // Move N with White to move follows (N-1)*2 plies, with Black to move (N-1)*2 + 1
    game_ply_ = (clocks[1] - 1) * 2 + (side_to_move_ == BLACK ? 1 : 0);

    set_check_info(st_);

    // Seed the NNUE accumulator for the root position (full rebuild). No-op if no net loaded.
    if (nnue::loaded()) nnue::refresh(*this);

    // Compute position key (start with 0, add side key only if BLACK to move)
    Key k = (side_to_move_ == BLACK) ? Zobrist::side : 0;

    Bitboard b = pieces();
    while (b) {
        Square s = pop_lsb(b);
        Piece pc = board[s];
        Color c = Color(pc / 6);
        PieceType pt = piece_type_of(pc);
        k ^= Zobrist::psq[int(c)][int(pt)][int(s)];
    }

    // ep_square is only ever set when capturable (see the FEN's check above
    // and do_move), so its key contribution is unconditional here.
    if (st_->ep_square != SQUARE_NONE) {
        k ^= Zobrist::en_passant[file_of(st_->ep_square)];
    }

    // Per-color masks: WHITE bits 0-1, BLACK bits 2-3. Testing a white-only
    // mask for both colors left black's initial castling key unhashed while
    // make_move still XORed it out.
    for (Color c : {WHITE, BLACK}) {
        for (int i = 0; i < 2; ++i) {
            if (castling_rights_[c] & (WHITE_KINGSIDE << (2 * int(c) + i))) {
                k ^= Zobrist::castling[(c << 1) | i];
            }
        }
    }

    st_->key = k;

    // Compute pawn key for pawn hash table
    Key pk = 0;
    Key npk[2] = {0, 0};
    Key mk = 0;
    Key majk = 0;
    for (Color c : {WHITE, BLACK}) {
        Bitboard pb = pieces(c, PAWN);
        while (pb) {
            Square s = pop_lsb(pb);
            pk ^= Zobrist::psq[int(c)][int(PAWN)][int(s)];
        }
        // Non-pawn key per color: all pieces except pawns
        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
            Bitboard bb = pieces(c, pt);
            while (bb) {
                Square s = pop_lsb(bb);
                npk[int(c)] ^= Zobrist::psq[int(c)][int(pt)][int(s)];
            }
        }
        // Minor key: knights + bishops
        for (PieceType pt : {KNIGHT, BISHOP}) {
            Bitboard bb = pieces(c, pt);
            while (bb) {
                Square s = pop_lsb(bb);
                mk ^= Zobrist::psq[int(c)][int(pt)][int(s)];
            }
        }
        // Major key: rooks + queens
        for (PieceType pt : {ROOK, QUEEN}) {
            Bitboard bb = pieces(c, pt);
            while (bb) {
                Square s = pop_lsb(bb);
                majk ^= Zobrist::psq[int(c)][int(pt)][int(s)];
            }
        }
    }
    st_->pawn_key = pk;
    st_->nonpawn_key[0] = npk[0];
    st_->nonpawn_key[1] = npk[1];
    st_->minor_key = mk;
    st_->major_key = majk;

    // game_ply_ keeps the value set from the FEN's move number above (fen() prints it)

    // Initialize position history for repetition detection
    history_size = 0;
    position_history[history_size++] = st_->key;
    return true;
}

std::string Position::fen() const {
    std::ostringstream ss;

    // Piece placement
    int empty = 0;
    for (int r = int(RANK_8); r >= int(RANK_1); --r) {
        for (int f = int(FILE_A); f <= int(FILE_H); ++f) {
            Square s = make_square(File(f), Rank(r));
            Piece pc = board[s];

            if (pc == NO_PIECE) {
                ++empty;
            } else {
                if (empty > 0) {
                    ss << empty;
                    empty = 0;
                }
                Color c = Color(pc / 6);
                PieceType pt = piece_type_of(pc);
                ss << piece_char(c, pt);
            }
        }
        if (empty > 0) {
            ss << empty;
            empty = 0;
        }
        if (r > int(RANK_1)) {
            ss << '/';
        }
    }

    // Side to move
    ss << (side_to_move_ == WHITE ? " w " : " b ");

    // Castling rights
    bool any_castle = false;
    if (castling_rights_[WHITE] & WHITE_KINGSIDE) { ss << 'K'; any_castle = true; }
    if (castling_rights_[WHITE] & WHITE_QUEENSIDE) { ss << 'Q'; any_castle = true; }
    if (castling_rights_[BLACK] & BLACK_KINGSIDE) { ss << 'k'; any_castle = true; }
    if (castling_rights_[BLACK] & BLACK_QUEENSIDE) { ss << 'q'; any_castle = true; }
    if (!any_castle) ss << '-';

    // En passant
    ss << ' ' << (st_->ep_square == SQUARE_NONE ? "-" : std::string(1, file_char(file_of(st_->ep_square))) + std::string(1, rank_char(rank_of(st_->ep_square))));

    // Halfmove and fullmove clocks
    ss << " " << st_->halfmove_clock << " " << (1 + game_ply_ / 2);

    return ss.str();
}

void Position::put_piece(Color c, PieceType pt, Square s) {
#ifndef NDEBUG
    // The square must be empty
    if (board[s] != NO_PIECE) {
        init_board_debug();
        board_debug_log << "\n=== PUT_PIECE CORRUPTION ===\n";
        board_debug_log << "Square " << s << " already has piece " << int(board[s]);
        board_debug_log << ", trying to put " << int(make_piece(c, pt)) << "\n";
        board_debug_log << "FEN: " << fen() << "\n";
        board_debug_log << "================================\n";
        board_debug_log.flush();
    }
#endif

    board[s] = make_piece(c, pt);
    pieces_by_type[pt] |= square_bb(s);
    pieces_by_color[c] |= square_bb(s);

    if (pt == KING) {
#ifndef NDEBUG
        // One king a side
        if (king_square[int(c)] != SQUARE_NONE && king_square[int(c)] != s) {
            init_board_debug();
            board_debug_log << "\n=== DUPLICATE KING DETECTED ===\n";
            board_debug_log << "Color " << c << " already has king at " << king_square[int(c)];
            board_debug_log << ", trying to put another at " << s << "\n";
            board_debug_log << "FEN: " << fen() << "\n";
            board_debug_log << "==============================\n";
            board_debug_log.flush();
        }
#endif
        king_square[int(c)] = s;
    }
}

void Position::remove_piece(Square s) {
    Piece pc = board[s];
    Color c = Color(pc / 6);
    PieceType pt = piece_type_of(pc);

    pieces_by_type[pt] ^= square_bb(s);
    pieces_by_color[c] ^= square_bb(s);
    board[s] = NO_PIECE;
}

void Position::move_piece(Square from, Square to) {
    Piece pc = board[from];
    if (pc == NO_PIECE) return;
    Color c = Color(pc / 6);
    PieceType pt = piece_type_of(pc);
    if (int(c) > 1) return;

    pieces_by_color[c] ^= square_bb(from) | square_bb(to);
    pieces_by_type[pt] ^= square_bb(from) | square_bb(to);
    board[from] = NO_PIECE;
    board[to] = pc;
    if (pt == KING) {
        king_square[int(c)] = to;
    }
}

Bitboard Position::attackers_to(Square s) const {
    return attackers_to(s, pieces());
}

Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks_bb(WHITE, s) & pieces(BLACK, PAWN))
         | (pawn_attacks_bb(BLACK, s) & pieces(WHITE, PAWN))
         | (knight_attacks_bb(s) & pieces(KNIGHT))
         | (king_attacks_bb(s) & pieces(KING))
         | (rook_attacks_bb(s, occupied) & (pieces(ROOK) | pieces(QUEEN)))
         | (bishop_attacks_bb(s, occupied) & (pieces(BISHOP) | pieces(QUEEN)));
}

// The pieces of either colour that stand alone between our king and an enemy
// slider aimed at it, by x-ray: lift the first piece on each of the king's
// lines, and an enemy slider of the line's kind seen behind it makes that
// piece a blocker. pinners gets the sliders whose blocker is ours.
Bitboard Position::xray_blockers(Bitboard& pinners) const {
    const Color us = side_to_move_, them = Color(us ^ 1);
    const Square ksq = king_square[us];
    const Bitboard occupied = pieces();
    const Bitboard first_straight = rook_attacks_bb(ksq, occupied) & occupied;
    const Bitboard first_diagonal = bishop_attacks_bb(ksq, occupied) & occupied;
    Bitboard behind = (rook_attacks_bb(ksq, occupied ^ first_straight) & ~first_straight & pieces(them, ROOK, QUEEN))
                    | (bishop_attacks_bb(ksq, occupied ^ first_diagonal) & ~first_diagonal & pieces(them, BISHOP, QUEEN));
    Bitboard blockers = BB_EMPTY;
    pinners = BB_EMPTY;
    while (behind) {
        const Square slider = pop_lsb(behind);
        const Bitboard blocker = between_bb(ksq, slider) & occupied;   // the lifted piece
        blockers |= blocker;
        if (blocker & pieces(us)) pinners |= square_bb(slider);
    }
    return blockers;
}

void Position::set_check_info(StateInfo* si) {
    si->checkers = 0;
    si->pinned = 0;
    si->block_checkers = 0;

    Square ksq = king_square[side_to_move_];
    si->block_checkers = xray_blockers(si->pinned);

    // Pawn checks
    Bitboard pawns = pieces(Color(side_to_move_ ^ 1), PAWN);
    if (pawns) {
        Bitboard pawn_checks = pawn_attacks_bb(side_to_move_, ksq) & pawns;
        si->checkers |= pawn_checks;
    }

    // Knight checks
    Bitboard knights = pieces(Color(side_to_move_ ^ 1), KNIGHT);
    if (knights) {
        Bitboard knight_checks = knight_attacks_bb(ksq) & knights;
        si->checkers |= knight_checks;
    }

    // Bishop/Queen diagonal checks
    Color them = Color(side_to_move_ ^ 1);
    Bitboard bishop_queens = pieces(them, BISHOP, QUEEN);
    if (bishop_queens) {
        Bitboard diag_attacks = bishop_attacks_bb(ksq, pieces());
        si->checkers |= diag_attacks & bishop_queens;
    }

    // Rook/Queen straight checks
    Bitboard rook_queens = pieces(Color(side_to_move_ ^ 1), ROOK, QUEEN);
    if (rook_queens) {
        Bitboard straight_attacks = rook_attacks_bb(ksq, pieces());
        si->checkers |= straight_attacks & rook_queens;
    }

    // King checks (adjacent kings not possible in legal chess)
}

// The key m leads to, for prefetching the child's hash entry when the move is picked rather than when it is made:
// the moved piece, a captured piece, the side to move and the parent's en passant square. Castling's rook, a
// promotion, an en passant capture, a new en passant square and lost castling rights are left out: they are rare,
// and for them the prefetch only loads a line the probe will not read.
Key Position::key_after(Move m) const {
    const Square from = m.from(), to = m.to();
    const Piece pc = board[from];
    if (pc == NO_PIECE) return st_->key;
    const Color us = Color(pc / 6);
    const PieceType pt = piece_type_of(pc);
    Key k = st_->key ^ Zobrist::side ^ Zobrist::psq[int(us)][int(pt)][int(from)] ^ Zobrist::psq[int(us)][int(pt)][int(to)];
    const Piece captured = board[to];
    if (captured != NO_PIECE)
        k ^= Zobrist::psq[int(captured / 6)][int(piece_type_of(captured))][int(to)];
    if (st_->ep_square != SQUARE_NONE)
        k ^= Zobrist::en_passant[file_of(st_->ep_square)];
    return k;
}

bool Position::do_move(Move m) {
    Square from = m.from();
    Square to = m.to();
    Piece pc = board[from];

    // A full state stack refuses the move
    if (st_ply >= MAX_STATES - 2) {
        return false;
    }

    if (pc == NO_PIECE) {
        // No piece on the from-square (debug builds say so)
#ifndef NDEBUG
        std::cerr << "\n=== ILLEGAL MOVE: NO PIECE AT SOURCE ===\n";
        std::cerr << "Move: " << m << " (" << from << " to " << to << ")\n";
        std::cerr << "Side to move: " << (side_to_move_ == WHITE ? "WHITE" : "BLACK") << "\n";
        std::cerr << "FEN: " << fen() << "\n";
        std::cerr << "=======================================\n";
#endif
        return false;
    }

    Color us = Color(pc / 6);
    Color them = Color(us ^ 1);  // Switch color by XORing with 1

    // Only the side to move's pieces move
    if (us != side_to_move_) {
        return false;
    }
    PieceType pt = piece_type_of(pc);

    if (int(us) > 1) {
        return false;
    }

    // ALWAYS increment state stack index first (required for undo to work)
    st_ply++;
    StateInfo& next_st = state_stack[st_ply];

    // Save state for undo - copy current state to next slot in state_stack
    next_st.key = st_->key;
    next_st.pawn_key = st_->pawn_key;
    next_st.nonpawn_key[0] = st_->nonpawn_key[0];
    next_st.nonpawn_key[1] = st_->nonpawn_key[1];
    next_st.minor_key = st_->minor_key;
    next_st.major_key = st_->major_key;
    next_st.checkers = st_->checkers;
    next_st.pinned = st_->pinned;
    next_st.block_checkers = st_->block_checkers;
    next_st.ep_square = st_->ep_square;
    next_st.castling_rights = st_->castling_rights;
    next_st.ply = st_->ply;
    next_st.move = m;
    next_st.captured_piece = piece_type_on(to);

    // Update halfmove clock for 50-move rule
    // Reset to 0 on pawn moves or captures, otherwise increment
    next_st.halfmove_clock = st_->halfmove_clock + 1;
    if (pt == PAWN || piece_type_on(to) != PT_NONE) {
        next_st.halfmove_clock = 0;
    }

    st_ = &next_st;
    ++game_ply_;

    // Debug-only validation: check move flags match board state
    // In release builds, moves from generator + legal() guarantee correctness.
    // Set NNUE_VERBOSE_MOVE_ERR=1 for stderr banners.
#ifndef NDEBUG
    static const bool verbose_move_err = std::getenv("NNUE_VERBOSE_MOVE_ERR") != nullptr;
    PieceType piece_at_to = piece_type_on(to);
    bool piece_at_to_is_enemy = (board[to] != NO_PIECE && color_of_piece(board[to]) == them);
    bool move_flag_says_capture = m.is_capture();

    if (piece_at_to_is_enemy && !move_flag_says_capture && !m.is_promotion()) {
        if (verbose_move_err) {
            std::cerr << "\n=== MOVE FLAG ERROR in do_move ===\n";
            std::cerr << "Move: " << m << " (" << from << " to " << to << ")\n";
            std::cerr << "Enemy piece at destination but not flagged as capture!\n";
            std::cerr << "Piece at " << to << ": " << int(board[to]) << "\n";
            std::cerr << "Move flags: 0x" << std::hex << m.flags() << std::dec << "\n";
            std::cerr << "Undoing state advance and aborting.\n";
            std::cerr << "====================================\n";
        }
        st_ply--;
        st_ = &state_stack[st_ply];
        game_ply_--;
        return false;
    }

    if (!piece_at_to_is_enemy && piece_at_to != PT_NONE && color_of_piece(board[to]) == us) {
        if (verbose_move_err) {
            std::cerr << "\n=== CAPTURING OWN PIECE in do_move ===\n";
            std::cerr << "Move: " << m << " (" << from << " to " << to << ")\n";
            std::cerr << "Friendly piece at destination!\n";
            std::cerr << "Undoing state advance and aborting.\n";
            std::cerr << "====================================\n";
        }
        st_ply--;
        st_ = &state_stack[st_ply];
        game_ply_--;
        return false;
    }
#endif

    // Handle capture
    PieceType captured = piece_type_on(to);
    if (captured != PT_NONE) {
        if (captured == KING) {
            remove_piece(to);
            st_->key ^= Zobrist::psq[int(them)][int(KING)][int(to)];
            st_->nonpawn_key[int(them)] ^= Zobrist::psq[int(them)][int(KING)][int(to)];
        } else {
            remove_piece(to);
            st_->key ^= Zobrist::psq[int(them)][int(captured)][int(to)];
            if (captured == PAWN) {
                st_->pawn_key ^= Zobrist::psq[int(them)][int(PAWN)][int(to)];
            } else {
                st_->nonpawn_key[int(them)] ^= Zobrist::psq[int(them)][int(captured)][int(to)];
                if (captured == KNIGHT || captured == BISHOP)
                    st_->minor_key ^= Zobrist::psq[int(them)][int(captured)][int(to)];
                if (captured == ROOK || captured == QUEEN)
                    st_->major_key ^= Zobrist::psq[int(them)][int(captured)][int(to)];
            }
        }
    }

    // Handle promotion
    if (m.is_promotion()) {
        st_->key ^= Zobrist::psq[int(us)][int(PAWN)][int(from)];
        st_->pawn_key ^= Zobrist::psq[int(us)][int(PAWN)][int(from)];
        remove_piece(from);
        PieceType promoted = m.promotion_type();
        put_piece(us, promoted, to);
        st_->key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        if (promoted == KNIGHT || promoted == BISHOP)
            st_->minor_key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        if (promoted == ROOK || promoted == QUEEN)
            st_->major_key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
    } else {
        st_->key ^= Zobrist::psq[int(us)][int(pt)][int(from)];
        move_piece(from, to);
        st_->key ^= Zobrist::psq[int(us)][int(pt)][int(to)];
        if (pt == PAWN) {
            st_->pawn_key ^= Zobrist::psq[int(us)][int(PAWN)][int(from)];
            st_->pawn_key ^= Zobrist::psq[int(us)][int(PAWN)][int(to)];
        } else {
            st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(pt)][int(from)];
            st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(pt)][int(to)];
            if (pt == KNIGHT || pt == BISHOP) {
                st_->minor_key ^= Zobrist::psq[int(us)][int(pt)][int(from)];
                st_->minor_key ^= Zobrist::psq[int(us)][int(pt)][int(to)];
            }
            if (pt == ROOK || pt == QUEEN) {
                st_->major_key ^= Zobrist::psq[int(us)][int(pt)][int(from)];
                st_->major_key ^= Zobrist::psq[int(us)][int(pt)][int(to)];
            }
        }
    }

    // Handle castling
    if (m.is_castling()) {
        Square rfrom, rto;
        if (to == (us == WHITE ? G1 : G8)) {
            rfrom = us == WHITE ? H1 : H8;
            rto = us == WHITE ? F1 : F8;
        } else {
            rfrom = us == WHITE ? A1 : A8;
            rto = us == WHITE ? D1 : D8;
        }
        // The rook moves too, in the keys as on the board
        st_->key ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        move_piece(rfrom, rto);
        st_->key ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
        st_->major_key ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        st_->major_key ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
    }

    // Handle en passant
    if (m.is_en_passant()) {
        Square cap_sq = Square(to - (us == WHITE ? 8 : -8));
        remove_piece(cap_sq);
        st_->key ^= Zobrist::psq[int(them)][int(PAWN)][int(cap_sq)];
        st_->pawn_key ^= Zobrist::psq[int(them)][int(PAWN)][int(cap_sq)];
    }

    // The en passant square: the key copied from the parent still holds the
    // parent's square, which comes out before a new one goes in
    if (st_->ep_square != SQUARE_NONE) {
        st_->key ^= Zobrist::en_passant[file_of(st_->ep_square)];
    }
    st_->ep_square = SQUARE_NONE;
    if (pt == PAWN && std::abs(int(rank_of(to)) - int(rank_of(from))) == 2) {
        Square ep_sq = Square((from + to) / 2);
        // Only set/has EP square if opponent has a pawn that can capture en passant
        // pawn_attacks_bb(us, ep_sq) = squares a pawn of our color on ep_sq would attack
        // = squares where opponent pawns must be to attack ep_sq
        if (pawn_attacks_bb(us, square_bb(ep_sq)) & pieces(them, PAWN)) {
            st_->ep_square = ep_sq;
            st_->key ^= Zobrist::en_passant[file_of(st_->ep_square)];
        }
    }

    // Update castling rights efficiently
    // Save old rights, compute new rights, XOR the difference into the key
    int old_castling = st_->castling_rights;

    // Remove OUR castling rights when our king or rook moves FROM starting square
    if (pt == KING) {
        st_->castling_rights &= ~(us == WHITE ? (WHITE_KINGSIDE | WHITE_QUEENSIDE)
                                               : (BLACK_KINGSIDE | BLACK_QUEENSIDE));
        castling_rights_[us] = 0;
    }
    if (from == (us == WHITE ? H1 : H8)) {
        st_->castling_rights &= ~(us == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE);
        castling_rights_[us] &= ~(us == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE);
    }
    if (from == (us == WHITE ? A1 : A8)) {
        st_->castling_rights &= ~(us == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE);
        castling_rights_[us] &= ~(us == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE);
    }

    // Remove OPPONENT's castling rights when we CAPTURE on their rook starting square
    if (to == (them == WHITE ? H1 : H8)) {
        st_->castling_rights &= ~(them == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE);
        castling_rights_[them] &= ~(them == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE);
    }
    if (to == (them == WHITE ? A1 : A8)) {
        st_->castling_rights &= ~(them == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE);
        castling_rights_[them] &= ~(them == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE);
    }

    // XOR the castling rights difference into the key
    int castling_diff = old_castling ^ st_->castling_rights;
    while (castling_diff) {
        int bit = lsb(Bitboard(castling_diff));
        st_->key ^= Zobrist::castling[bit];
        castling_diff &= castling_diff - 1;
    }

    // Switch side
    st_->key ^= Zobrist::side;
    side_to_move_ = them;

    // The child's key is final: start loading its hash entry now, so that
    // set_check_info and the network update below hide the memory latency and
    // the child's probe finds the entry in cache. (The search prefetches it
    // earlier still, from key_after, when the move is picked.)
    TT.prefetch(st_->key);

#ifndef NDEBUG
    // Debug builds re-check the move's effect on the board
    bool valid = validate_move(m, from, to, pc, captured);
    if (!valid) {
        // Not acted on: assert_consistency() below checks the whole board
    }

    // The side to move must have flipped
    if (side_to_move_ != them) {
        std::cerr << "\n=== SIDE_TO_MOVE NOT FLIPPED IN do_move ===\n";
        std::cerr << "Move: " << m << "\n";
        std::cerr << "Expected side to move: " << (them == WHITE ? "WHITE" : "BLACK") << "\n";
        std::cerr << "Actual side to move: " << (side_to_move_ == WHITE ? "WHITE" : "BLACK") << "\n";
        std::cerr << "==========================================\n";
    }
#endif

    // Update check info
    set_check_info(st_);

    // NNUE: apply the move's feature deltas to the child accumulator. Board is now
    // mutated; `pc` is the pre-move piece, st_->captured_piece the victim (if any).
    if (nnue::loaded())
        nnue::update(*this, m, pc, st_->captured_piece);

#ifndef NDEBUG
    assert_consistency("do_move");
#endif

    // Record position for repetition detection
    if (history_size < MAX_HISTORY) {
        position_history[history_size++] = st_->key;
    }

    return true;  // Move executed successfully
}

void Position::undo_move(Move m) {
    if (st_ply <= 0) {
        return;
    }

    Square from = m.from();
    Square to = m.to();
    Color us = Color(side_to_move_ ^ 1);  // side that made the move (opposite of current side)
    Color them_color = side_to_move_;  // Save this BEFORE changing side_to_move_
    PieceType captured = st_->captured_piece;
    bool is_capture = m.is_capture();

    // Restore side to move FIRST
    side_to_move_ = us;

    // Handle promotion
    if (m.is_promotion()) {
        remove_piece(to);
        put_piece(us, PAWN, from);
    } else {
        // For both captures and non-captures, move the piece back
        move_piece(to, from);
    }

    // Handle castling
    if (m.is_castling()) {
        Square rfrom, rto;
        if (to == (us == WHITE ? G1 : G8)) {
            rfrom = us == WHITE ? H1 : H8;
            rto = us == WHITE ? F1 : F8;
        } else {
            rfrom = us == WHITE ? A1 : A8;
            rto = us == WHITE ? D1 : D8;
        }
        move_piece(rto, rfrom);
    }

    // Handle en passant
    if (m.is_en_passant()) {
        Square cap_sq = Square(to - (us == WHITE ? 8 : -8));
        put_piece(them_color, PAWN, cap_sq);
    }

    // Handle capture - restore the captured piece at 'to'
    // Note: En passant is handled separately above, so skip it here
    // At this point, square 'to' is empty (we moved the piece back to 'from'),
    // so we can safely use put_piece to restore the captured piece
    if (is_capture && !m.is_en_passant() && captured != PT_NONE) {
        put_piece(them_color, captured, to);
    }

    // Decrement state stack index and restore state pointer
    st_ply--;
    st_ = &state_stack[st_ply];
    --game_ply_;

    // do_move changes castling_rights_[]: rebuild it from the restored state
    for (Color c : {WHITE, BLACK}) {
        castling_rights_[c] = 0;
        if (st_->castling_rights & (c == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE)) {
            castling_rights_[c] |= (c == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE);
        }
        if (st_->castling_rights & (c == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE)) {
            castling_rights_[c] |= (c == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE);
        }
    }

#ifndef NDEBUG
    assert_consistency("undo_move");

    // The side that made the move must be to move again
    if (side_to_move_ != us) {
        std::cerr << "\n=== SIDE_TO_MOVE WRONG AFTER undo_move ===\n";
        std::cerr << "Move: " << m << "\n";
        std::cerr << "Expected side to move: " << (us == WHITE ? "WHITE" : "BLACK") << "\n";
        std::cerr << "Actual side to move: " << (side_to_move_ == WHITE ? "WHITE" : "BLACK") << "\n";
        std::cerr << "st_ply: " << st_ply << "\n";
        std::cerr << "===========================================\n";
    }
#endif

    // Decrement history size for repetition detection
    if (history_size > 0) {
        history_size--;
    }
}

void Position::do_null_move() {
    // Increment state stack index
    st_ply++;
    StateInfo& next_st = state_stack[st_ply];

    // A clean state: the slot still holds an earlier position's
    next_st = StateInfo{};

    // Copy current state
    next_st.key = st_->key;
    next_st.pawn_key = st_->pawn_key;
    next_st.nonpawn_key[0] = st_->nonpawn_key[0];
    next_st.nonpawn_key[1] = st_->nonpawn_key[1];
    next_st.minor_key = st_->minor_key;
    next_st.major_key = st_->major_key;
    next_st.checkers = st_->checkers;
    next_st.pinned = st_->pinned;
    next_st.block_checkers = st_->block_checkers;
    next_st.ep_square = st_->ep_square;
    next_st.castling_rights = st_->castling_rights;
    next_st.ply = st_->ply;
    next_st.move = MOVE_NONE;
    next_st.captured_piece = PT_NONE;
    next_st.halfmove_clock = st_->halfmove_clock;  // Don't increment — null move doesn't advance 50-move rule

    st_ = &next_st;

    // NNUE: null move doesn't change the board, so the child accumulator = parent's (just copy).
    if (nnue::loaded()) nnue::copy_for_null(*this);

    if (st_->ep_square != SQUARE_NONE) {
        st_->key ^= Zobrist::en_passant[file_of(st_->ep_square)];
    }

    st_->ep_square = SQUARE_NONE;
    st_->key ^= Zobrist::side;
    side_to_move_ = Color(side_to_move_ ^ 1);
    TT.prefetch(st_->key);  // as in do_move: the child's probe then hits the cache

    // checkers/pinned/block_checkers copied above describe the OLD side to
    // move; legal()'s fast path trusts them for the new one and would accept
    // moves exposing the new side's own king. Recompute for the flipped side.
    set_check_info(st_);

    st_->ply = 0;
    ++game_ply_;
}

void Position::undo_null_move() {
    // Decrement state stack index and restore state pointer
    st_ply--;
    st_ = &state_stack[st_ply];
    side_to_move_ = Color(side_to_move_ ^ 1);
    --game_ply_;
}

// A game's moves are never taken back, so the states below the current one
// are read by nothing: the current state becomes the first. Of the keys,
// is_draw reads back no further than the last capture or pawn move, and from
// 100 plies past it the 50-move rule decides first, so the last
// min(halfmove clock, 99) + 1 are all a later search can read.
// (repeated_since_zeroing reads as far as the clock goes, but its one reader,
// the root's table ranking, uses it only below 100.)
void Position::compact_history() {
    if (st_ply < MAX_STATES / 2 && history_size < MAX_HISTORY / 2) return;
    state_stack[0] = *st_;
    st_ply = 0;
    st_ = &state_stack[0];
    const int keep = std::min(history_size, std::min(st_->halfmove_clock, 99) + 1);
    if (keep < history_size)
        std::copy(position_history + history_size - keep, position_history + history_size, position_history);
    history_size = keep;
    // The network's accumulators are kept per state index: the current state's
    // index changed
    if (nnue::loaded()) nnue::refresh(*this);
}

// Debug builds, after every do_move and undo_move: the board array and the
// bitboards must agree (a mismatch is reported, not fatal)
void Position::assert_consistency([[maybe_unused]] const char* location) {
#ifndef NDEBUG
    // Check all 64 squares
    for (int sq = 0; sq < 64; ++sq) {
        Piece p = board[sq];
        bool mailbox_has = (p != NO_PIECE);

        // Check if this square is set in any bitboard
        Bitboard all_pieces = pieces_by_color[WHITE] | pieces_by_color[BLACK];
        bool bitboard_has = (all_pieces & (1ULL << sq)) != 0;

        if (mailbox_has != bitboard_has) {
            std::cerr << "\n=== BOARD STATE DESYNC DETECTED ===\n";
            std::cerr << "Location: " << location << "\n";
            std::cerr << "Square: " << sq << "\n";
            std::cerr << "Mailbox says: " << (mailbox_has ? "HAS PIECE " : "EMPTY");
            if (mailbox_has) {
                std::cerr << int(p) << "\n";
            } else {
                std::cerr << "\n";
            }
            std::cerr << "Bitboard says: " << (bitboard_has ? "HAS PIECE" : "EMPTY") << "\n";
            std::cerr << "All pieces bitboard: 0x" << std::hex << all_pieces << std::dec << "\n";
            std::cerr << "White pieces: 0x" << std::hex << pieces_by_color[WHITE] << std::dec << "\n";
            std::cerr << "Black pieces: 0x" << std::hex << pieces_by_color[BLACK] << std::dec << "\n";
            std::cerr << "FEN: " << fen() << "\n";
            std::cerr << "Last move: " << st_->move << "\n";
            std::cerr << "====================================\n";
            std::cerr.flush();
        }
    }


    // board[] must match the bitboards of each piece type
    for (int sq = 0; sq < 64; ++sq) {
        Piece p = board[sq];
        if (p != NO_PIECE) {
            Color c = color_of_piece(p);
            PieceType pt = piece_type_of(p);
            Bitboard expected_bb = pieces_by_color[c] & pieces_by_type[pt];
            if ((expected_bb & (1ULL << sq)) == 0) {
                std::ofstream err_log("board_corruption.txt", std::ios::app);
                err_log << "\n=== PIECE TYPE MISMATCH ===\n";
                err_log << "Location: " << location << "\n";
                err_log << "Square: " << sq << " (" << char('a' + (sq % 8)) << char('1' + (sq / 8)) << ")\n";
                err_log << "board[] has: " << int(p) << " (" << (c == WHITE ? "W" : "B") << "PNBRQK"[pt] << ")\n";
                err_log << "But bitboards don't have this piece type at this square!\n";
                err_log << "pieces_by_color[" << c << "]: 0x" << std::hex << pieces_by_color[c] << std::dec << "\n";
                err_log << "pieces_by_type[" << pt << "]: 0x" << std::hex << pieces_by_type[pt] << std::dec << "\n";
                err_log << "FEN: " << fen() << "\n";
                err_log << "=============================\n";
                err_log.flush();
            }
        }
    }
#endif
}

// Exchange value of recapturing on `to`, for `stm` to move. A side
// recaptures only while profitable:
//   exchange = max(0, captured - exchange(opponent))
// attackers_to() is recomputed per level with updated occupancy, so x-ray
// reveals through vacated squares are handled by construction.
Value Position::exchange(Square to, Color stm, Bitboard occ, PieceType captured) const {
    static constexpr Value PIECE_VALUE[6] = {
        PAWN_VALUE, KNIGHT_VALUE, BISHOP_VALUE, ROOK_VALUE, QUEEN_VALUE, 0
    };
    // & occ: pieces already consumed by deeper recursion must not reappear
    Bitboard attackers = attackers_to(to, occ) & pieces(stm) & occ;

    PieceType pt = KING;
    for (int t = PAWN; t <= QUEEN; ++t) {
        if (attackers & pieces(stm, PieceType(t))) { pt = PieceType(t); break; }
    }

    bool king_only = pt == KING && (attackers & pieces(stm, KING));
    if (!attackers || (king_only && (attackers_to(to, occ) & occ & pieces(Color(stm ^ 1)))))
        return VALUE_ZERO;  // no legal recapture

    Square sq = king_only ? king_square[stm]
                          : lsb(attackers & pieces(stm, pt));
    occ ^= square_bb(sq);

    Value recapture = PIECE_VALUE[captured]
                    - exchange(to, Color(stm ^ 1), occ, pt);
    return recapture > VALUE_ZERO ? recapture : VALUE_ZERO;
}

bool Position::see_ge(Move m, Value threshold) const {
    static constexpr Value PIECE_VALUE[6] = {
        PAWN_VALUE, KNIGHT_VALUE, BISHOP_VALUE, ROOK_VALUE, QUEEN_VALUE, 0
    };
    Square from = m.from();
    Square to = m.to();

    Bitboard occ = pieces() ^ square_bb(from);
    if (m.is_en_passant())
        occ ^= square_bb(Square(to - (side_to_move_ == WHITE ? 8 : -8)));

    PieceType victim = m.is_en_passant() ? PAWN : piece_type_on(to);
    Value gain = victim == PT_NONE || victim == KING ? VALUE_ZERO
                                                    : PIECE_VALUE[victim];
    if (m.is_promotion())
        gain += PIECE_VALUE[m.promotion_type()] - PIECE_VALUE[PAWN];

    // A promoting pawn exchanges as its promoted type; kings keep KING (the
    // value table maps it to 0, and king "recaptures" are gated in exchange).
    PieceType attacker = m.is_promotion() ? m.promotion_type() : piece_type_on(from);
    if (attacker == PT_NONE)
        attacker = PAWN;

    Value see = gain - exchange(to, Color(side_to_move_ ^ 1), occ, attacker);
    return see >= threshold;
}

bool Position::legal(Move m, bool skip_pseudo) const {
    if (!m) return false;

    // For moves from the generator, we can skip the expensive pseudo_legal check
 if (!skip_pseudo && !pseudo_legal(m)) return false;

    Square from = m.from();
    Square to = m.to();

    Color us = side_to_move_;
    Color them = Color(us ^ 1);
    Square ksq = king_square[us];

    // King moves: check destination and distance to opponent king
    if (piece_type_on(from) == KING) {
        Square opp_king = king_square[them];
        if (distance(to, opp_king) <= 1) {
            return false;  // Kings cannot be adjacent
        }
        // King cannot move to attacked square
        // Calculate occupancy after king moves (king removed from 'from')
        // If capturing, also remove the captured piece from 'to'
        Bitboard occ = pieces();
        occ ^= square_bb(from);
        Piece captured_piece = piece_on(to);
        if (captured_piece != NO_PIECE) {
            occ ^= square_bb(to);
        }
        Bitboard attacks = attackers_to(to, occ);

        // Capture enemy pieces bitboard BEFORE any potential state change
        Bitboard enemy_pieces = pieces(them);

        if (attacks & enemy_pieces) {
            return false;
        }
        // Castling needs special handling
        if (m.is_castling()) {
            // King cannot castle out of check
            if ((attackers_to(from) & pieces(them)) != 0) return false;

            if (to == (us == WHITE ? G1 : G8)) {
                // Kingside castling: check f1/g1 squares AND rook on h1/h8
                Square rook_sq = Square(us == WHITE ? H1 : H8);
                if (piece_on(rook_sq) != make_piece(us, ROOK)) return false;
                Square s1 = Square((us == WHITE ? F1 : F8));
                Square s2 = Square((us == WHITE ? G1 : G8));
                if ((pieces() & (square_bb(s1) | square_bb(s2))) != 0) return false;
                if ((attackers_to(s1) & pieces(them)) != 0) return false;
                if ((attackers_to(s2) & pieces(them)) != 0) return false;
            } else {
                // Queenside castling: check b1/c1/d1 squares AND rook on a1/a8
                Square rook_sq = Square(us == WHITE ? A1 : A8);
                if (piece_on(rook_sq) != make_piece(us, ROOK)) return false;
                Square s1 = Square((us == WHITE ? C1 : C8));
                Square s2 = Square((us == WHITE ? D1 : D8));
                Square s3 = Square((us == WHITE ? B1 : B8));
                if ((pieces() & (square_bb(s1) | square_bb(s2) | square_bb(s3))) != 0) return false;
                if ((attackers_to(s1) & pieces(them)) != 0) return false;
                if ((attackers_to(s2) & pieces(them)) != 0) return false;
            }
        }
        return true;
    }

    // Fast path: if not in check and piece is not on a pin ray, move is always legal
    // st_->block_checkers holds pieces that are pinned (between king and enemy sniper)
    // When in check, all moves must be validated — only block/capture/king evade
    if (!st_->checkers && !(st_->block_checkers & square_bb(from))) {
        // Not pinned and not in check — only EP can create a discovered check
        // by removing the captured pawn from a rank pin (horizontal pin through EP capture)
        if (!m.is_en_passant()) return true;
    }

    // For non-king moves, verify the king is not in check after the move
    Bitboard occ_after = pieces();
    occ_after ^= square_bb(from);
    occ_after |= square_bb(to);  // Place piece on destination

    // For en passant, also remove the captured pawn
    Square ep_cap_sq = SQUARE_NONE;
    if (m.is_en_passant()) {
        ep_cap_sq = Square(to - (us == WHITE ? 8 : -8));
        occ_after ^= square_bb(ep_cap_sq);
    }

    // Use attackers_to with updated occupancy to find all attacks on king
    Bitboard attacks = attackers_to(ksq, occ_after);

    // Remove captured pieces from enemy set
    Bitboard enemy = pieces(them);
    if (enemy & square_bb(to)) {
        enemy ^= square_bb(to);
    }
    if (ep_cap_sq != SQUARE_NONE && (enemy & square_bb(ep_cap_sq))) {
        enemy ^= square_bb(ep_cap_sq);
    }

    // If any enemy piece attacks the king after the move, it's illegal
    if (attacks & enemy) {
        return false;
    }

    return true;
}

bool Position::pseudo_legal(const Move m) const {
    Square from = m.from();
    Square to = m.to();

    // Squares off the board (is_ok: below SQUARE_NONE = 64) are refused before board[] is read
    if (!is_ok(from) || !is_ok(to)) return false;

    PieceType pt = piece_type_on(from);

    if (pt == PT_NONE) return false;
    if (Color(board[from] / 6) != side_to_move_) return false;
    if (pieces(side_to_move_) & square_bb(to)) return false;

    // Castling: rights, king home square and destination. legal() checks the
    // rook, the path and the attacked squares.
    if (m.is_castling()) {
        if (pt != KING || from != Square(side_to_move_ == WHITE ? E1 : E8)) return false;
        bool kingside  = to == Square(side_to_move_ == WHITE ? G1 : G8);
        bool queenside = to == Square(side_to_move_ == WHITE ? C1 : C8);
        if (m.flags() != (kingside ? MF_CASTLING_KING : queenside ? MF_CASTLING_QUEEN : 0xFFFF))
            return false;
        CastlingRight cr = side_to_move_ == WHITE ? (kingside ? WHITE_KINGSIDE : WHITE_QUEENSIDE)
                                                  : (kingside ? BLACK_KINGSIDE : BLACK_QUEENSIDE);
        return castling_allowed(side_to_move_, cr);
    }

    // En passant: a pawn attacking the current ep square
    if (m.is_en_passant()) {
        return pt == PAWN && to == st_->ep_square
            && (pawn_attacks_bb(side_to_move_, from) & square_bb(to)) != 0;
    }

    // The flags must be the generator's encoding: the capture flag describes
    // the board (undo_move restores a victim only for capture-flagged moves),
    // only pawns promote, the double-push flag marks exactly the two-square
    // pawn push, and 0x6000/0x7000 are unused.
    const uint16_t flags = m.flags();
    if (flags == 0x6000 || flags == 0x7000) return false;
    if (m.is_capture() != (piece_on(to) != NO_PIECE)) return false;
    if (m.is_promotion() && pt != PAWN) return false;
    bool two_square = pt == PAWN && (int(to) - int(from) == 16 || int(from) - int(to) == 16);
    if ((flags == MF_DOUBLE_PAWN) != two_square) return false;

    // Pawn moves
    if (pt == PAWN) {
        Rank r2 = relative_rank(side_to_move_, to);
        Rank r1 = relative_rank(side_to_move_, from);

        if (m.is_promotion()) {
            if (r2 != RANK_8) return false;
        } else if (r2 == RANK_8) {
            return false;
        }

        Direction d = pawn_push(side_to_move_);

        // Single pawn push
        if (to == Square(from + d)) {
            return piece_on(to) == NO_PIECE;
        }

        // Double pawn push
        if (to == Square(from + d * 2)) {
            if (r1 != RANK_2) return false;
            return piece_on(to) == NO_PIECE && piece_on(Square(from + d)) == NO_PIECE;
        }

        // Pawn capture (the attack table keeps edge files from wrapping)
        if (pawn_attacks_bb(side_to_move_, from) & square_bb(to)) {
            if (piece_on(to) != NO_PIECE) {
                return Color(piece_on(to) / 6) == Color(side_to_move_ ^ 1);
            }
            return false;
        }

        return false;
    }

    // Normal piece moves
    Bitboard attacks = BB_EMPTY;
    switch (pt) {
        case KNIGHT: attacks = knight_attacks_bb(from); break;
        case BISHOP: attacks = bishop_attacks_bb(from, pieces()); break;
        case ROOK: attacks = rook_attacks_bb(from, pieces()); break;
        case QUEEN: attacks = queen_attacks_bb(from, pieces()); break;
        case KING: attacks = king_attacks_bb(from); break;
        default: break;
    }

    return (attacks & square_bb(to)) != 0;
}

bool Position::capture(Move m) const {
    return m.is_capture();
}

bool Position::capture_or_promotion(Move m) const {
    return m.is_capture() || m.is_promotion();
}

bool Position::validate_move(Move m, Square from, Square to, Piece moved_pc, PieceType captured) const {
    // Check 1: The piece that moved should now be on 'to' square
    Piece piece_on_to = board[to];
    Color expected_color = Color(moved_pc / 6);
    (void)captured;  // not checked

    // Special case: castling - king is on 'to', rook moved too
    if (m.is_castling()) {
        Piece king_on_to = board[to];
        if (king_on_to != make_piece(expected_color, KING)) {
            return false;  // King not on destination
        }
        // Check rook position
        Square rook_to = (file_of(to) > file_of(from)) ? Square(to - 1) : Square(to + 1);
        if (piece_on(rook_to) != make_piece(expected_color, ROOK)) {
            return false;  // Rook not on expected square
        }
    } else {
        // Normal move: piece should be on 'to'
        if (piece_on_to != moved_pc) {
            return false;  // Piece not on destination
        }
    }

    // Check 2: 'from' square should be empty (except for en passant where we capture a pawn)
    if (!m.is_castling() && !m.is_en_passant()) {
        if (board[from] != NO_PIECE) {
            return false;  // From square not empty after move
        }
    }

    // Check 3: Total piece count should be consistent
    int total_pieces = popcount(pieces());

    // Starting position has 32 pieces, can only decrease with captures
    if (total_pieces > 32 || total_pieces < 2) {  // Need at least 2 kings
        return false;  // Invalid piece count
    }

    // Check 4: Exactly one king of each color
    int white_kings = popcount(pieces(WHITE, KING));
    int black_kings = popcount(pieces(BLACK, KING));
    if (white_kings != 1 || black_kings != 1) {
        return false;  // Wrong number of kings
    }

    // Check 5: Kings should be on their tracked squares
    if (board[king_square[WHITE]] != make_piece(WHITE, KING)) {
        return false;  // White king not on tracked square
    }
    if (board[king_square[BLACK]] != make_piece(BLACK, KING)) {
        return false;  // Black king not on tracked square
    }

    return true;
}

bool Position::is_draw() const {
    // 50-move rule: if 100 half-moves (50 full moves) without
    // a pawn push or capture, it's a draw — but checkmate delivered on the
    // 100th halfmove ends the game immediately (FIDE 5.1.1 beats the 5.2.2
    // claim), so a mated side at the boundary loses rather than draws.
    if (st_->halfmove_clock >= 100) {
        if (!is_check()) return true;
        ScoredMove evasions[MAX_MOVES];
        return generate<MOVES_LEGAL>(*this, evasions) != evasions;
    }

    // Insufficient material detection
    // K vs K, K+B vs K, K+N vs K are all draws
    int total = popcount(pieces());
    if (total <= 3) {
        if (total == 2) return true;  // K vs K

        // 3 pieces: one side has only a king, the other has K + minor
        int wp = popcount(pieces(WHITE, PAWN));
        int bp = popcount(pieces(BLACK, PAWN));
        int wr = popcount(pieces(WHITE, ROOK));
        int br = popcount(pieces(BLACK, ROOK));
        int wq = popcount(pieces(WHITE, QUEEN));
        int bq = popcount(pieces(BLACK, QUEEN));

        // If no pawns, rooks, or queens exist, only kings and minors remain
        if (wp == 0 && bp == 0 && wr == 0 && br == 0 && wq == 0 && bq == 0) {
            // K+B vs K or K+N vs K — no mating material
            return true;
        }
    }

    // Repetition detection — only check actual moves, not null moves
    // Key insight: only search back halfmove_clock positions, because any
    // pawn move or capture resets the possibility of repetition.
    // Also, only compare against positions where the same side was to move (step by 2).
    if (history_size >= 5 && st_->halfmove_clock >= 4) {
        int limit = std::min(st_->halfmove_clock, history_size - 1);
        Key k = st_->key;

        for (int i = 4; i <= limit; i += 2) {
            int idx = history_size - 1 - i;
            if (idx < 0) break;
            if (position_history[idx] == k) {
                // A repetition inside the search is a draw; one with a position
                // from before the root (the root included) is a draw only when
                // that position also occurred earlier: a single earlier
                // occurrence is a twofold, which the game does not end on
                if (idx >= root_history_size_) return true;
                for (int j = i + 2; j <= limit; j += 2) {
                    const int idx2 = history_size - 1 - j;
                    if (idx2 < 0) break;
                    if (position_history[idx2] == k) return true;
                }
                return false;
            }
        }
    }

    return false;
}

bool Position::repeated_since_zeroing() const {
    const int window = std::min(st_->halfmove_clock, history_size - 1);
    for (int a = 0; a + 4 <= window; ++a) {
        const Key k = position_history[history_size - 1 - a];
        for (int b = a + 4; b <= window; b += 2)
            if (position_history[history_size - 1 - b] == k) return true;
    }
    return false;
}

void init_zobrist() {
    Zobrist::init();
}

Direction Position::pawn_push(Color c) const {
    return c == WHITE ? NORTH : SOUTH;
}

} // namespace luminex
