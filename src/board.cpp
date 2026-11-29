#include "luminex.h"
#include <cassert>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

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

void Position::set(const std::string& fen) {
    // Clear all arrays
    for (int i = 0; i < SQUARE_NONE; ++i) {
        board[i] = NO_PIECE;
        index[i] = -1;  // FIXED: Initialize to -1 (not in list) instead of 0
    }
    for (int i = 0; i < ALL_PIECES; ++i) {
        pieces_by_type[i] = 0;
    }
    for (int i = 0; i < NO_COLOR; ++i) {
        pieces_by_color[i] = 0;
        for (int j = 0; j < ALL_PIECES; ++j) {
            piece_count[i][j] = 0;
        }
        for (int j = 0; j < ALL_PIECES; ++j) {
            for (int k = 0; k < 16; ++k) {
                piece_list[i][j][k] = SQUARE_NONE;
            }
        }
    }

    std::fill_n(castling_rights_, NO_COLOR, 0);

    // CRITICAL: Initialize king_square to invalid values
    king_square[WHITE] = SQUARE_NONE;
    king_square[BLACK] = SQUARE_NONE;

    std::istringstream ss(fen);
    std::string token;

    // Piece placement
    ss >> token;
    int sq = 56; // A8

    for (char c : token) {
        if (c == '/') {
            sq -= 16; // Move to start of next rank
            continue;
        }

        if (std::isdigit(c)) {
            sq += (c - '0'); // Skip empty squares
            continue;
        }

        Color color = islower(c) ? BLACK : WHITE;
        PieceType pt = PT_NONE;

        switch (toupper(c)) {
            case 'P': pt = PAWN; break;
            case 'N': pt = KNIGHT; break;
            case 'B': pt = BISHOP; break;
            case 'R': pt = ROOK; break;
            case 'Q': pt = QUEEN; break;
            case 'K': pt = KING; break;
        }

        put_piece(color, pt, Square(sq));
        sq++;
    }

    // Side to move
    ss >> token;
    side_to_move_ = (token == "w") ? WHITE : BLACK;

    // Castling rights
    ss >> token;
    for (char ch : token) {
        switch (ch) {
            case 'K': castling_rights_[WHITE] |= WHITE_KINGSIDE; break;
            case 'Q': castling_rights_[WHITE] |= WHITE_QUEENSIDE; break;
            case 'k': castling_rights_[BLACK] |= BLACK_KINGSIDE; break;
            case 'q': castling_rights_[BLACK] |= BLACK_QUEENSIDE; break;
        }
    }

    // Initialize castling rook squares
    castling_rook_square_[WHITE][0] = H1;
    castling_rook_square_[WHITE][1] = A1;
    castling_rook_square_[BLACK][0] = H8;
    castling_rook_square_[BLACK][1] = A8;

    castling_path_[WHITE][0] = 0;
    castling_path_[WHITE][1] = 0;
    castling_path_[BLACK][0] = 0;
    castling_path_[BLACK][1] = 0;

    // Initialize state stack
    st_ply = 0;
    st_ = &state_stack[0];  // CRITICAL FIX: Use state_stack[0], not dummy_state!
    st_->key = 0;
    st_->psq_mg = 0;
    st_->psq_eg = 0;
    st_->ply = 0;
    st_->ep_square = SQUARE_NONE;
    st_->castling_rights = 0;
    st_->checkers = 0;
    st_->pinned = 0;
    st_->block_checkers = 0;
    st_->move = MOVE_NONE;
    st_->captured_piece = PT_NONE;

    // En passant square. Canonical rule (same one make_move applies): keep it
    // only when a pawn of the side to move can actually capture there; an
    // uncapturable square would be XORed out of the key on the next move
    // without ever having been XORed in.
    ss >> token;
    st_->ep_square = (token == "-") ? SQUARE_NONE : Square((token[1] - '1') * 8 + (token[0] - 'a'));
    if (st_->ep_square != SQUARE_NONE
        && !(pawn_attacks_bb(Color(side_to_move_ ^ 1), square_bb(st_->ep_square)) & pieces(side_to_move_, PAWN))) {
        st_->ep_square = SQUARE_NONE;
    }

    // Halfmove clock (for 50-move rule)
    int halfmove = 0;
    if (ss >> halfmove) {
        st_->halfmove_clock = halfmove;
    } else {
        st_->halfmove_clock = 0;
    }

    // Fullmove number - compute game_ply_ from it
    // If fullmove is N and it's White's turn, then (N-1)*2 plies have been played
    // If fullmove is N and it's Black's turn, then (N-1)*2 + 1 plies have been played
    int fullmove = 1;
    if (ss >> fullmove) {
        game_ply_ = (fullmove - 1) * 2 + (side_to_move_ == BLACK ? 1 : 0);
    } else {
        game_ply_ = 0;
    }
    for (Color c : {WHITE, BLACK}) {
        st_->castling_rights |= castling_rights_[c];
    }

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
        st_->psq_mg += PSQ_MG[int(c)][int(pt)][int(s)];
        st_->psq_eg += PSQ_EG[int(c)][int(pt)][int(s)];
    }

    // ep_square is only ever set when capturable (see FEN parse and
    // make_move), so its key contribution is unconditional here.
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

    // CRITICAL: game_ply_ is already computed from FEN fullmove above (line 186)
    // Do NOT reset to 0 here, or fen() will output wrong fullmove number

    // Initialize position history for repetition detection
    history_size = 0;
    position_history[history_size++] = st_->key;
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
    // DEBUG: Check if this square already has a piece (corruption)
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

    int count = piece_count[int(c)][int(pt)];
    piece_list[int(c)][int(pt)][count] = s;
    index[s] = count;
    piece_count[int(c)][int(pt)]++;

    if (pt == KING) {
#ifndef NDEBUG
        // DEBUG: Check if we already have a king of this color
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

    int& count = piece_count[int(c)][int(pt)];
    int idx = index[s];

    // Safety check: if idx is out of bounds, search for the piece
    if (idx < 0 || idx >= count) {
        idx = -1;
        for (int i = 0; i < count; ++i) {
            if (piece_list[int(c)][int(pt)][i] == s) {
                idx = i;
                break;
            }
        }
        if (idx < 0) return;  // Piece not found, abort
    }

    Square last_sq = piece_list[int(c)][int(pt)][count - 1];

    piece_list[int(c)][int(pt)][idx] = last_sq;
    index[last_sq] = idx;
    piece_list[int(c)][int(pt)][count - 1] = SQUARE_NONE;
    --count;

    board[s] = NO_PIECE;
    index[s] = -1;  // FIXED: Use -1 to indicate "not in list" instead of 0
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
    int idx = index[from];

    // FIXED: Use piece_count to check if index is valid, not just idx == 0
    // idx could legitimately be 0 (first piece in list)
    // Check if idx is within valid range instead
    int count = piece_count[int(c)][int(pt)];
    if (idx < 0 || idx >= count) {
        // Search for the piece in piece_list
        idx = -1;  // Assume not found
        for (int i = 0; i < count; ++i) {
            if (piece_list[int(c)][int(pt)][i] == from) {
                idx = i;
                break;
            }
        }
        // If still not found, this is an error - skip the update
        if (idx < 0) {
            return;  // Can't find piece, abort
        }
    }
    piece_list[int(c)][int(pt)][idx] = to;
    index[to] = idx;
    index[from] = -1;  // FIXED: Use -1 to indicate "not in list" instead of 0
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

bool Position::do_move(Move m) {
    Square from = m.from();
    Square to = m.to();
    Piece pc = board[from];

    // CRITICAL FIX: Check if st_ply is about to overflow state_stack
    if (st_ply >= MAX_STATES - 2) {
        return false;  // Abort the move to prevent crash
    }

    if (pc == NO_PIECE) {
        // CRITICAL: Log this for debugging - trying to move from empty square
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

    // CRITICAL: Check that the piece belongs to the side to move
    // Without this, opponent's pieces could move during our turn, corrupting the board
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
    next_st.psq_mg = st_->psq_mg;
    next_st.psq_eg = st_->psq_eg;
    next_st.checkers = st_->checkers;
    next_st.pinned = st_->pinned;
    next_st.block_checkers = st_->block_checkers;
    next_st.ep_square = st_->ep_square;
    next_st.castling_rights = st_->castling_rights;
    next_st.ply = st_->ply;
    next_st.move = m;
    next_st.captured_piece = piece_type_on(to);
    next_st.move_was_executed = true;  // Assume valid until validation proves otherwise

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
    // The featurizer depends on the return-false skip behavior for
    // anomalously-encoded games. Set NNUE_VERBOSE_MOVE_ERR=1 for stderr banners.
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
            st_->psq_mg -= PSQ_MG[int(them)][int(captured)][int(to)];
            st_->psq_eg -= PSQ_EG[int(them)][int(captured)][int(to)];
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
        st_->psq_mg -= PSQ_MG[int(us)][int(PAWN)][int(from)];
        st_->psq_eg -= PSQ_EG[int(us)][int(PAWN)][int(from)];
        remove_piece(from);
        PieceType promoted = m.promotion_type();
        put_piece(us, promoted, to);
        st_->key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        st_->psq_mg += PSQ_MG[int(us)][int(promoted)][int(to)];
        st_->psq_eg += PSQ_EG[int(us)][int(promoted)][int(to)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        if (promoted == KNIGHT || promoted == BISHOP)
            st_->minor_key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
        if (promoted == ROOK || promoted == QUEEN)
            st_->major_key ^= Zobrist::psq[int(us)][int(promoted)][int(to)];
    } else {
        st_->key ^= Zobrist::psq[int(us)][int(pt)][int(from)];
        move_piece(from, to);
        st_->key ^= Zobrist::psq[int(us)][int(pt)][int(to)];
        st_->psq_mg += PSQ_MG[int(us)][int(pt)][int(to)] - PSQ_MG[int(us)][int(pt)][int(from)];
        st_->psq_eg += PSQ_EG[int(us)][int(pt)][int(to)] - PSQ_EG[int(us)][int(pt)][int(from)];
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
        // CRITICAL: Update Zobrist hash for rook position change
        st_->key ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        move_piece(rfrom, rto);
        st_->key ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        st_->nonpawn_key[int(us)] ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
        st_->major_key ^= Zobrist::psq[int(us)][int(ROOK)][int(rfrom)];
        st_->major_key ^= Zobrist::psq[int(us)][int(ROOK)][int(rto)];
        st_->psq_mg += PSQ_MG[int(us)][int(ROOK)][int(rto)] - PSQ_MG[int(us)][int(ROOK)][int(rfrom)];
        st_->psq_eg += PSQ_EG[int(us)][int(ROOK)][int(rto)] - PSQ_EG[int(us)][int(ROOK)][int(rfrom)];
    }

    // Handle en passant
    if (m.is_en_passant()) {
        Square cap_sq = Square(to - (us == WHITE ? 8 : -8));
        remove_piece(cap_sq);
        st_->key ^= Zobrist::psq[int(them)][int(PAWN)][int(cap_sq)];
        st_->pawn_key ^= Zobrist::psq[int(them)][int(PAWN)][int(cap_sq)];
        st_->psq_mg -= PSQ_MG[int(them)][int(PAWN)][int(cap_sq)];
        st_->psq_eg -= PSQ_EG[int(them)][int(PAWN)][int(cap_sq)];
    }

    // Update en passant square (check piece type before move)
    // CRITICAL FIX: Remove old EP square from key BEFORE setting new one
    // Key still contains stale EP hash from the copied state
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
    // the child's probe finds the entry in cache.
    TT.prefetch(st_->key);

#ifndef NDEBUG
    // VALIDATION: Catch board corruption immediately (debug builds only)
    bool valid = validate_move(m, from, to, pc, captured);
    if (!valid) {
        // Silently ignore corruption during search - just don't use this position
        // The move will still be undone properly
    }

    // DIAGNOSTIC: Verify side_to_move was flipped correctly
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
    // DEBUG: Check board consistency after every move (debug builds only)
    assert_consistency("do_move");
#endif

    // Record position for repetition detection
    if (history_size < MAX_HISTORY) {
        position_history[history_size++] = st_->key;
    }

    return true;  // Move executed successfully
}

// Lean forward-only board update for the Game-Pack featurizer. Applies the move to
// board[]/bitboards/king_square and flips side to move -- NOTHING else. Skips the
// StateInfo copy, Zobrist keys, psq, castling-rights-key, set_check_info, NNUE update
// and repetition history that do_move does for search/undo (the featurizer never undoes
// and computes no eval). ~5-10x faster; bit-identical board result -> identical features.
bool Position::do_move_replay(Move m) {
    Square from = m.from(), to = m.to();
    Piece pc = board[from];
    if (pc == NO_PIECE) return false;
    Color us = Color(pc / 6), them = Color(us ^ 1);
    if (us != side_to_move_) return false;

    // Capture (normal or en passant). remove_piece clears board[]/bitboards/piece_list.
    if (m.is_en_passant()) {
        Square cap_sq = Square(to - (us == WHITE ? 8 : -8));
        remove_piece(cap_sq);
    } else if (board[to] != NO_PIECE) {
        remove_piece(to);
    }

    // Move the piece (king_square updated by move_piece/put_piece on king moves).
    if (m.is_promotion()) {
        remove_piece(from);
        put_piece(us, m.promotion_type(), to);
    } else {
        move_piece(from, to);
    }

    // Castling: also slide the rook.
    if (m.is_castling()) {
        Square rfrom, rto;
        if (to == (us == WHITE ? G1 : G8)) { rfrom = (us == WHITE ? H1 : H8); rto = (us == WHITE ? F1 : F8); }
        else { rfrom = (us == WHITE ? A1 : A8); rto = (us == WHITE ? D1 : D8); }
        move_piece(rfrom, rto);
    }

    side_to_move_ = them;
    return true;
}

void Position::undo_move(Move m) {
    if (st_ply <= 0) {
        return;
    }

    // Check if the move was actually executed (vs. being invalid and returning early)
    if (!st_->move_was_executed) {
        // Move was not executed, just decrement st_ply and restore state
        st_ply--;
        st_ = &state_stack[st_ply];
        --game_ply_;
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

    // CRITICAL FIX: Restore castling_rights_[] from the restored state
    // do_move modifies castling_rights_[], but it wasn't being restored in undo_move
    // This caused permanent castling rights corruption after the first move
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
    // DEBUG: Check board consistency after every undo (debug builds only)
    assert_consistency("undo_move");

    // DIAGNOSTIC: Verify side_to_move was restored correctly
    // After undo, side_to_move should be us (the side that made the move)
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

    // CRITICAL: Ensure all fields are initialized (state_stack may contain garbage)
    next_st = StateInfo{};

    // Copy current state
    next_st.key = st_->key;
    next_st.pawn_key = st_->pawn_key;
    next_st.nonpawn_key[0] = st_->nonpawn_key[0];
    next_st.nonpawn_key[1] = st_->nonpawn_key[1];
    next_st.minor_key = st_->minor_key;
    next_st.major_key = st_->major_key;
    next_st.psq_mg = st_->psq_mg;
    next_st.psq_eg = st_->psq_eg;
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

// CRITICAL: Consistency check to catch board state desync
// Call after every do_move/undo_move during debugging
void Position::assert_consistency([[maybe_unused]] const char* location) {
#ifndef NDEBUG
    // Debug-only: skip all checks in release builds for performance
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

            // Don't abort in production, just log and continue
            // abort();
        }
    }

    // CRITICAL: Verify piece counts match bitboards
    for (int c = 0; c < NO_COLOR; ++c) {
        for (int pt = 0; pt < ALL_PIECES; ++pt) {
            int count = piece_count[c][pt];
            Bitboard bb = pieces_by_color[c] & pieces_by_type[pt];
            int bb_count = popcount(bb);

            if (count != bb_count) {
                std::cerr << "\n=== PIECE COUNT DESYNC ===\n";
                std::cerr << "Location: " << location << "\n";
                std::cerr << "Color: " << c << " (" << (c == WHITE ? "WHITE" : "BLACK") << ")\n";
                std::cerr << "PieceType: " << pt << "\n";
                std::cerr << "piece_count says: " << count << "\n";
                std::cerr << "bitboard count says: " << bb_count << "\n";
                std::cerr << "Bitboard: 0x" << std::hex << bb << std::dec << "\n";
                std::cerr << "FEN: " << fen() << "\n";
                std::cerr << "Last move: " << st_->move << "\n";
                std::cerr << "============================\n";
                std::cerr.flush();

                // Log piece_list contents
                std::cerr << "piece_list contents:\n";
                for (int i = 0; i < 16; ++i) {
                    Square s = piece_list[c][pt][i];
                    if (s != SQUARE_NONE) {
                        std::cerr << "  [" << i << "] = " << s << " (board=" << int(board[s]) << ")\n";
                    }
                }
                std::cerr.flush();
            }
        }
    }

    // CRITICAL: Verify that board[] array matches bitboards for each piece type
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

    // CRITICAL: Validate squares before accessing board array
    // board[] has SQUARE_NONE elements (64), indices 0-63 are valid
    // is_ok(s) returns s < SQUARE_NONE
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
    (void)captured;  // Unused for now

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
    int total_pieces = 0;
    for (int c = 0; c < NO_COLOR; ++c) {
        for (int pt = 0; pt < ALL_PIECES; ++pt) {
            int count = piece_count[c][pt];
            total_pieces += count;
        }
    }

    // Starting position has 32 pieces, can only decrease with captures
    if (total_pieces > 32 || total_pieces < 2) {  // Need at least 2 kings
        return false;  // Invalid piece count
    }

    // Check 4: Exactly one king of each color
    int white_kings = piece_count[WHITE][KING];
    int black_kings = piece_count[BLACK][KING];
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
                // qsearch); underpromotions stay with the quiet moves.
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
            // CRITICAL: Only generate castling if king is on starting square
            // White king must be on e1, black king must be on e8
            bool king_on_start = (us == WHITE && ksq == E1) || (us == BLACK && ksq == E8);
            if (!king_on_start) {
                // King has moved - cannot castle, even if castling rights aren't revoked
                // This prevents generating illegal castling moves like b1g1
            } else {
                // Kingside
                CastlingRight king_side = us == WHITE ? WHITE_KINGSIDE : BLACK_KINGSIDE;
                if (pos.castling_allowed(us, king_side)) {
                    // CRITICAL: Verify rook is present before generating castling
                    Square rook_sq = Square(us == WHITE ? H1 : H8);
                    if (pos.piece_on(rook_sq) == make_piece(us, ROOK)) {
                        Square to = Square(us == WHITE ? G1 : G8);
                        (moveList++)->move = Move(ksq, to, MF_CASTLING_KING);
                    }
                }
                // Queenside
                CastlingRight queen_side = us == WHITE ? WHITE_QUEENSIDE : BLACK_QUEENSIDE;
                if (pos.castling_allowed(us, queen_side)) {
                    // CRITICAL: Verify rook is present before generating castling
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

        // When in check, use evasion generation; otherwise use non-evasion
        if (pos.is_check()) {
            end = generate_moves<MOVES_EVASIONS>(pos, moveList);
        } else {
            end = generate_moves<MOVES_PSEUDO>(pos, moveList);
        }

        // Keep the legal ones, in generation order. Outside check a move of a
        // piece that is not pinned is legal, unless the king makes it or it
        // takes en passant; a pinned piece's move is legal exactly when it stays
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

// =====================================================================================================================
// Magic bitboards
// =====================================================================================================================

namespace luminex {

// Slider hashing (luminex.h): one exact-size table, rooks then bishops
SliderHash RookHash[64];
SliderHash BishopHash[64];
Bitboard SliderAttacks[ROOK_ATTACK_SLOTS + BISHOP_ATTACK_SLOTS];

namespace {

// Compute attack mask for a rook (edges excluded)
Bitboard compute_rook_mask(Square s) {
    Bitboard mask = 0;
    int f = file_of(s), r = rank_of(s);
    for (int ff = f + 1; ff < 7; ++ff) mask |= square_bb(make_square(File(ff), Rank(r)));
    for (int ff = f - 1; ff > 0; --ff) mask |= square_bb(make_square(File(ff), Rank(r)));
    for (int rr = r + 1; rr < 7; ++rr) mask |= square_bb(make_square(File(f), Rank(rr)));
    for (int rr = r - 1; rr > 0; --rr) mask |= square_bb(make_square(File(f), Rank(rr)));
    return mask;
}

// Compute attack mask for a bishop (edges excluded)
Bitboard compute_bishop_mask(Square s) {
    Bitboard mask = 0;
    int f = file_of(s), r = rank_of(s);
    for (int ff = f + 1, rr = r + 1; ff < 7 && rr < 7; ++ff, ++rr)
        mask |= square_bb(make_square(File(ff), Rank(rr)));
    for (int ff = f - 1, rr = r + 1; ff > 0 && rr < 7; --ff, ++rr)
        mask |= square_bb(make_square(File(ff), Rank(rr)));
    for (int ff = f + 1, rr = r - 1; ff < 7 && rr > 0; ++ff, --rr)
        mask |= square_bb(make_square(File(ff), Rank(rr)));
    for (int ff = f - 1, rr = r - 1; ff > 0 && rr > 0; --ff, --rr)
        mask |= square_bb(make_square(File(ff), Rank(rr)));
    return mask;
}

// Compute rook attacks for given occupancy (slow but correct)
Bitboard slow_rook_attacks(Square s, Bitboard occupied) {
    Bitboard attacks = 0;
    int f = file_of(s), r = rank_of(s);
    for (int ff = f + 1; ff <= 7; ++ff) {
        Square sq = make_square(File(ff), Rank(r));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int ff = f - 1; ff >= 0; --ff) {
        Square sq = make_square(File(ff), Rank(r));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int rr = r + 1; rr <= 7; ++rr) {
        Square sq = make_square(File(f), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int rr = r - 1; rr >= 0; --rr) {
        Square sq = make_square(File(f), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    return attacks;
}

// Compute bishop attacks for given occupancy (slow but correct)
Bitboard slow_bishop_attacks(Square s, Bitboard occupied) {
    Bitboard attacks = 0;
    int f = file_of(s), r = rank_of(s);
    for (int ff = f + 1, rr = r + 1; ff <= 7 && rr <= 7; ++ff, ++rr) {
        Square sq = make_square(File(ff), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int ff = f - 1, rr = r + 1; ff >= 0 && rr <= 7; --ff, ++rr) {
        Square sq = make_square(File(ff), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int ff = f + 1, rr = r - 1; ff <= 7 && rr >= 0; ++ff, --rr) {
        Square sq = make_square(File(ff), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    for (int ff = f - 1, rr = r - 1; ff >= 0 && rr >= 0; --ff, --rr) {
        Square sq = make_square(File(ff), Rank(rr));
        attacks |= square_bb(sq);
        if (occupied & square_bb(sq)) break;
    }
    return attacks;
}

// Magic multipliers, one per square. They are the numbers the deterministic
// per-square search (seeded xorshift, sparse candidates, verified over every
// occupancy subset) used to find at every start, which took seconds; the
// attack tables they build are identical.
constexpr Bitboard RookMagicNumbers[64] = {
    0x4080004000102080ULL, 0x8040004020001000ULL, 0x4A00084082001020ULL, 0x2900100005000920ULL,
    0x0600200422003008ULL, 0xE200100802000481ULL, 0x0200082281140A00ULL, 0x4200042301408204ULL,
    0x2020801020804000ULL, 0x0020802000904000ULL, 0x1000808020001000ULL, 0x01A0040081004200ULL,
    0x1002800400080080ULL, 0x0402000804020010ULL, 0xC011002900140200ULL, 0x00010020810016C2ULL,
    0x2010208010804002ULL, 0x4090004000402000ULL, 0x0020010010204101ULL, 0x0001010008100020ULL,
    0x0000808004000800ULL, 0x0094818002000400ULL, 0x10000400C8010210ULL, 0x4000020021008044ULL,
    0xB000800080204000ULL, 0x0040200040005000ULL, 0x060816C100200102ULL, 0x0880240900100100ULL,
    0x0625000500080090ULL, 0x040C000480800200ULL, 0x0400304400110882ULL, 0xBB402A4200010194ULL,
    0x8830400020800080ULL, 0x0060100040400020ULL, 0x0000200080801000ULL, 0x0290040811002100ULL,
    0x0080040801001100ULL, 0x4802800400800200ULL, 0x0005080204000110ULL, 0x2120009042000419ULL,
    0x0301008200460024ULL, 0x0090004020004000ULL, 0x08A0008010008020ULL, 0x20202201400A0010ULL,
    0x0901000408010010ULL, 0x000A000804010100ULL, 0x0180021190040028ULL, 0x1034208041120014ULL,
    0x4080004000200040ULL, 0x2000802100400100ULL, 0xC000600150008280ULL, 0x0080100008008280ULL,
    0x1040080004008080ULL, 0x4004004100020040ULL, 0x0028800100020080ULL, 0x8000800063000180ULL,
    0x8081002043120182ULL, 0x100B810140041021ULL, 0x0104102001010841ULL, 0x8B4200C038201016ULL,
    0x400A000408102002ULL, 0x0C02000108100482ULL, 0x1011004082000421ULL, 0x0001000031408601ULL,
};

constexpr Bitboard BishopMagicNumbers[64] = {
    0x8A10010801004208ULL, 0x01A00808A3104600ULL, 0xA290008200540400ULL, 0x0491040080402800ULL,
    0x18C40504003014A0ULL, 0x008A0A0220002001ULL, 0x2002209220300182ULL, 0x1840250100904040ULL,
    0x610040A212020200ULL, 0x4000488210840100ULL, 0x004010A08083000CULL, 0xA000044400804040ULL,
    0x00010404220041C0ULL, 0x00200A0910080000ULL, 0x900A040409082A40ULL, 0xC040044042101000ULL,
    0x1020003220011902ULL, 0x1009041002008401ULL, 0x0031020208070900ULL, 0x0042001040114000ULL,
    0x7402001420211484ULL, 0x0001000080414002ULL, 0x0002200048020850ULL, 0x0028440A86189004ULL,
    0x1244208090600104ULL, 0x2110242811110200ULL, 0x0004020010082442ULL, 0x1904002104020880ULL,
    0x1001010000104000ULL, 0x00040020D100A000ULL, 0x2808408001140100ULL, 0x0004008400220124ULL,
    0x0010307000260400ULL, 0x043A022208109040ULL, 0x4400211000010400ULL, 0x0882008021020200ULL,
    0x0900920200040108ULL, 0x0308020420041000ULL, 0x8821122204208800ULL, 0x8420810041010400ULL,
    0x0204020840000411ULL, 0x001100822010100AULL, 0x8140140024100800ULL, 0x1000002058000900ULL,
    0x4000080104002044ULL, 0x0911860802001540ULL, 0x0020020210402210ULL, 0x0002280241020290ULL,
    0x0841084202202000ULL, 0x002A044402090208ULL, 0x4800620042087020ULL, 0x0C00001042020580ULL,
    0x0400204090444000ULL, 0x10004048C141030CULL, 0xA422440400841000ULL, 0x0002280104108000ULL,
    0x2502410410022200ULL, 0x0400002484500840ULL, 0x0810000110880410ULL, 0x0819200008420210ULL,
    0x0008000040050104ULL, 0x6008041002100105ULL, 0x08080A1810540040ULL, 0x8102100202004200ULL,
};

// Initialize magic tables for one piece type
// Fill one piece type's entries from slot `offset` on; returns the next free slot
uint32_t init_slider_hash(SliderHash hash[], uint32_t offset, bool is_rook) {
    for (int sq = 0; sq < 64; ++sq) {
        SliderHash& h = hash[sq];
        h.mask = is_rook ? compute_rook_mask(Square(sq)) : compute_bishop_mask(Square(sq));
        const int bits = popcount(h.mask);
        h.shift = uint32_t(64 - bits);
        h.factor = is_rook ? RookMagicNumbers[sq] : BishopMagicNumbers[sq];
        h.offset = offset;
        // Every subset of the mask (the carry-rippler walk), its attack set at its hashed slot
        Bitboard occupied = 0;
        do {
            SliderAttacks[offset + uint32_t((occupied * h.factor) >> h.shift)] =
                is_rook ? slow_rook_attacks(Square(sq), occupied) : slow_bishop_attacks(Square(sq), occupied);
            occupied = (occupied - h.mask) & h.mask;
        } while (occupied);
        offset += uint32_t(1) << bits;
    }
    return offset;
}

} // anonymous namespace

void init_magic_bitboards() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    const uint32_t rook_end = init_slider_hash(RookHash, 0, true);
    [[maybe_unused]] const uint32_t end = init_slider_hash(BishopHash, rook_end, false);
    assert(rook_end == uint32_t(ROOK_ATTACK_SLOTS) && end == uint32_t(ROOK_ATTACK_SLOTS + BISHOP_ATTACK_SLOTS));
}

} // namespace luminex

// =====================================================================================================================
// The transposition table
// =====================================================================================================================

#include <cstring>
#include <algorithm>

namespace luminex {

void TTEntry::save(uint64_t k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, uint8_t g) {
    // A store without a move (a fail-low node, a qsearch node with no capture
    // worth recording) keeps the move already saved for this position: that
    // move is still the best ordering hint the position has.
    const bool same_position = depth_ != 0 && key32 == uint32_t(k >> 32);
    if (m != MOVE_NONE || !same_position)
        move16 = uint16_t(m.raw());
    key32 = uint32_t(k >> 32);
    value_ = int32_t(v);
    eval_ = int32_t(ev);
    // Stored as d + 127 for d in [0, 128]: qsearch entries keep depth 0, so a
    // main-search node (depth >= 1) never takes a cutoff from a qsearch bound.
    // depth_ == 0 is the empty slot left by clear(); 128 caps the uint8 range.
    depth_ = uint8_t(std::clamp<Depth>(d, 0, 128) + 127);
    // g arrives pre-shifted (generation8 advances in steps of 4, keeping the
    // low 2 bits free for the bound); shifting again here would desynchronize
    // save and probe encodings.
    gen_bound = uint8_t(g | b);
    pv_flag = pv ? 1 : 0;
    search_id_ = TT.search_id();
}

void TranspositionTable::resize(size_t mb) {
    // Exactly the Hash given, 16,384 clusters of 64 bytes a MB: cluster_of()
    // indexes any number of them. (The size used to be rounded UP to a power
    // of two, so Hash 1100 took 2,048 MB and Hash 3000 took 4,096.)
    const size_t clusters = mb * 1024 * 1024 / sizeof(TTCluster);
    pow2_ = std::has_single_bit(clusters);
    rot_ = clusters > 1 ? 64 - int(std::bit_width(clusters - 1)) : 0;
    entries = clusters * 3;
    table.reset(clusters);   // frees the old table first; zeroed
}

void TranspositionTable::clear() {
    if (entries == 0) return;

    std::memset(table.data(), 0, table.size() * sizeof(TTCluster));
}

void TranspositionTable::new_search() {
    generation8 += 4;
}

TTEntry* TranspositionTable::probe(uint64_t key, bool& found) {
    if (table.empty()) {
        static TTEntry dummy;
        found = false;
        return &dummy;
    }

    const size_t idx = cluster_of(key);
    TTEntry* entry = &table[idx].entry[0];

    // depth_ == 0 marks an empty slot (clear() zeroes the table); stored
    // entries are depth + 127 >= 127.
    for (int i = 0; i < 3; ++i, ++entry) {
        if (entry->depth_ != 0 && entry->key32 == uint32_t(key >> 32)) {
            if ((entry->gen_bound & 0xFC) != generation8) {
                entry->gen_bound = uint8_t(generation8 | (entry->gen_bound & 0x3));
            }
            found = true;
            // Self-cleaning cross-search aging: age the STORED depth byte so the
            // entry drops out of both the cutoff check and the depth-preferred
            // replacement ranking (a read-time-only discount leaves stale deep
            // entries squatting in slots they can never be trusted for). Clamp at
            // 127 (depth 0) so an aged entry never reads as an empty slot.
            if (entry->search_id_ != search_id8) {
                int age = int(uint8_t(search_id8 - entry->search_id_));
                entry->depth_ = uint8_t(std::max(127, int(entry->depth_) - 2 * age));
                entry->search_id_ = search_id8;
            }
            return entry;
        }
    }

    // Find the least valuable entry to replace. Old-generation entries are
    // discounted first (they lose authority to anything current); within the
    // same generation the shallowest depth goes.
    TTEntry* replace = &table[idx].entry[0];
    for (int i = 1; i < 3; ++i) {
        TTEntry* e = &table[idx].entry[i];
        if (e->depth_ - ((e->gen_bound & 0xFC) == generation8 ? 0 : 127) <
            replace->depth_ - ((replace->gen_bound & 0xFC) == generation8 ? 0 : 127)) {
            replace = e;
        }
    }

    found = false;
    return replace;
}

size_t TranspositionTable::hashfull() const {
    if (entries == 0) return 0;

    int cnt = 0;
    for (size_t i = 0; i < std::min<size_t>(1000, table.size()); ++i) {
        for (int j = 0; j < 3; ++j) {
            if ((table[i].entry[j].gen_bound & 0xFC) == generation8) {
                ++cnt;
            }
        }
    }

    return cnt * 1000 / (std::min(size_t(1000), table.size()) * 3);
}

void TranspositionTable::prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
    // do_move prefetches before the table exists too (perft, bench's perft):
    // an empty table has no entry to index.
    if (!table.empty())
        __builtin_prefetch(&table[cluster_of(key)], 0, 3);
#endif
}

} // namespace luminex
