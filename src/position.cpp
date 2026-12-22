#include "luminex.h"
#include <algorithm>
#include <array>
#include <cctype>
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

Key psq[NO_PIECE + 1][64];
Key en_passant[8];
Key castling[4];
Key side;

void init() {
    // splitmix64
    uint64_t x = 0x9e3779b97f4a7c15ULL;

    auto next = [&]() {
        x += 0x9e3779b97f4a7c15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

    // Eight kinds a side are drawn and six kept, so that every key stays what it always was
    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < 8; ++pt) {
            for (int s = 0; s < 64; ++s) {
                const Key k = next();
                if (pt <= KING) psq[make_piece(Color(c), PieceType(pt))][s] = k;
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

namespace {

// The keys a piece belongs to beside the position's own, as masks: which piece moves is hard for a branch to guess. The
// king is in its side's key of the pieces that are no pawns, and in no other
struct KeyGroups { Key pawn, nonpawn, minor, major; };
constexpr Key ALL = ~Key(0);
constexpr KeyGroups KEY_GROUPS[KING + 1] = {
    {ALL, 0, 0, 0},      // pawn
    {0, ALL, ALL, 0},    // knight
    {0, ALL, ALL, 0},    // bishop
    {0, ALL, 0, ALL},    // rook
    {0, ALL, 0, ALL},    // queen
    {0, ALL, 0, 0},      // king
};

// The castling right that goes with a corner's rook, and those of each side
constexpr std::array<uint8_t, 64> CORNER_RIGHT = [] {
    std::array<uint8_t, 64> t{};
    t[H1] = WHITE_KINGSIDE;
    t[A1] = WHITE_QUEENSIDE;
    t[H8] = BLACK_KINGSIDE;
    t[A8] = BLACK_QUEENSIDE;
    return t;
}();
constexpr int SIDE_RIGHTS[NO_COLOR] = {WHITE_KINGSIDE | WHITE_QUEENSIDE, BLACK_KINGSIDE | BLACK_QUEENSIDE};

// Where castling's rook starts and ends, from the king's destination
struct RookMove { Square from, to; };
constexpr RookMove castling_rook(Square king_to) {
    const bool kingside = file_of(king_to) == FILE_G;
    return {Square(kingside ? king_to + 1 : king_to - 2), Square(kingside ? king_to - 1 : king_to + 1)};
}

} // namespace

// Position implementation

void Position::set(const std::string& fen) {
    for (int i = 0; i < SQUARE_NONE; ++i) {
        board[i] = NO_PIECE;
    }
    for (int i = 0; i < ALL_PIECES; ++i) {
        pieces_by_type[i] = 0;
    }
    for (int i = 0; i < NO_COLOR; ++i) {
        pieces_by_color[i] = 0;
    }

    // No king squares until the FEN places the kings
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

    // Initialize state stack
    st_ply = 0;
    st_ = &state_stack[0];
    *st_ = StateInfo{};

    // Castling rights
    ss >> token;
    for (char ch : token) {
        switch (ch) {
            case 'K': st_->castling_rights |= WHITE_KINGSIDE; break;
            case 'Q': st_->castling_rights |= WHITE_QUEENSIDE; break;
            case 'k': st_->castling_rights |= BLACK_KINGSIDE; break;
            case 'q': st_->castling_rights |= BLACK_QUEENSIDE; break;
        }
    }

    // En passant square. Canonical rule (same one make_move applies): keep it
    // only when a pawn of the side to move can actually capture there. An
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

    // Fullmove number, which sets game_ply_
    int fullmove = 1;
    if (ss >> fullmove) {
        game_ply_ = (fullmove - 1) * 2 + (side_to_move_ == BLACK ? 1 : 0);
    } else {
        game_ply_ = 0;
    }

    set_check_info(st_);

    // Seed the NNUE accumulator for the root position (full rebuild). No-op if no net loaded.
    if (nnue::loaded()) nnue::refresh(*this);

    // Position key
    Key k = (side_to_move_ == BLACK) ? Zobrist::side : 0;

    // The keys of the pawns, of each side's other pieces, of the knights and bishops, and of the rooks and queens
    Bitboard b = pieces();
    while (b) {
        const Square s = pop_lsb(b);
        const Piece pc = board[s];
        const KeyGroups& g = KEY_GROUPS[piece_kind(pc)];
        const Key psq = Zobrist::psq[pc][s];
        k ^= psq;
        st_->pawn_key ^= psq & g.pawn;
        st_->nonpawn_key[piece_color(pc)] ^= psq & g.nonpawn;
        st_->minor_key ^= psq & g.minor;
        st_->major_key ^= psq & g.major;
    }

    // The right of bit i has the key i
    for (int i = 0; i < 4; ++i)
        if (st_->castling_rights >> i & 1) k ^= Zobrist::castling[i];

    // ep_square is only ever set when capturable (see FEN parse and
    // make_move), so its key contribution is unconditional here.
    st_->next_key = k ^ Zobrist::side;
    if (st_->ep_square != SQUARE_NONE) {
        k ^= Zobrist::en_passant[file_of(st_->ep_square)];
    }
    st_->key = k;

    // game_ply_ keeps the value set from the FEN's move number above (fen() prints it)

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
                ss << piece_char(piece_color(pc), piece_kind(pc));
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
    for (int i = 0; i < 4; ++i)
        if (st_->castling_rights >> i & 1) ss << "KQkq"[i];
    if (!st_->castling_rights) ss << '-';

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

void Position::move_rook(Square from, Square to) {
    const Piece rook = board[from];
    const Bitboard both = square_bb(from) | square_bb(to);
    pieces_by_color[piece_color(rook)] ^= both;
    pieces_by_type[ROOK] ^= both;
    board[from] = NO_PIECE;
    board[to] = rook;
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

// The checks on the side to move's king and the pieces that keep others off, from the king's own lines. The first
// piece on each line: an enemy slider of the line's kind there gives check. Behind it, by x-ray (the first pieces
// lifted), such a slider makes the first piece, of either colour, a blocker (block_checkers). The enemy king never
// gives check.
void Position::set_check_info(StateInfo* si) {
    const Color us = side_to_move_, them = Color(us ^ 1);
    const Square ksq = king_square[us];
    const Bitboard occupied = pieces();
    const Bitboard straight = pieces(them, ROOK, QUEEN), diagonal = pieces(them, BISHOP, QUEEN);
    const Bitboard first_straight = rook_attacks_bb(ksq, occupied) & occupied;
    const Bitboard first_diagonal = bishop_attacks_bb(ksq, occupied) & occupied;
    si->checkers = (first_straight & straight) | (first_diagonal & diagonal)
                 | (pawn_attacks_bb(us, ksq) & pieces(them, PAWN)) | (knight_attacks_bb(ksq) & pieces(them, KNIGHT));

    Bitboard behind = (rook_attacks_bb(ksq, occupied ^ first_straight) & ~first_straight & straight)
                    | (bishop_attacks_bb(ksq, occupied ^ first_diagonal) & ~first_diagonal & diagonal);
    Bitboard blockers = BB_EMPTY;
    while (behind) blockers |= between_bb(ksq, pop_lsb(behind)) & occupied;   // the lifted piece
    si->block_checkers = blockers;
}

// Makes a move, or changes nothing and says false: with a full state stack, or for a move of no piece of the side to
// move's. Every key is worked out in registers and stored once, and the child's hash entry loads as soon as its key is
// known, so that the board, the checks and the network's update hide the wait for memory
bool Position::do_move(Move m) {
    const Square from = m.from(), to = m.to();
    const Piece pc = board[from], taken = board[to];   // an en passant capture takes nothing from its destination
    const Color us = side_to_move_, them = Color(us ^ 1);
    if (st_ply >= MAX_STATES - 2 || pc == NO_PIECE || piece_color(pc) != us) {
#ifndef NDEBUG
        if (pc == NO_PIECE) std::cerr << "do_move: no piece moves by " << m << " in " << fen() << "\n";
#endif
        return false;
    }
#ifndef NDEBUG
    // Debug builds check the capture flag against the board (release trusts the generator and legal()). Setting
    // NNUE_VERBOSE_MOVE_ERR prints the details
    if (taken != NO_PIECE && (piece_color(taken) == us || !m.is_capture())) {
        if (std::getenv("NNUE_VERBOSE_MOVE_ERR"))
            std::cerr << "do_move: " << m << (piece_color(taken) == us ? " takes a piece of its own side in "
                                                                       : " takes without the capture flag in ") << fen() << "\n";
        return false;
    }
#endif
    const PieceType pt = piece_kind(pc);
    const Bitboard from_bb = square_bb(from), to_bb = square_bb(to);

    const StateInfo& old = *st_;
    StateInfo& st = state_stack[++st_ply];
    st_ = &st;
    ++game_ply_;
    st.captured_piece = piece_type_of(taken);
    st.halfmove_clock = pt == PAWN || taken != NO_PIECE ? 0 : old.halfmove_clock + 1;   // for the 50-move rule

    Key key = old.next_key, pawns = old.pawn_key, minor = old.minor_key, major = old.major_key;
    Key own = old.nonpawn_key[us], theirs = old.nonpawn_key[them];
    const auto change = [&](PieceType kind, Key& side_pieces, Key squares) {
        const KeyGroups& g = KEY_GROUPS[kind];
        key ^= squares;
        pawns ^= squares & g.pawn;
        side_pieces ^= squares & g.nonpawn;
        minor ^= squares & g.minor;
        major ^= squares & g.major;
    };

    if (taken != NO_PIECE) {
        const PieceType victim = piece_kind(taken);
        change(victim, theirs, Zobrist::psq[taken][to]);
        pieces_by_type[victim] ^= to_bb;
        pieces_by_color[them] ^= to_bb;
    }

    board[from] = NO_PIECE;
    pieces_by_color[us] ^= from_bb | to_bb;
    if (m.is_promotion()) {
        const PieceType promoted = m.promotion_type();
        const Piece piece = make_piece(us, promoted);
        change(PAWN, own, Zobrist::psq[pc][from]);
        change(promoted, own, Zobrist::psq[piece][to]);
        pieces_by_type[PAWN] ^= from_bb;
        pieces_by_type[promoted] ^= to_bb;
        board[to] = piece;
    } else {
        change(pt, own, Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to]);
        pieces_by_type[pt] ^= from_bb | to_bb;
        board[to] = pc;
        if (pt == KING) {
            king_square[us] = to;
            if (m.is_castling()) {
                const auto [rook_from, rook_to] = castling_rook(to);
                const Piece rook = make_piece(us, ROOK);
                change(ROOK, own, Zobrist::psq[rook][rook_from] ^ Zobrist::psq[rook][rook_to]);
                move_rook(rook_from, rook_to);
            }
        } else if (m.is_en_passant()) {
            const Square victim = Square(to - (us == WHITE ? 8 : -8));
            change(PAWN, theirs, Zobrist::psq[make_piece(them, PAWN)][victim]);
            pieces_by_type[PAWN] ^= square_bb(victim);
            pieces_by_color[them] ^= square_bb(victim);
            board[victim] = NO_PIECE;
        }
    }

    // A right to castle goes with the king's first move, with its rook's, and with the capture of that rook
    st.castling_rights = old.castling_rights;
    if (old.castling_rights) {
        const int lost = old.castling_rights & ((CORNER_RIGHT[from] & SIDE_RIGHTS[us]) | (CORNER_RIGHT[to] & SIDE_RIGHTS[them])
                                                | (pt == KING ? SIDE_RIGHTS[us] : 0));
        st.castling_rights ^= lost;
        for (int i = 0; i < 4; ++i)
            if (lost >> i & 1) key ^= Zobrist::castling[i];
    }

    // The en passant square is set only where an enemy pawn can capture there
    st.next_key = key ^ Zobrist::side;
    st.ep_square = SQUARE_NONE;
    if (pt == PAWN && (from ^ to) == 16) {
        const Square passed = Square((from + to) / 2);
        if (pawn_attacks_bb(us, passed) & pieces(them, PAWN)) {
            st.ep_square = passed;
            key ^= Zobrist::en_passant[file_of(passed)];
        }
    }
    TT.prefetch(key);

    st.key = key;
    st.pawn_key = pawns;
    st.nonpawn_key[us] = own;
    st.nonpawn_key[them] = theirs;
    st.minor_key = minor;
    st.major_key = major;
    side_to_move_ = them;

    set_check_info(&st);

    // NNUE: apply the move's feature deltas to the child accumulator. Board is now
    // mutated, and `pc` is the pre-move piece, st.captured_piece the victim (if any).
    if (nnue::loaded())
        nnue::update(*this, m, pc, st.captured_piece);

#ifndef NDEBUG
    assert_consistency("do_move");
#endif

    // Record position for repetition detection
    if (history_size < MAX_HISTORY) {
        position_history[history_size++] = key;
    }

    return true;
}

void Position::undo_move(Move m) {
    if (st_ply <= 0) {
        return;
    }

    const Square from = m.from(), to = m.to();
    const Color them = side_to_move_, us = Color(them ^ 1);   // us: the side that made the move
    const Bitboard from_bb = square_bb(from), to_bb = square_bb(to);
    const PieceType captured = st_->captured_piece;
    side_to_move_ = us;

    // The piece goes back, as a pawn if it promoted, and what it took stands on its square again
    Piece pc = board[to];
    pieces_by_color[us] ^= from_bb | to_bb;
    if (m.is_promotion()) {
        pieces_by_type[piece_kind(pc)] ^= to_bb;
        pieces_by_type[PAWN] ^= from_bb;
        pc = make_piece(us, PAWN);
    } else {
        pieces_by_type[piece_kind(pc)] ^= from_bb | to_bb;
    }
    board[from] = pc;
    board[to] = NO_PIECE;
    if (captured != PT_NONE) {
        pieces_by_type[captured] ^= to_bb;
        pieces_by_color[them] ^= to_bb;
        board[to] = make_piece(them, captured);
    } else if (m.is_en_passant()) {
        put_piece(them, PAWN, Square(to - (us == WHITE ? 8 : -8)));
    }
    if (piece_kind(pc) == KING) {
        king_square[us] = from;
        if (m.is_castling()) {
            const auto [rook_from, rook_to] = castling_rook(to);
            move_rook(rook_to, rook_from);
        }
    }

    st_ = &state_stack[--st_ply];
    --game_ply_;

#ifndef NDEBUG
    assert_consistency("undo_move");
#endif

    if (history_size > 0) {
        history_size--;
    }
}

void Position::do_null_move() {
    const StateInfo& old = *st_;
    StateInfo& st = state_stack[++st_ply];
    st = old;
    st.key = old.next_key;   // the other side to move, no en passant square
    st.next_key = old.next_key ^ Zobrist::side;
    st.ep_square = SQUARE_NONE;
    st.captured_piece = PT_NONE;
    // halfmove_clock stays as it is: a pass does not advance the 50-move rule
    st_ = &st;

    // NNUE: the board is unchanged, so the child copies the parent's accumulator
    if (nnue::loaded()) nnue::copy_for_null(*this);

    side_to_move_ = Color(side_to_move_ ^ 1);
    TT.prefetch(st.key);  // as in do_move: the child's probe then hits the cache

    // checkers and block_checkers copied above describe the OLD side to
    // move, but legal()'s fast path trusts them for the new one and would accept
    // moves exposing the new side's own king. Recompute for the flipped side.
    set_check_info(&st);

    ++game_ply_;
}

void Position::undo_null_move() {
    st_ply--;
    st_ = &state_stack[st_ply];
    side_to_move_ = Color(side_to_move_ ^ 1);
    --game_ply_;
}

// Debug builds, after every do_move and undo_move: the board array and the
// bitboards must agree (a mismatch is reported, not fatal)
void Position::assert_consistency([[maybe_unused]] const char* location) {
#ifndef NDEBUG
    for (int sq = 0; sq < 64; ++sq) {
        Piece p = board[sq];
        bool mailbox_has = (p != NO_PIECE);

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

// Whether the exchanges on m's destination leave the side to move at least threshold. The sides take turns, each with
// its least valuable piece, and each may stop where taking gains it nothing. Asked as a question the exchange needs no
// sum (the chessprogramming wiki's swap algorithm with a threshold): the side whose piece stands on the square keeps
// its claim when it can lose that piece outright, or when nothing can take it. Else the other side takes, and claims
// the opposite. Attacks are looked up only as far as the least valuable piece, with the pieces that took lifted off,
// so the lines behind them open by themselves.
bool Position::see_ge(Move m, Value threshold) const {
    static constexpr Value PIECE_VALUE[KING + 1] = {PAWN_VALUE, KNIGHT_VALUE, BISHOP_VALUE, ROOK_VALUE, QUEEN_VALUE, 0};
    const Square from = m.from(), to = m.to();
    const PieceType victim = m.is_en_passant() ? PAWN : piece_type_on(to);
    Value gain = victim == PT_NONE ? VALUE_ZERO : PIECE_VALUE[victim];
    PieceType stands = piece_type_on(from);   // the piece on the square: a promoted pawn as what it became
    if (m.is_promotion()) {
        stands = m.promotion_type();
        gain += PIECE_VALUE[stands] - PIECE_VALUE[PAWN];
    } else if (stands == PT_NONE)
        stands = PAWN;

    // What the side whose piece stands on the square may still lose. No exchange adds to the first capture
    Value room = gain - threshold;
    if (room < 0) return false;
    if (PIECE_VALUE[stands] <= room) return true;

    Bitboard occ = pieces() ^ square_bb(from);
    if (m.is_en_passant()) occ ^= square_bb(Square(to - (side_to_move_ == WHITE ? 8 : -8)));
    const Color us = side_to_move_;
    Color side = us;   // whose piece stands on the square
    do {
        const Color taker = Color(side ^ 1);
        const Bitboard own = pieces(taker) & occ;
        PieceType kind;
        Bitboard with;   // the taker's pieces of its least valuable kind that attacks the square
        if ((with = pawn_attacks_bb(side, to) & own & pieces(PAWN))) kind = PAWN;
        else if ((with = knight_attacks_bb(to) & own & pieces(KNIGHT))) kind = KNIGHT;
        else {
            const Bitboard diagonal = bishop_attacks_bb(to, occ);
            if ((with = diagonal & own & pieces(BISHOP))) kind = BISHOP;
            else {
                const Bitboard straight = rook_attacks_bb(to, occ);
                if ((with = straight & own & pieces(ROOK))) kind = ROOK;
                else if ((with = (diagonal | straight) & own & pieces(QUEEN))) kind = QUEEN;
                else {
                    // The king takes last, and only where the other side has nothing left that attacks the square
                    const Bitboard other = pieces(side) & occ;
                    const bool king_takes = (king_attacks_bb(to) & own & pieces(KING))
                        && !(other & ((pawn_attacks_bb(taker, to) & pieces(PAWN)) | (knight_attacks_bb(to) & pieces(KNIGHT))
                                      | (king_attacks_bb(to) & pieces(KING)) | (diagonal & (pieces(BISHOP) | pieces(QUEEN)))
                                      | (straight & (pieces(ROOK) | pieces(QUEEN)))));
                    return (king_takes ? taker : side) == us;
                }
            }
        }
        occ ^= with & -with;
        room = PIECE_VALUE[stands] - room - 1;
        stands = kind;
        side = taker;
    } while (PIECE_VALUE[stands] > room);
    return side == us;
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
        // The destination must be safe with the king gone from 'from', so a
        // slider's line through the king counts
        Bitboard occ = pieces();
        occ ^= square_bb(from);
        Piece captured_piece = piece_on(to);
        if (captured_piece != NO_PIECE) {
            occ ^= square_bb(to);
        }
        Bitboard attacks = attackers_to(to, occ);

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

    // Any other piece, by the checks and the shields worked out with the position (set_check_info). A shield never
    // helps against a check: its own line and the checker's meet only at the king
    if (!m.is_en_passant()) {
        const bool shields = st_->block_checkers & square_bb(from);
        if (st_->checkers)   // the one checker is taken or its line closed
            return !shields && !more_than_one(st_->checkers)
                && ((between_bb(ksq, lsb(st_->checkers)) | st_->checkers) & square_bb(to));
        // A shield stays on its line, towards the piece it holds off or back towards the king
        return !shields || (between_bb(ksq, to) & square_bb(from)) || (between_bb(ksq, from) & square_bb(to));
    }

    // En passant clears two squares at once, which can open even a rank: the king is looked at after the move
    const Square victim = Square(to - (us == WHITE ? 8 : -8));
    const Bitboard occ_after = (pieces() ^ square_bb(from) ^ square_bb(victim)) | square_bb(to);
    return !(attackers_to(ksq, occ_after) & pieces(them) & ~square_bb(victim));
}

bool Position::pseudo_legal(const Move m) const {
    Square from = m.from();
    Square to = m.to();

    // Squares off the board (is_ok: below SQUARE_NONE = 64) are refused before board[] is read
    if (!is_ok(from) || !is_ok(to)) return false;

    PieceType pt = piece_type_on(from);

    if (pt == PT_NONE) return false;
    if (piece_color(board[from]) != side_to_move_) return false;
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
            return color_of_piece(piece_on(to)) == Color(side_to_move_ ^ 1);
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

bool Position::is_draw() const {
    // 50-move rule: if 100 half-moves (50 full moves) without
    // a pawn push or capture, it's a draw, but checkmate delivered on the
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
            // K+B vs K or K+N vs K: no mating material
            return true;
        }
    }

    // Repetitions: only back to the last pawn move or capture, and only
    // positions with the same side to move (step by 2)
    if (history_size >= 5 && st_->halfmove_clock >= 4) {
        int limit = std::min(st_->halfmove_clock, history_size - 1);
        Key k = st_->key;

        for (int i = 4; i <= limit; i += 2) {
            int idx = history_size - 1 - i;
            if (idx < 0) break;
            if (position_history[idx] == k) {
                // A repetition inside the search is a draw, but one with a position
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

// Every move of one piece that can be taken back (none of a pawn's) by the change it makes to a position's key, the
// side to move included. There are 3,668 of them in 8,192 slots, each in the first free slot from its key's low 13 bits
// on, so a search for a key ends at a free slot. init_zobrist fills the table once, before any thread searches. The
// idea is Marcel van Kervinck's, who hashed the moves in two slots a key (cuckoo hashing). Known from Stockfish (Tom
// Truscott, 2018), Reckless, PlentyChess, Obsidian, Viridithas, Caissa, Halogen and Integral
namespace {
constexpr uint32_t REVERSIBLE_SLOTS = 8192;
struct ReversibleMove {
    Key key;
    Square a, b;   // the two squares, the lower one first
};
ReversibleMove reversible_moves[REVERSIBLE_SLOTS];
// A byte of each slot's key, 0 in a free slot. Nearly every search for a key ends in these 8 KB and leaves the moves'
// 128 KB alone, so the core's caches stay with the network and the histories
uint8_t reversible_tags[REVERSIBLE_SLOTS];

uint8_t reversible_tag(Key key) { return uint8_t(std::max<Key>(key >> 56, 1)); }

void init_reversible_moves() {
    std::fill(std::begin(reversible_tags), std::end(reversible_tags), uint8_t(0));
    for (int pc = WHITE_PAWN; pc < NO_PIECE; ++pc) {
        const PieceType pt = piece_kind(Piece(pc));
        if (pt == PAWN) continue;
        for (int a = 0; a < 64; ++a) {
            const Square from = Square(a);
            Bitboard reach = pt == KNIGHT ? knight_attacks_bb(from) : pt == BISHOP ? bishop_attacks_bb(from)
                           : pt == ROOK ? rook_attacks_bb(from) : pt == KING ? king_attacks_bb(from)
                                                                : bishop_attacks_bb(from) | rook_attacks_bb(from);
            while (reach) {
                const Square to = pop_lsb(reach);
                if (to < from) continue;
                const Key key = Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to] ^ Zobrist::side;
                uint32_t slot = uint32_t(key) & (REVERSIBLE_SLOTS - 1);
                while (reversible_tags[slot]) slot = (slot + 1) & (REVERSIBLE_SLOTS - 1);
                reversible_tags[slot] = reversible_tag(key);
                reversible_moves[slot] = {key, from, to};
            }
        }
    }
}

const ReversibleMove* find_reversible_move(Key key) {
    const uint8_t tag = reversible_tag(key);
    for (uint32_t slot = uint32_t(key) & (REVERSIBLE_SLOTS - 1); reversible_tags[slot];
         slot = (slot + 1) & (REVERSIBLE_SLOTS - 1))
        if (reversible_tags[slot] == tag && reversible_moves[slot].key == key) return &reversible_moves[slot];
    return nullptr;
}
} // namespace

// An earlier position an odd number of plies back, three or more, whose key differs from this one's by one such move of
// a piece of the side to move, with nothing between the two squares: that piece can go back and repeat it. The
// repetition is a draw by the rule of is_draw, at once inside the search, and for a position from before it (the root
// included) only when that position also occurred earlier. Both keys hold the castling rights and the en passant
// square, so those agree too, and the position was legal once, so the move is. Nothing is claimed right after a null
// move, whose position the history does not hold, and across one the sides do not match and no key is found
bool Position::can_repeat() const {
    const int limit = std::min(st_->halfmove_clock, history_size - 1);
    if (limit < 3 || position_history[history_size - 1] != st_->key) return false;
    for (int i = 3; i <= limit; i += 2) {
        const int idx = history_size - 1 - i;
        const ReversibleMove* const r = find_reversible_move(st_->key ^ position_history[idx]);
        if (!r) continue;
        const Square from = board[r->a] != NO_PIECE ? r->a : r->b;
        const Square to = from == r->a ? r->b : r->a;
        if (board[to] != NO_PIECE || color_of_piece(board[from]) != side_to_move_ || (between_bb(from, to) & pieces()))
            continue;
        if (idx >= root_history_size_) return true;
        for (int j = i + 2; j <= limit; j += 2)
            if (position_history[history_size - 1 - j] == position_history[idx]) return true;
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
    init_reversible_moves();
}

Direction Position::pawn_push(Color c) const {
    return c == WHITE ? NORTH : SOUTH;
}

} // namespace luminex
