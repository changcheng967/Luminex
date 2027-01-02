#pragma once

#include "bitboard.h"

// =====================================================================================================================
// The position
// =====================================================================================================================

#include <algorithm>
#include <iterator>
#include <string>

namespace luminex {

inline constexpr char START_FEN[] = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Position state for undo
struct StateInfo {
    Key key = 0;
    Key next_key = 0;             // key for the other side to move and without the en passant square: a child's starts here
    Key pawn_key = 0;
    Key nonpawn_key[2] = {0, 0};  // Non-pawn hash per color [WHITE, BLACK]
    Key minor_key = 0;            // Minor piece hash (knights + bishops)
    Key major_key = 0;            // Major piece hash (rooks + queens)
    Bitboard checkers = 0;
    Bitboard block_checkers = 0;
    Bitboard block_theirs = 0;    // the same before the other side's king, once theirs_known (king_blockers)
    bool theirs_known = false;
    int castling_rights = 0;      // the CastlingRight bits of both sides
    int halfmove_clock = 0;  // Half-moves since last pawn push or capture (for 50-move rule)
    Square ep_square = SQUARE_NONE;
    PieceType captured_piece = PT_NONE;
};

class Position {
public:
    static constexpr int MAX_STATES = 2048;   // moves made one after another, those of a long game included

    // An empty board is NO_PIECE everywhere (0 is WHITE_PAWN), and its kings stand on no square (0 is A1)
    Position() {
        std::fill(std::begin(board), std::end(board), NO_PIECE);
        king_square[WHITE] = king_square[BLACK] = SQUARE_NONE;
    }
    Position(const Position&) = delete;   // the copy's state would be the other one's: set_from

    void set(const std::string& fen);
    // Becomes a copy of other that can make moves from there and take them back. The states before its last one stay
    // out: a plain copy moves 200 KB and pushes the search's tables out of the caches
    void set_from(const Position& other);
    std::string fen() const;

    Bitboard pieces() const { return pieces_by_color[WHITE] | pieces_by_color[BLACK]; }
    Bitboard pieces(Color c) const { return pieces_by_color[c]; }
    Bitboard pieces(PieceType pt) const { return pieces_by_type[pt]; }
    Bitboard pieces(Color c, PieceType pt) const { return pieces_by_color[c] & pieces_by_type[pt]; }
    Bitboard pieces(Color c, PieceType pt1, PieceType pt2) const {
        return pieces_by_color[c] & (pieces_by_type[pt1] | pieces_by_type[pt2]);
    }

    Piece piece_on(Square s) const { return is_ok(s) ? board[s] : NO_PIECE; }
    PieceType piece_type_on(Square s) const { return piece_type_of(piece_on(s)); }
    // What m takes, PT_NONE for a quiet move
    PieceType victim_of(Move m) const { return m.is_en_passant() ? PAWN : piece_type_on(m.to()); }
    Color side_to_move() const { return side_to_move_; }

    Bitboard checkers() const { return st_->checkers; }
    bool is_check() const { return checkers() != 0; }
    // Pieces of either colour alone between c's king and an enemy slider aimed at it. Those before the side to move's king
    // are known (set_check_info), the others are worked out at the first question
    Bitboard king_blockers(Color c) const {
        if (c == side_to_move_) return st_->block_checkers;
        if (!st_->theirs_known) {
            sliders_on(c, st_->block_theirs);
            st_->theirs_known = true;
        }
        return st_->block_theirs;
    }

    Square ep_square() const { return st_->ep_square; }
    Square king_sq(Color c) const { return king_square[c]; }
    int state_ply() const { return st_ply; }   // current state-stack index (NNUE indexes its accumulator by this)
    const Piece* mailbox() const { return board; }   // the 64 squares' pieces (NNUE's relation rows read it)

    int game_ply() const { return game_ply_; }
    int halfmove_clock() const { return st_->halfmove_clock; }
    int castling_rights() const { return st_->castling_rights; }   // the CastlingRight bits still held
    bool castling_allowed(CastlingRight cr) const { return st_->castling_rights & cr; }
    // What the last move took from its destination square: PT_NONE for en passant, as for a move that took nothing
    PieceType captured_type() const { return st_->captured_piece; }

    Key key() const { return st_->key; }
    Key key_after(Move m) const;   // the key m leads to, nearly: for prefetching the child's hash entry
    Key pawn_key() const { return st_->pawn_key; }
    Key nonpawn_key(Color c) const { return st_->nonpawn_key[c]; }
    Key minor_key() const { return st_->minor_key; }
    Key major_key() const { return st_->major_key; }

    bool is_draw() const;
    // How many plies ago the position inside the search stood that this one repeats, 0 for none (path_from)
    int repeats_back() const;
    // The key of the position so many plies ago, and how many plies ago the one of that key stood inside the search since the
    // last capture or pawn move, 0 for never (path_line)
    Key key_back(int back) const { return position_history[history_size - 1 - back]; }
    int back_on_line(Key k) const {
        for (int back = 1; back <= std::min(st_->halfmove_clock, history_size - 1 - root_history_size_); ++back)
            if (position_history[history_size - 1 - back] == k) return back;
        return 0;
    }
    // Whether the side to move has a move that repeats a position and draws by the rule of is_draw
    bool can_repeat() const;
    // Whether a position since the last capture or pawn move occurred twice
    bool repeated_since_zeroing() const;
    // The search root's place in the history: a repetition of a position
    // from before the search needs a second earlier occurrence (is_draw)
    void mark_root() { root_history_size_ = history_size; }

    bool do_move(Move m);  // Returns true if move executed, false if failed
    void undo_move(Move m);

    void do_null_move();
    void undo_null_move();

    // Whether the exchanges on m's destination leave the side to move at least threshold
    bool see_ge(Move m, Value threshold = VALUE_ZERO) const;

    bool legal(Move m, bool skip_pseudo = false) const;
    bool pseudo_legal(Move m) const;

    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard attackers_to(Square s, Bitboard occupied) const;

private:
    void put_piece(Color c, PieceType pt, Square s);
    void move_rook(Square from, Square to);   // castling's
    void assert_consistency() const;   // in debug builds the board and the bitboards agree

    void set_check_info(StateInfo* st);
    Bitboard sliders_on(Color c, Bitboard& blockers) const;
    Bitboard on_king(Color c, Bitboard occ, Bitboard present) const;
    bool exchange_holds(Move m, PieceType stands, Value room) const;

    Bitboard pieces_by_type[PT_NONE] = {};
    Bitboard pieces_by_color[NO_COLOR] = {};
    Piece board[SQUARE_NONE];  // Initialized in constructor to NO_PIECE

    Square king_square[NO_COLOR];

    Color side_to_move_ = WHITE;
    StateInfo* st_ = state_stack;
    int game_ply_ = 0;
    int st_ply = 0;  // Index into state_stack
    StateInfo state_stack[MAX_STATES] = {};

    // Keys for repetition detection, as deep as the state stack: every do_move
    // records its key and every undo_move removes one
    Key position_history[MAX_STATES];
    int history_size = 0;
    int root_history_size_ = 0;
};

// Zobrist hash keys
namespace Zobrist {
    extern Key psq[NO_PIECE + 1][64];   // [piece][square], zeros for no piece
    extern Key castling[4];
    extern Key en_passant[8];     // by file
    extern Key side;

    void init();
}

// The key m leads to, for prefetching the child's hash entry when the move is picked rather than when it is made:
// the moved piece, a captured piece, the side to move and the parent's en passant square. Castling's rook, a
// promotion, an en passant capture, a new en passant square and lost castling rights are left out: they are rare,
// and for them the prefetch only loads a line the probe will not read.
inline Key Position::key_after(Move m) const {
    const Square from = m.from(), to = m.to();
    const Key* const mover = Zobrist::psq[board[from]];
    return st_->next_key ^ mover[from] ^ mover[to] ^ Zobrist::psq[board[to]][to];
}

// Most questions are answered here, where they are asked: the first capture gains too little, or what takes may be lost
// as well
inline bool Position::see_ge(Move m, Value threshold) const {
    const PieceType stands = m.is_promotion() ? m.promotion_type() : piece_type_on(m.from());
    const Value gain = PIECE_VALUE[victim_of(m)] + (m.is_promotion() ? PIECE_VALUE[stands] - PAWN_VALUE : VALUE_ZERO);
    const Value room = gain - threshold;
    return room >= 0 && (PIECE_VALUE[stands] <= room || exchange_holds(m, stands, room));
}

} // namespace luminex
