#pragma once

#include "bitboard.h"
#include "params.h"

// =====================================================================================================================
// The position
// =====================================================================================================================

#include <string>

namespace luminex {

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
    int castling_rights = 0;      // the CastlingRight bits of both sides
    int halfmove_clock = 0;  // Half-moves since last pawn push or capture (for 50-move rule)
    Square ep_square = SQUARE_NONE;
    PieceType captured_piece = PT_NONE;
};

class Position {
public:
    Position() : st_(&dummy_state), st_ply(0) {
        // An empty board is NO_PIECE everywhere (0 is WHITE_PAWN)
        for (int i = 0; i < SQUARE_NONE; ++i) {
            board[i] = NO_PIECE;
        }
        for (int i = 0; i < ALL_PIECES; ++i) {
            pieces_by_type[i] = 0;
        }
        for (int i = 0; i < NO_COLOR; ++i) {
            pieces_by_color[i] = 0;
            king_square[i] = SQUARE_NONE;
        }
        side_to_move_ = WHITE;
        game_ply_ = 0;
    }

    void set(const std::string& fen);
    std::string fen() const;

    Bitboard pieces() const;
    Bitboard pieces(Color c) const;
    Bitboard pieces(PieceType pt) const;
    Bitboard pieces(Color c, PieceType pt) const;
    Bitboard pieces(Color c, PieceType pt1, PieceType pt2) const;

    Piece piece_on(Square s) const;
    PieceType piece_type_on(Square s) const;
    Color color_of_piece(Piece p) const;
    Color side_to_move() const;

    Bitboard checkers() const;
    // Pieces of either colour alone between the side to move's king and an
    // enemy slider aimed at it (set_check_info computes them)
    Bitboard king_blockers() const;

    Square ep_square() const;
    Square king_sq(Color c) const;
    int state_ply() const { return st_ply; }   // current state-stack index (NNUE indexes its accumulator by this)
    const Piece* mailbox() const { return board; }   // the 64 squares' pieces (NNUE's relation rows read it)
    bool castling_allowed(Color c, CastlingRight cr) const;

    int game_ply() const;
    int halfmove_clock() const;
    int castling_rights() const { return st_->castling_rights; }   // the CastlingRight bits still held
    // What the last move took from its destination square: PT_NONE for en passant, as for a move that took nothing
    PieceType captured_type() const { return st_->captured_piece; }

    Key key() const;
    Key key_after(Move m) const;   // the key m leads to, nearly: for prefetching the child's hash entry
    Key table_key() const;   // the key that finds the position in the hash table, which is key() but for ClockKey
    Key pawn_key() const;
    Key nonpawn_key(Color c) const;
    Key minor_key() const;
    Key major_key() const;

    bool is_draw() const;
    // Whether a position since the last capture or pawn move occurred twice
    bool repeated_since_zeroing() const;
    // The search root's place in the history: a repetition of a position
    // from before the search needs a second earlier occurrence (is_draw)
    void mark_root() { root_history_size_ = history_size; }
    bool is_check() const;

    bool do_move(Move m);  // Returns true if move executed, false if failed
    void undo_move(Move m);

    void do_null_move();
    void undo_null_move();

    bool see_ge(Move m, Value threshold = VALUE_ZERO) const;

    bool legal(Move m, bool skip_pseudo = false) const;
    bool pseudo_legal(const Move m) const;
    bool capture(Move m) const;
    bool capture_or_promotion(Move m) const;

    Direction pawn_push(Color c) const;
    void assert_consistency(const char* location);  // Debug: check board consistency (made public for uci.cpp)

    Bitboard attackers_to(Square s) const;
    Bitboard attackers_to(Square s, Bitboard occupied) const;

    static constexpr int MAX_MOVES = 256;
    static constexpr int MAX_PLY = 246;

private:
    void put_piece(Color c, PieceType pt, Square s);
    void move_rook(Square from, Square to);   // castling's

    void set_check_info(StateInfo* st);

    Bitboard pieces_by_type[ALL_PIECES] = {};
    Bitboard pieces_by_color[NO_COLOR] = {};
    Piece board[SQUARE_NONE];  // Initialized in constructor to NO_PIECE

    Square king_square[NO_COLOR] = {};

    Color side_to_move_ = WHITE;
    StateInfo* st_ = nullptr;
    int game_ply_ = 0;
    int st_ply = 0;  // Index into state_stack

    static constexpr int MAX_STATES = 2048;  // Must support long games (not just search depth)
    StateInfo state_stack[MAX_STATES] = {};
    StateInfo dummy_state;  // For default initialization

    // Keys for repetition detection, as deep as the state stack so every do_move
    // records its key and every undo_move removes one
    static constexpr int MAX_HISTORY = MAX_STATES;
    Key position_history[MAX_HISTORY];
    int history_size = 0;
    int root_history_size_ = 0;
};

inline Bitboard Position::pieces() const { return pieces_by_color[WHITE] | pieces_by_color[BLACK]; }
inline Bitboard Position::pieces(Color c) const { return pieces_by_color[c]; }
inline Bitboard Position::pieces(PieceType pt) const { return pieces_by_type[pt]; }
inline Bitboard Position::pieces(Color c, PieceType pt) const { return pieces_by_color[c] & pieces_by_type[pt]; }
inline Bitboard Position::pieces(Color c, PieceType pt1, PieceType pt2) const { return pieces_by_color[c] & (pieces_by_type[pt1] | pieces_by_type[pt2]); }

inline Piece Position::piece_on(Square s) const { return is_ok(s) ? board[s] : NO_PIECE; }
inline PieceType Position::piece_type_on(Square s) const { return is_ok(s) ? piece_type_of(board[s]) : PT_NONE; }
inline Color Position::color_of_piece(Piece p) const { return luminex::color_of_piece(p); }
inline Color Position::side_to_move() const { return side_to_move_; }

inline Bitboard Position::checkers() const { return st_->checkers; }
inline Bitboard Position::king_blockers() const { return st_->block_checkers; }

inline Square Position::ep_square() const { return st_->ep_square; }
inline Square Position::king_sq(Color c) const { return king_square[c]; }
inline bool Position::castling_allowed([[maybe_unused]] Color c, CastlingRight cr) const { return st_->castling_rights & cr; }

inline int Position::game_ply() const { return game_ply_; }

inline int Position::halfmove_clock() const { return st_->halfmove_clock; }

inline Key Position::key() const { return st_->key; }
inline Key Position::pawn_key() const { return st_->pawn_key; }
inline Key Position::nonpawn_key(Color c) const { return st_->nonpawn_key[int(c)]; }
inline Key Position::minor_key() const { return st_->minor_key; }
inline Key Position::major_key() const { return st_->major_key; }

inline bool Position::is_check() const { return checkers() != 0; }

// Zobrist hash keys
namespace Zobrist {
    extern Key psq[NO_PIECE + 1][64];   // [piece][square], zeros for no piece
    extern Key castling[4];
    extern Key en_passant[8];     // by file
    extern Key side;

    void init();
}

// ClockKey of ideas-engines: the hash table tells a position apart by the clock of the 50-move rule too, in steps of eight
// plies from the 16th on, since the same board is worth less the nearer that draw comes. The clock changes the low half of
// the key alone, which finds the entry, and not the high half, which names the position in it. So a probe, a peek and a
// prefetch need the key with the clock and a store may take either. Repetitions go by the plain key. Known from Reckless
// (Arseniy Surkov), Hobbes (Dan Kelsey), Halogen and PlentyChess (Yoshie2000)
inline Key clock_part(int halfmoves) {
    if (!own_on(SPSAParams::get().clock_key) || halfmoves < 16) return 0;
    return Key(uint32_t(halfmoves / 8 - 1) * 0x9E3779B1u);
}

// The key m leads to, for prefetching the child's hash entry when the move is picked rather than when it is made:
// the moved piece, a captured piece, the side to move and the parent's en passant square. Castling's rook, a
// promotion, an en passant capture, a new en passant square and lost castling rights are left out: they are rare,
// and for them the prefetch only loads a line the probe will not read. It is the key as the hash table knows it (ClockKey)
inline Key Position::key_after(Move m) const {
    const Square from = m.from(), to = m.to();
    const Key* const mover = Zobrist::psq[board[from]];
    const bool starts_clock = board[from] == WHITE_PAWN || board[from] == BLACK_PAWN || board[to] != NO_PIECE;
    return st_->next_key ^ mover[from] ^ mover[to] ^ Zobrist::psq[board[to]][to]
         ^ clock_part(starts_clock ? 0 : st_->halfmove_clock + 1);
}

inline Key Position::table_key() const { return st_->key ^ clock_part(st_->halfmove_clock); }

void init_zobrist();

// Direction constants for pawn push
enum : Direction {
    NORTH = 8,
    EAST = 1,
    SOUTH = -8,
    WEST = -1,
    NORTH_EAST = NORTH + EAST,
    NORTH_WEST = NORTH + WEST,
    SOUTH_EAST = SOUTH + EAST,
    SOUTH_WEST = SOUTH + WEST
};

} // namespace luminex
