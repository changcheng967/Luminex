#pragma once

#include "bitboard.h"

// =====================================================================================================================
// The position
// =====================================================================================================================

#include <string>

namespace luminex {

// Position state for undo
struct StateInfo {
    Key key = 0;
    Key pawn_key = 0;
    Key nonpawn_key[2] = {0, 0};  // Non-pawn hash per color [WHITE, BLACK]
    Key minor_key = 0;            // Minor piece hash (knights + bishops)
    Key major_key = 0;            // Major piece hash (rooks + queens)
    Bitboard checkers = 0;
    Bitboard pinned = 0;
    Bitboard block_checkers = 0;
    Square ep_square = SQUARE_NONE;
    int castling_rights = 0;
    int ply = 0;
    Move move = MOVE_NONE;
    PieceType captured_piece = PT_NONE;
    int halfmove_clock = 0;  // Half-moves since last pawn push or capture (for 50-move rule)
};

class Position {
public:
    Position() : st_(&state_stack[0]), st_ply(0) {
        // An empty board is NO_PIECE everywhere (0 is WHITE_PAWN)
        for (int i = 0; i < SQUARE_NONE; ++i) {
            board[i] = NO_PIECE;
        }
        // Initialize all other state properly
        for (int i = 0; i < ALL_PIECES; ++i) {
            pieces_by_type[i] = 0;
        }
        for (int i = 0; i < NO_COLOR; ++i) {
            pieces_by_color[i] = 0;
            king_square[i] = SQUARE_NONE;
            castling_rights_[i] = 0;
            castling_rook_square_[i][0] = SQUARE_NONE;
            castling_rook_square_[i][1] = SQUARE_NONE;
            castling_path_[i][0] = 0;
            castling_path_[i][1] = 0;
        }
        side_to_move_ = WHITE;
        game_ply_ = 0;
    }

    // A copy's state pointer is into its own state stack, never its source's:
    // the copy is a position of its own from the start, whatever its source
    // does afterwards. Only the used part of the stack and the history is copied.
    Position(const Position& other);
    Position& operator=(const Position& other);

    // The position the FEN describes. A FEN that does not describe one the
    // engine can play from (position.cpp lists the rules) leaves the position
    // as it was and returns false, with the reason in *why.
    bool set(const std::string& fen, std::string* why = nullptr);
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
    Bitboard pinned() const;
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

    Key key() const;
    Key key_after(Move m) const;   // the key m leads to, nearly: for prefetching the child's hash entry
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

    // do_move makes m and returns true, or changes nothing and returns false
    // (no piece of the side to move on m's from-square, or a full state
    // stack). undo_move takes back the move of the last do_move that returned
    // true, and only that.
    bool do_move(Move m);
    void undo_move(Move m);

    // Between the moves of a game (the UCI position command), never inside a
    // search: once the game fills the half of the state stack that is its
    // share, the states and keys no later position can read are dropped, so
    // a game of any length leaves the search the other half.
    void compact_history();

    void do_null_move();
    void undo_null_move();

    bool see_ge(Move m, Value threshold = VALUE_ZERO) const;
    Value exchange(Square to, Color stm, Bitboard occ, PieceType captured) const;

    bool legal(Move m, bool skip_pseudo = false) const;    bool pseudo_legal(const Move m) const;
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
    void remove_piece(Square s);
    void move_piece(Square from, Square to);

    void set_check_info(StateInfo* st);
    bool validate_move(Move m, Square from, Square to, Piece moved_pc, PieceType captured) const;

    Bitboard xray_blockers(Bitboard& pinners) const;

    // Every member below is copied by the copy assignment (position.cpp): a
    // member added here is added there too.
    Bitboard pieces_by_type[ALL_PIECES] = {};
    Bitboard pieces_by_color[NO_COLOR] = {};
    Piece board[SQUARE_NONE];  // Initialized in constructor to NO_PIECE

    Square king_square[NO_COLOR] = {};

    Color side_to_move_ = WHITE;
    StateInfo* st_ = nullptr;  // always &state_stack[st_ply]
    int game_ply_ = 0;
    int st_ply = 0;  // Index into state_stack

    // One state per move made since the position was set, for undo_move. The
    // game's moves use at most half of it (compact_history), the search the
    // rest; the network's accumulator stack (nnue.cpp) has as many entries.
    static constexpr int MAX_STATES = 2048;
    StateInfo state_stack[MAX_STATES] = {};

    int castling_rights_[NO_COLOR] = {};
    Square castling_rook_square_[NO_COLOR][2] = {};
    Bitboard castling_path_[NO_COLOR][2] = {};

    // Position history for repetition detection
    // As deep as the state stack: a game plus its search can never outgrow it, so
    // every do_move records its key and every undo_move removes one (at 1024, a
    // game past ~775 plies stopped recording while undo_move kept removing).
    // compact_history keeps the game's part within half of it, as the stack's.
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
inline Color Position::color_of_piece(Piece p) const { return p == NO_PIECE ? NO_COLOR : static_cast<Color>(p / 6); }
inline Color Position::side_to_move() const { return side_to_move_; }

inline Bitboard Position::checkers() const { return st_->checkers; }
inline Bitboard Position::pinned() const { return st_->pinned; }
inline Bitboard Position::king_blockers() const { return st_->block_checkers; }

inline Square Position::ep_square() const { return st_->ep_square; }
inline Square Position::king_sq(Color c) const { return king_square[c]; }
inline bool Position::castling_allowed(Color c, CastlingRight cr) const { return castling_rights_[c] & cr; }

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
    // Match sizes in position.cpp implementation
    extern Key psq[2][8][64];     // piece-square keys [color][pieceType][square]
    extern Key castling[4];       // castling rights keys
    extern Key en_passant[8];     // en passant file keys
    extern Key side;              // side to move key

    void init();  // Initialize Zobrist keys with random values
}

// Zobrist initialization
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
