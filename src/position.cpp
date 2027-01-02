#include "luminex.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <sstream>
#include <string_view>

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
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 8; ++pt)
            for (int s = 0; s < 64; ++s) {
                const Key k = next();
                if (pt <= KING) psq[make_piece(Color(c), PieceType(pt))][s] = k;
            }
    for (Key& k : en_passant) k = next();
    for (Key& k : castling) k = next();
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
    std::fill(std::begin(board), std::end(board), NO_PIECE);
    std::fill(std::begin(pieces_by_type), std::end(pieces_by_type), BB_EMPTY);
    std::fill(std::begin(pieces_by_color), std::end(pieces_by_color), BB_EMPTY);
    king_square[WHITE] = king_square[BLACK] = SQUARE_NONE;   // until the FEN places the kings

    std::istringstream ss(fen);
    std::string token;

    // Piece placement, from the eighth rank down. A letter that names no piece and a piece off the board are skipped
    ss >> token;
    int sq = A8;
    for (char c : token) {
        if (c == '/')
            sq -= 16;   // to the start of the next rank
        else if (std::isdigit(c))
            sq += c - '0';
        else if (const size_t kind = std::string_view("PNBRQK").find(char(std::toupper(c))); kind <= KING && is_ok(Square(sq)))
            put_piece(std::islower(c) ? BLACK : WHITE, PieceType(kind), Square(sq++));
    }

    // Side to move
    ss >> token;
    side_to_move_ = (token == "w") ? WHITE : BLACK;

    st_ply = 0;
    st_ = &state_stack[0];
    *st_ = StateInfo{};

    // Castling rights, each only with its king and its rook at home
    static constexpr struct { char letter; CastlingRight right; Color side; Square king, rook; } RIGHTS[] = {
        {'K', WHITE_KINGSIDE, WHITE, E1, H1}, {'Q', WHITE_QUEENSIDE, WHITE, E1, A1},
        {'k', BLACK_KINGSIDE, BLACK, E8, H8}, {'q', BLACK_QUEENSIDE, BLACK, E8, A8}};
    ss >> token;
    for (const auto& r : RIGHTS)
        if (token.contains(r.letter) && king_square[r.side] == r.king && board[r.rook] == make_piece(r.side, ROOK))
            st_->castling_rights |= r.right;

    // En passant square. Canonical rule (same one do_move applies): keep it
    // only when a pawn of the side to move can actually capture there. An
    // uncapturable square would be XORed out of the key on the next move
    // without ever having been XORed in.
    ss >> token;
    const Color them = Color(side_to_move_ ^ 1);
    if (token.size() == 2 && token[0] >= 'a' && token[0] <= 'h' && token[1] == (them == WHITE ? '3' : '6')) {
        const Square ep = Square((token[1] - '1') * 8 + (token[0] - 'a'));
        const Square passer = Square(them == WHITE ? ep + 8 : ep - 8);   // the pawn that has just passed it
        if (board[ep] == NO_PIECE && board[passer] == make_piece(them, PAWN)
            && (pawn_attacks_bb(them, square_bb(ep)) & pieces(side_to_move_, PAWN)))
            st_->ep_square = ep;
    }

    // The clock of the 50-move rule, which ends the game at 100, and the move number, which sets game_ply_. Either is 0
    // where the FEN lacks it
    int fullmove = 0;
    ss >> st_->halfmove_clock;
    st_->halfmove_clock = std::clamp(st_->halfmove_clock, 0, 100);
    game_ply_ = ss >> fullmove ? (std::clamp(fullmove, 1, 9999) - 1) * 2 + (side_to_move_ == BLACK) : 0;

    set_check_info(st_);

    // Position key
    Key k = (side_to_move_ == BLACK) ? Zobrist::side : 0;

    // The keys of the pawns, of each side's other pieces, of the knights and bishops, and of the rooks and queens
    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        const Piece pc = board[s];
        const KeyGroups& g = KEY_GROUPS[piece_type_of(pc)];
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
    // do_move), so its key contribution is unconditional here.
    st_->next_key = k ^ Zobrist::side;
    if (st_->ep_square != SQUARE_NONE) k ^= Zobrist::en_passant[file_of(st_->ep_square)];
    st_->key = k;

    // The history for the repetitions
    position_history[0] = k;
    history_size = 1;

    // Seed the NNUE accumulator for the root position (full rebuild), last, since it reads the pawn key too. No-op if no
    // net loaded.
    if (nnue::loaded()) nnue::refresh(*this);
}

std::string Position::fen() const {
    std::ostringstream ss;

    // Piece placement
    for (int r = RANK_8; r >= RANK_1; --r) {
        int empty = 0;
        const auto put_empty = [&] { if (empty) ss << std::exchange(empty, 0); };
        for (int f = FILE_A; f <= FILE_H; ++f) {
            const Piece pc = board[make_square(File(f), Rank(r))];
            if (pc == NO_PIECE) {
                ++empty;
                continue;
            }
            put_empty();
            ss << piece_char(piece_color(pc), piece_type_of(pc));
        }
        put_empty();
        if (r > RANK_1) ss << '/';
    }

    // Side to move
    ss << (side_to_move_ == WHITE ? " w " : " b ");

    // Castling rights
    for (int i = 0; i < 4; ++i)
        if (st_->castling_rights >> i & 1) ss << "KQkq"[i];
    if (!st_->castling_rights) ss << '-';

    // En passant, and the halfmove and fullmove clocks
    ss << ' ' << st_->ep_square << ' ' << st_->halfmove_clock << ' ' << 1 + game_ply_ / 2;
    return ss.str();
}

void Position::put_piece(Color c, PieceType pt, Square s) {
    board[s] = make_piece(c, pt);
    pieces_by_type[pt] |= square_bb(s);
    pieces_by_color[c] |= square_bb(s);
    if (pt == KING) king_square[c] = s;
}

void Position::move_rook(Square from, Square to) {
    const Piece rook = board[from];
    const Bitboard both = square_bb(from) | square_bb(to);
    pieces_by_color[piece_color(rook)] ^= both;
    pieces_by_type[ROOK] ^= both;
    board[from] = NO_PIECE;
    board[to] = rook;
}

Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks_bb(WHITE, s) & pieces(BLACK, PAWN))
         | (pawn_attacks_bb(BLACK, s) & pieces(WHITE, PAWN))
         | (knight_attacks_bb(s) & pieces(KNIGHT))
         | (king_attacks_bb(s) & pieces(KING))
         | (rook_attacks_bb(s, occupied) & (pieces(ROOK) | pieces(QUEEN)))
         | (bishop_attacks_bb(s, occupied) & (pieces(BISHOP) | pieces(QUEEN)));
}

void Position::set_from(const Position& other) {
    std::copy_n(other.pieces_by_type, int(PT_NONE), pieces_by_type);
    std::copy_n(other.pieces_by_color, int(NO_COLOR), pieces_by_color);
    std::copy_n(other.board, int(SQUARE_NONE), board);
    std::copy_n(other.king_square, int(NO_COLOR), king_square);
    side_to_move_ = other.side_to_move_;
    game_ply_ = other.game_ply_;
    st_ply = other.st_ply;
    state_stack[st_ply] = *other.st_;
    st_ = &state_stack[st_ply];
    std::copy_n(other.position_history, other.history_size, position_history);
    history_size = other.history_size;
    root_history_size_ = other.root_history_size_;
}

// The sliders of the other side that see c's king, from the king's own lines, and in `blockers` the pieces of either colour
// that alone keep one off: the first piece on each line is lifted, and a slider of the line's kind that then sees the king
// makes it a blocker
Bitboard Position::sliders_on(Color c, Bitboard& blockers) const {
    const Color them = Color(c ^ 1);
    const Square ksq = king_square[c];
    const Bitboard occupied = pieces(), straight = pieces(them, ROOK, QUEEN), diagonal = pieces(them, BISHOP, QUEEN);
    const Bitboard first_straight = rook_attacks_bb(ksq, occupied) & occupied;
    const Bitboard first_diagonal = bishop_attacks_bb(ksq, occupied) & occupied;
    Bitboard behind = (rook_attacks_bb(ksq, occupied ^ first_straight) & ~first_straight & straight)
                    | (bishop_attacks_bb(ksq, occupied ^ first_diagonal) & ~first_diagonal & diagonal);
    Bitboard lifted = BB_EMPTY;
    while (behind) lifted |= between_bb(ksq, pop_lsb(behind)) & occupied;
    blockers = lifted;
    return (first_straight & straight) | (first_diagonal & diagonal);
}

// The checks on the side to move's king and the pieces that keep others off. The enemy king never gives check
void Position::set_check_info(StateInfo* si) {
    const Color us = side_to_move_, them = Color(us ^ 1);
    const Square ksq = king_square[us];
    si->checkers = sliders_on(us, si->block_checkers) | (pawn_attacks_bb(us, ksq) & pieces(them, PAWN))
                 | (knight_attacks_bb(ksq) & pieces(them, KNIGHT));
    si->theirs_known = false;
}

// The sliders of the other side among `present` that see c's king when the pieces stand as in occ
inline Bitboard Position::on_king(Color c, Bitboard occ, Bitboard present) const {
    const Bitboard others = pieces(Color(c ^ 1)) & present;
    const Square ksq = king_square[c];
    return others & ((rook_attacks_bb(ksq, occ) & (pieces(ROOK) | pieces(QUEEN)))
                     | (bishop_attacks_bb(ksq, occ) & (pieces(BISHOP) | pieces(QUEEN))));
}

// Makes a legal move, or with a full state stack changes nothing and says false. Every key is worked out in registers
// and stored once, and the child's hash entry loads as soon as its key is known, so that the board, the checks and the
// network's update hide the wait for memory
bool Position::do_move(Move m) {
    if (st_ply >= MAX_STATES - 2) return false;
    const Square from = m.from(), to = m.to();
    const Piece pc = board[from], taken = board[to];   // an en passant capture takes nothing from its destination
    const Color us = side_to_move_, them = Color(us ^ 1);
    assert(color_of_piece(pc) == us);
    assert(taken == NO_PIECE || (piece_color(taken) == them && m.is_capture()));   // as the generator and legal() have it
    const PieceType pt = piece_type_of(pc), victim = piece_type_of(taken);
    const Bitboard from_bb = square_bb(from), to_bb = square_bb(to);

    const StateInfo& old = *st_;
    StateInfo& st = state_stack[++st_ply];
    st_ = &st;
    ++game_ply_;
    st.captured_piece = victim;
    const bool starts_clock = (pt == PAWN) | (victim != PT_NONE);   // of the 50-move rule, anew
    st.halfmove_clock = (old.halfmove_clock + 1) & (int(starts_clock) - 1);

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

    if (victim != PT_NONE) {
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
            const Square pawn = Square(to - (us == WHITE ? 8 : -8));
            change(PAWN, theirs, Zobrist::psq[make_piece(them, PAWN)][pawn]);
            pieces_by_type[PAWN] ^= square_bb(pawn);
            pieces_by_color[them] ^= square_bb(pawn);
            board[pawn] = NO_PIECE;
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

    assert_consistency();
    position_history[history_size++] = key;   // for the repetitions
    return true;
}

void Position::undo_move(Move m) {
    const Square from = m.from(), to = m.to();
    const Color them = side_to_move_, us = Color(them ^ 1);   // us: the side that made the move
    const Bitboard from_bb = square_bb(from), to_bb = square_bb(to);
    const PieceType captured = st_->captured_piece;
    side_to_move_ = us;

    // The piece goes back, as a pawn if it promoted, and what it took stands on its square again
    Piece pc = board[to];
    pieces_by_color[us] ^= from_bb | to_bb;
    if (m.is_promotion()) {
        pieces_by_type[piece_type_of(pc)] ^= to_bb;
        pieces_by_type[PAWN] ^= from_bb;
        pc = make_piece(us, PAWN);
    } else {
        pieces_by_type[piece_type_of(pc)] ^= from_bb | to_bb;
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
    if (piece_type_of(pc) == KING) {
        king_square[us] = from;
        if (m.is_castling()) {
            const auto [rook_from, rook_to] = castling_rook(to);
            move_rook(rook_to, rook_from);
        }
    }

    st_ = &state_stack[--st_ply];
    --game_ply_;
    --history_size;
    assert_consistency();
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
    st_ = &state_stack[--st_ply];
    side_to_move_ = Color(side_to_move_ ^ 1);
    --game_ply_;
}

void Position::assert_consistency() const {
#ifndef NDEBUG
    for (int s = A1; s <= H8; ++s) {
        const Piece pc = board[s];
        assert(square_bb(Square(s)) & (pc == NO_PIECE ? ~pieces() : pieces(piece_color(pc), piece_type_of(pc))));
    }
#endif
}

// The exchange behind see_ge, once m is played: whether it leaves the side that moved what see_ge asked for. `stands` is
// the piece on the square, a promoted pawn as what it became, and `room` what the side it belongs to may still lose. The
// sides take turns, each with its least valuable piece, and each may stop where taking gains it nothing. Asked as a
// question the exchange needs no sum (the chessprogramming wiki's swap algorithm with a threshold): the side whose piece
// stands on the square keeps its claim when it can lose that piece outright, or when nothing can take it. Else the other
// side takes, and claims the opposite. Attacks are looked up only as far as the least valuable piece, with the pieces
// that took lifted off, so the lines behind them open by themselves.
bool Position::exchange_holds(Move m, PieceType stands, Value room) const {
    const Square from = m.from(), to = m.to();
    const Color us = side_to_move_, them = Color(us ^ 1);
    Color side = us;   // whose piece stands on the square
    Bitboard came = square_bb(from);   // and where it came from, with the pawn that an en passant capture lifts
    if (m.is_en_passant()) came |= square_bb(Square(to - (us == WHITE ? 8 : -8)));
    Bitboard occ = pieces() ^ came;
    Bitboard shields[NO_COLOR];
    shields[us] = king_blockers(us);
    shields[them] = king_blockers(them);
    Bitboard pinned = BB_EMPTY;   // the taker's pieces found unable to take
    do {
        const Color taker = Color(side ^ 1);
        Bitboard own = pieces(taker) & occ & ~pinned;
        // Whatever stands on the square is taken, so the checks come from the sliders elsewhere
        const Bitboard elsewhere = occ & ~square_bb(to);
        // Where the piece has uncovered a check by coming, only the king answers it by taking here
        if ((shields[taker] & came) && on_king(taker, occ | square_bb(to), elsewhere)) own &= pieces(KING);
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
        // A piece that alone kept a slider off its own king before the move takes only along that line. Where one of these
        // does not, the side looks again without it. Pins count in Stockfish's exchange since 2009 (Marco Costalba)
        Bitboard held = BB_EMPTY;
        for (Bitboard tied = with & shields[taker]; tied;) {
            const Bitboard piece = square_bb(pop_lsb(tied));
            if (on_king(taker, (occ ^ piece) | square_bb(to), elsewhere)) held |= piece;
        }
        pinned |= held;
        if (held) continue;
        came = with & -with;
        occ ^= came;
        room = PIECE_VALUE[stands] - room - 1;
        stands = kind;
        side = taker;
        pinned = BB_EMPTY;
    } while (PIECE_VALUE[stands] > room);
    return side == us;
}

bool Position::legal(Move m, bool skip_pseudo) const {
    // The generator's moves need no look at the pseudo-legal rules
    if (!m || (!skip_pseudo && !pseudo_legal(m))) return false;

    const Square from = m.from(), to = m.to();
    const Color us = side_to_move_, them = Color(us ^ 1);
    const Square ksq = king_square[us];

    if (from == ksq) {
        // The destination must be safe with the king gone, so that a slider's line through him counts
        if (attackers_to(to, pieces() ^ square_bb(from)) & pieces(them)) return false;
        if (!m.is_castling()) return true;
        // Not out of a check, nor over an attacked square, and with nothing between him and his rook
        const auto [rook, passed] = castling_rook(to);
        return !is_check() && !(attackers_to(passed) & pieces(them)) && board[rook] == make_piece(us, ROOK)
            && !(between_bb(from, rook) & pieces());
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

// Whether the generator could make m here, flags and all
bool Position::pseudo_legal(Move m) const {
    const Square from = m.from(), to = m.to();
    const Color us = side_to_move_;
    const Bitboard from_bb = square_bb(from), to_bb = square_bb(to);
    if (!(pieces(us) & from_bb) || (pieces(us) & to_bb)) return false;
    const PieceType pt = piece_type_of(board[from]);
    const uint16_t flags = m.flags();

    // legal() looks at the rook, the path and the attacked squares
    if (m.is_castling()) {
        const bool kingside = flags == MF_CASTLING_KING;
        return pt == KING && from == relative_square(us, E1) && to == relative_square(us, kingside ? G1 : C1)
            && castling_allowed(us == WHITE ? (kingside ? WHITE_KINGSIDE : WHITE_QUEENSIDE)
                                            : (kingside ? BLACK_KINGSIDE : BLACK_QUEENSIDE));
    }
    if (m.is_en_passant()) return pt == PAWN && to == st_->ep_square && (pawn_attacks_bb(us, from) & to_bb);
    // The capture flag tells what stands there, since undo_move puts back what a capture took. Two flags are unused
    if (flags == 0x6000 || flags == 0x7000 || m.is_capture() != (board[to] != NO_PIECE)) return false;

    if (pt != PAWN) return !m.is_promotion() && flags != MF_DOUBLE_PAWN && (attacks_bb(pt, from, pieces()) & to_bb);
    if (m.is_promotion() != (relative_rank(us, to) == RANK_8)) return false;
    if (m.is_capture()) return pawn_attacks_bb(us, from) & to_bb;
    const int up = us == WHITE ? 8 : -8;
    return flags == MF_DOUBLE_PAWN ? to == from + 2 * up && relative_rank(us, from) == RANK_2 && board[from + up] == NO_PIECE
                                   : to == from + up;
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

    // No mating material: the bare kings, or one knight or bishop beside them
    if (popcount(pieces()) <= 3 && !(pieces(PAWN) | pieces(ROOK) | pieces(QUEEN))) return true;

    // Repetitions, back to the last pawn move or capture, of positions with the same side to move. One inside the search
    // is a draw, one of a position from before it (the root included) only where that one had occurred before as well,
    // since the game does not end on a twofold
    bool seen = false;
    for (int back = 4; back <= std::min(st_->halfmove_clock, history_size - 1); back += 2) {
        const int at = history_size - 1 - back;
        if (position_history[at] != st_->key) continue;
        if (seen || at >= root_history_size_) return true;
        seen = true;
    }
    return false;
}

int Position::repeats_back() const {
    for (int back = 4; back <= std::min(st_->halfmove_clock, history_size - 1 - root_history_size_); back += 2)
        if (position_history[history_size - 1 - back] == st_->key) return back;
    return 0;
}

// Every move of a piece, no pawn's, that can be taken back, by the change it makes to a position's key with the side to
// move: 3,668 of them in 8,192 slots, each in the first free one from its key's low 13 bits on. The idea is Marcel van
// Kervinck's (2013), who hashed them in two slots a key. A byte of each key stands apart, so a search reads 8 KB
namespace {
struct ReversibleMoves {
    static constexpr uint32_t SLOTS = 8192;
    struct Entry { Key key; Square a, b; } moves[SLOTS];
    uint8_t tags[SLOTS] = {};   // 0 for a free slot

    static uint8_t tag_of(Key key) { return uint8_t(std::max<Key>(key >> 56, 1)); }

    ReversibleMoves() {
        for (int pc = WHITE_PAWN; pc < NO_PIECE; ++pc) {
            const PieceType pt = piece_type_of(Piece(pc));
            if (pt == PAWN) continue;
            for (int a = 0; a < 64; ++a)
                for (Bitboard reach = attacks_bb(pt, Square(a), 0) >> a << a; reach;) {   // each pair of squares once
                    const Square b = pop_lsb(reach);
                    const Key key = Zobrist::psq[pc][a] ^ Zobrist::psq[pc][b] ^ Zobrist::side;
                    uint32_t slot = uint32_t(key) & (SLOTS - 1);
                    while (tags[slot]) slot = (slot + 1) & (SLOTS - 1);
                    tags[slot] = tag_of(key);
                    moves[slot] = {key, Square(a), b};
                }
        }
    }

    const Entry* find(Key key) const {
        for (uint32_t slot = uint32_t(key) & (SLOTS - 1); tags[slot]; slot = (slot + 1) & (SLOTS - 1))
            if (tags[slot] == tag_of(key) && moves[slot].key == key) return &moves[slot];
        return nullptr;
    }
};
} // namespace

// An earlier position an odd number of plies back, three or more, whose key differs from this one's by one such move of a
// piece of the side to move, with nothing between the two squares: that piece can go back and repeat it
bool Position::can_repeat() const {
    static const ReversibleMoves known;
    const int limit = std::min(st_->halfmove_clock, history_size - 1);
    if (limit < 3 || position_history[history_size - 1] != st_->key) return false;   // the history holds no null move
    for (int back = 3; back <= limit; back += 2) {
        const int at = history_size - 1 - back;
        const auto* const m = known.find(st_->key ^ position_history[at]);
        if (!m) continue;
        const Square from = board[m->a] != NO_PIECE ? m->a : m->b, to = from == m->a ? m->b : m->a;
        if (board[to] != NO_PIECE || color_of_piece(board[from]) != side_to_move_ || (between_bb(from, to) & pieces())) continue;
        if (at >= root_history_size_) return true;
        for (int older = back + 2; older <= limit; older += 2)
            if (position_history[history_size - 1 - older] == position_history[at]) return true;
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

} // namespace luminex
