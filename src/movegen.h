#pragma once

#include "position.h"

// =====================================================================================================================
// Move generation
// =====================================================================================================================

namespace luminex {

// A generated move and the score move ordering gives it. `place`, which generate() writes, is the type of the piece that
// moves times 64 plus the square it enters, the move's place in every table of six types by 64 squares
struct ScoredMove {
    Move move;
    uint16_t place;
    Value value;
};

// Room for N scored moves, left uninitialised: a ScoredMove array would zero
// 4 KB at MAX_MOVES on every node that generates moves. The generator leaves
// each score unset, so a list must be scored over all its entries before any
// score is read, or uninitialised memory is read and nothing reports it.
// Nothing reads past the end of a list, but the generator may write up to four
// entries there, which MAX_MOVES has room for. An unsigned char array creates
// implicit-lifetime objects such as ScoredMove as they are written.
template <int N>
struct MoveStorage {
    alignas(ScoredMove) unsigned char raw[N * sizeof(ScoredMove)];
    ScoredMove* data() { return reinterpret_cast<ScoredMove*>(raw); }
};

class Position;

template<MoveSet T>
ScoredMove* generate(const Position& pos, ScoredMove* moveList);

inline ScoredMove* generate_legals(const Position& pos, ScoredMove* moveList) {
    return generate<MOVES_LEGAL>(pos, moveList);
}

// Move ordering values (indexed by PieceType: PAWN=0, KNIGHT=1, ...)
inline Value mvv_lva(PieceType victim, PieceType attacker) {
    constexpr Value victim_score[7] = {100, 200, 300, 400, 500, 600, 0};
    constexpr Value attacker_score[7] = {6, 5, 4, 3, 2, 1, 0};
    return victim_score[victim] * 8 + attacker_score[attacker];
}

} // namespace luminex
