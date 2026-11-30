#pragma once

#include "position.h"

// =====================================================================================================================
// Move generation
// =====================================================================================================================

namespace luminex {

// A generated move and the score move ordering gives it
struct ScoredMove {
    Move move;
    Value value;
};

// Room for N scored moves, left uninitialised. A ScoredMove array zeroes
// every move first (Move() writes 0), 4 KB at MAX_MOVES, on each node that
// generates moves. The generator writes each entry's move and leaves its
// score unset, so a list must be scored over all of its entries before any
// score is read: a scoring loop with an early exit, or a list picked before
// it is scored, would read uninitialised memory, and nothing would report
// it. Nothing reads past the entries written. An unsigned char array
// creates objects of implicit-lifetime types such as ScoredMove as they are
// written.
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
