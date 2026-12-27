#pragma once

#include "position.h"

// =====================================================================================================================
// The evaluation
// =====================================================================================================================

namespace luminex {

// What a position is worth to the side to move: a known endgame by its rule, every other position by the network, or
// by a count of the men where there is none (UseNNUE off, or no network loaded)
Value evaluate(const Position& pos);

// Endgames the material settles. A bare king on one side: mating material against it is a known win
// (VALUE_KNOWN_WIN plus a gradient toward the mate), K+P vs K comes from the exact bitbase, wrong-bishop rook
// pawns with the king in the corner and no mating material are draws. A queen against one rook, bishop or
// knight gets the same gradient at the net's level. Sets value (side-to-move relative) and returns true
// there, false everywhere else. evaluate() returns this value first, and the search takes it as it is: no
// 50-move damping, no correction.
bool known_endgame(const Position& pos, Value& value);

} // namespace luminex
