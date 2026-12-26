// Luminex, a UCI chess engine. Copyright (C) 2025-2026 Cheng Chang. Free software under the GNU General Public License
// v3.0, whose text is in LICENSE. NOTICE names the code and the data that Luminex derives from, and their copyrights.
//
// luminex.h holds the engine's name and version, and every header in one: a source file that includes it sees every
// declaration, each part after the ones it needs. The network's SIMD kernels are apart, in nnue_kernels.h: they
// are compiled once per instruction-set level, so they include none of this. CMake reads the version,
// ENGINE_VERSION, from the end.
#pragma once

#include "types.h"
#include "bitboard.h"
#include "position.h"
#include "movegen.h"
#include "largepages.h"
#include "tt.h"
#include "evaluate.h"
#include "nnue.h"
#include "search.h"
#include "params.h"
#include "thread.h"
#include "uci.h"

// =====================================================================================================================
// The engine
// =====================================================================================================================

namespace luminex {

// Engine info
constexpr const char* ENGINE_NAME = "Luminex";
constexpr const char* ENGINE_AUTHOR = "changcheng967";
constexpr const char* ENGINE_VERSION = "6.7.0";

void init();

// Perft testing (for debugging)
uint64_t perft(Position& pos, Depth depth);

} // namespace luminex
