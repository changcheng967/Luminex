#pragma once

#include "position.h"

// =====================================================================================================================
// NNUE
// =====================================================================================================================

// Optional NNUE evaluation for Luminex.
// Toggleable at runtime via the UCI option "UseNNUE" (on by default). When it is
// off, or when no net is loaded, the engine falls back to the pure HCE eval, so
// NNUE is fully optional and non-destructive. Net files: the formats load()
// reads (LNN1, LNI8, LNB8, LNR8, LNT8: nnue.cpp), written by Luminex-NNUE's
// trainer.
#include <string>
#include <vector>

namespace luminex::nnue {

// The cap on L1 width (NNUE_L1_MAX) and the kernels' interface are in
// nnue_kernels.h.

// Network shipped with each release, by its real name: CMake reads it from the
// file name of the network .github/scripts/ci.sh pins (pin_url), so the default
// NNUEFile follows every net swap. Release binaries carry the network inside
// them (CMake LUMINEX_EMBED_PINNED); a build without it loads the file of this
// name from the working directory or next to the engine binary.
#ifndef LUMINEX_DEFAULT_NET
#error "LUMINEX_DEFAULT_NET comes from CMake: the pinned network's file name in .github/scripts/ci.sh (pin_url)"
#endif
inline constexpr const char* DEFAULT_NET = LUMINEX_DEFAULT_NET;

// Load a .nnue file. Returns true on success. A file that does not load (missing,
// malformed, or short at any point) changes nothing: the net in use, if any,
// stays loaded.
bool load(const std::string& path);

// Load the network built into the binary, under the same rules as load().
// False when the build carries none.
bool load_embedded();

// Whether the binary carries a built-in network.
bool has_embedded();

// The last load's report ("info string NNUE evaluation using ...", then any
// warning of that load), once: empty when it was taken or no net is loaded.
// The UCI layer prints it at the next command that uses the net (go, eval,
// ...). A load happens at setoption or isready, where a UCI client reads
// any line but readyok as unexpected output (python-chess, and so
// lichess-bot, warns on each).
std::string take_report();

// True iff a net is loaded AND the user enabled UseNNUE. evaluate() checks this.
bool enabled();

// Set the UseNNUE flag (wired from the UCI option handler).
void set_enabled(bool on);

// The NNUE eval for the position, in engine eval units (centipawns).
// Reads the incremental accumulator (must be current — see refresh/update).
// Only valid when enabled() is true.
Value evaluate(const Position& pos);

// Whether a net is currently loaded (independent of the enabled flag).
bool loaded();

// Runtime L1 width of the loaded net (0 if none loaded).
int l1();

// Print profiling counters (evals/updates/refreshes + time each) to stderr.
void print_stats();

// gen768t (LNT8) debugging, for the relrows and lanes UCI commands. relation_rows: the position's relation and
// pawn-pair rows for White's and Black's perspective, sorted, one "relrows <side> <n> <rows...>" line each
// (ppm: pawn pairs in contact 0, all 1; needs no network). lane_dump: the lanes the forward pass reads, per
// perspective ("lanes <side> <L1 values>", the relation term included below T, then "rel <side> <T values>"),
// brought current first.
std::string relation_rows(const Position& pos, int ppm);
std::string lane_dump(const Position& pos);

// ---- incremental accumulator hooks (no-ops when !loaded(); cheap branch otherwise) ----
// Full rebuild of the CURRENT state's accumulator from the board. Call from Position::set.
void refresh(Position& pos);

// Record the move for the current (child) state's accumulator. Nothing is
// computed here: evaluate() applies the moves recorded since the nearest
// computed ply when it needs this one (lazy updates).
//   m        : the move
//   moved    : the Piece that moved (read from board[from] before mutation)
//   captured : captured PieceType (PT_NONE if none) = st->captured_piece
// Call from do_move AFTER board mutation + st_ advance.
void update(Position& pos, Move m, Piece moved, PieceType captured);

// Null move: the board is unchanged, so the child's lanes are the parent's;
// recorded here, copied when an evaluation needs them.
// Call from do_null_move AFTER st_ advance.
void copy_for_null(Position& pos);

// ---- SIMD kernel levels ----
// Whether the binary picks its kernels at run time (the universal x86-64
// build, CMake LUMINEX_DISPATCH). Only then do the levels below offer a choice.
bool simd_dispatch();

// The kernels' instruction-set level in use: avx512vnni, avx512, avxvnni,
// avx2 or base on x86-64; dotprod or base on ARM.
const char* simd_level();

// The levels this build carries, best first (the values of the SimdLevel
// option after auto).
std::vector<std::string> simd_levels();

// The SimdLevel option: "auto" for the best level the CPU supports, or a
// level's name, which gives the best supported level at or below it. Returns
// what to report: the level now in use, and why if it is not the one asked for.
std::string set_simd_level(const std::string& request);

// nnuecheck: the evaluations of a fixed set of games under every level the
// CPU supports, which must agree exactly, and their digest for comparing
// builds. Fills report (lines, the last "nnuecheck ok" or "nnuecheck FAILED:
// ..."); false on a difference or without an int8 network.
bool check_simd(std::string& report);

} // namespace luminex::nnue
