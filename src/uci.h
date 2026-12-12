#pragma once

#include "position.h"

// =====================================================================================================================
// UCI
// =====================================================================================================================

namespace luminex {

class Position;

// UCI loop, the main entry point
void uci_loop();

// luminex nnuecheck [NETFILE]: load NETFILE (empty: the default network) and
// check that every SIMD kernel level evaluates alike. True when they do.
bool run_nnuecheck(const std::string& net_file);

// UCI command handlers
void handle_uci();
void handle_ucinewgame();
void handle_position(Position& pos, const std::string& cmd);
void handle_go(Position& pos, const std::string& cmd);
void handle_setoption(const std::string& cmd);

// Thread-safe output for use by search thread
void uci_safe_output(const std::string& msg);

} // namespace luminex
