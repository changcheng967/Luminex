#pragma once

#include <string>

// =====================================================================================================================
// UCI
// =====================================================================================================================

namespace luminex {

// UCI loop, the main entry point
void uci_loop();

// luminex nnuecheck [NETFILE]: load NETFILE (empty: the default network) and
// check that every SIMD kernel level evaluates alike. True when it loads and
// they do.
bool run_nnuecheck(const std::string& net_file);

// Prints msg whole, whichever thread sends it
void safe_output(const std::string& msg);

} // namespace luminex
