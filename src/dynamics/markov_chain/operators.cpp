// operators - the stream operator of Markov chains: its block
//
// Syntax:
//           out << chain;
//
// Inputs:
//           chain - a Markov chain
//
// Outputs:
//           out - the stream, with the block that display gives (plain off a terminal)
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operator prints what display gives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/display.h"

#include <ostream>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the chain to the stream, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const MarkovChain &chain) {
    write_display(out, chain.record());
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
