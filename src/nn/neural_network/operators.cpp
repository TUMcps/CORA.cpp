// operators - the stream operator of a neural network: its block
//
// Syntax:
//           out << nn;
//
// Inputs:
//           nn - a neural network
//
// Outputs:
//           out - the stream, with the block that display gives (plain off a terminal)
//
// See also: display, cora/global/display.h

// CORA.cpp only: the operator prints what display gives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/nn/neural_network/neural_network.h"

#include <ostream>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

/// Writes the block of the network to the stream, plain off a terminal.
std::ostream &operator<<(std::ostream &out, const NeuralNetwork &nn) {
    write_display(out, nn.record());
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
