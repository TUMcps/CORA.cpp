// priv_floor_line - the line of floor over a range
//
// The line encloses floor: floor is monotone, so its values lie between those at the ends, which
// are integers: every operation is exact below 2^52.
//
// Syntax:
//           PrivLine line = priv_floor_line(l, u);
//
// Inputs:
//           l - the lower bounds of the neurons (n)
//           u - the upper bounds (n)
//
// Outputs:
//           line - floor(x) in slope x + offset +- radius for x in [l, u]
//
// See also: priv_layers.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORALean: NN/Layers/Theorems/FloorRelaxationEncloses.lean (floorRelaxation_encloses)
// CORA.cpp: coracpp/neuralNetwork/floor_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_layers.h"

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

PrivLine priv_floor_line(const Tensor &l, const Tensor &u) {
    // 1. slope 0 between floor(l) and floor(u) (exact: integers and their halves)
    const Tensor lo = l.floor(), hi = u.floor();
    return {l.zeros_like(), (lo + hi) * 0.5, (hi - lo) * 0.5};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
