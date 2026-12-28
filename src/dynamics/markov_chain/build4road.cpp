// build4road - build and copy the columns along the positions of a road
//
// Syntax:
//           chain.build4road(ends, during, input, cell);
//
// Inputs:
//           chain - a Markov chain over cells of position and velocity
//           ends - the states at the end of the step (K, n)
//           during - the states over the step (L, n)
//           input - the number of the input
//           cell - a cell in the first segment of the position
//
// Outputs:
//           none - the columns of the chain are set
//
// See also: cora/dynamics/markov_chain/markov_chain.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build4road.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cstdint>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void MarkovChain::build4road(const Tensor &ends, const Tensor &during, int64_t input,
                             int64_t cell) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_road(field_, cell);
    }

    // 1. the columns of the cell from the points
    build(ends, during, input, cell);
    // 2. copied along the road
    copy_along_road(input, cell);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
