// build4road_reach - build_reach and copy the columns along the positions of a road
//
// Syntax:
//           chain.build4road_reach(R, input, cell);
//           chain.build4road_reach(R, input, cell, weights);
//
// Inputs:
//           chain - a Markov chain over cells of position and velocity
//           R - the reachable sets of the cell, one result per branch
//           input - the number of the input
//           cell - a cell in the first segment of the position
//           weights - the shares of the branches; optional, default: by volume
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
// CORA: discrDynamics/@markovchain/build4road_reach.m
// CORA: discrDynamics/@markovchain/private/priv_transitionFraction.m
// CORA: discrDynamics/@markovchain/private/priv_roadTransitionCopying.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/settings.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void MarkovChain::build4road_reach(const std::vector<ReachSet<>> &R, int64_t input, int64_t cell,
                                   const std::optional<std::vector<double>> &weights) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_road(field_, cell);
    }

    // 1. the columns of the cell from the reachable sets
    build_reach(R, input, cell, weights);
    // 2. copied along the road
    copy_along_road(input, cell);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
