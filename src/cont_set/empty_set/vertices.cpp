// vertices - the vertices of the empty set
//
// Syntax:
//           V = E.vertices();
//
// Inputs:
//           E - the empty set
//
// Outputs:
//           V - no vertex: a tensor (0, n)
//
// See also: ContSet::vertices, Interval::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor EmptySet::vertices_impl() const {
    // 1. no vertex: a tensor (0, n)
    return Tensor::from_data(std::vector<double>{}, {0, n_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
