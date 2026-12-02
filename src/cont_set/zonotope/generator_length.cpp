// generator_length - the Euclidean length of every generator
//
// Syntax:
//           len = Z.generator_length();
//
// Inputs:
//           -
//
// Outputs:
//           len - a row (..., 1, m): the 2-norm of each column of the generators
//
// See also: compact, reduce

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/generatorLength.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::generator_length() const {
    // check inputs
    InputChecks checks;

    // 1. a row (..., 1, m): one length per generator
    return G_.vector_norm(Tensor::Norm::two, -1).expand_dims(-2);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
