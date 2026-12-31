// generator_length - the Euclidean length of every generator
//
// Syntax:
//           len = Z.generator_length();
//
// Inputs:
//           Z - a zonotope with generators G (..., h, n)
//
// Outputs:
//           len - the 2-norm of each generator, as a row (..., 1, h)
//
// See also: compact, reduce

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/generatorLength.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::generator_length() const {
    // check inputs
    InputChecks checks;

    // 1. a matrix zonotope by the entries of its matrices
    if (elem_rank_ == 2) {
        return stacked().generator_length();
    }
    // 2. a row (..., 1, m): one length per generator
    return G_.vector_norm(Tensor::Norm::two, -1).expand_dims(-2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
