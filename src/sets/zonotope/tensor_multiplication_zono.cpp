// tensor_multiplication_zono - the image of a zonotope under a tensor zonotope, as a zonotope
//
// Syntax:
//           R = Z.tensor_multiplication_zono(M_center, M_generators, list);
//
// Inputs:
//           Z - a zonotope of dimension n, centered at the origin
//           M_center - the center of the tensor zonotope (n, n, n, n)
//           M_generators - the generators of the tensor zonotope, each (n, n, n, n)
//           list - the lists perm, comb and map, as in tensor_multiplication
//
// Outputs:
//           R - the Minkowski sum of tensor_multiplication for the center and for every generator
//
// See also: tensor_multiplication

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/tensorMultiplication_zono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::tensor_multiplication_zono are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &M_center,
                      const Zonotope::TensorLists &list, const std::vector<Tensor> &M_generators) {
    priv_check_tensor_multiplication(self, M_center, list);
    for (const Tensor &M : M_generators) {
        priv_check_tensor_multiplication(self, M, list);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::tensor_multiplication_zono(const Tensor &M_center,
                                              const std::vector<Tensor> &M_generators,
                                              const TensorLists &list) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M_center, list, M_generators);
    }

    // 1. product with the center matrix
    Zonotope result = priv_tensor_multiplication(*this, M_center, list);
    // 2. plus the product with each generator matrix
    for (const Tensor &M : M_generators) {
        result = result.plus(priv_tensor_multiplication(*this, M, list));
    }
    // 3. zonotope
    return priv_untied(result, has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
