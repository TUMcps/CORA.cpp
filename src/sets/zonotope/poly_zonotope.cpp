// poly_zonotope - the polynomial zonotope of a zonotope
//
// Every generator of the zonotope becomes a dependent generator of its own factor: the exponent
// matrix is the identity and the factors have the identifiers of the generators, new ones
// (fresh_ids) for a zonotope without. The set has no independent generators.
//
// Syntax:
//           PolyZonotope pZ = Z.poly_zonotope();
//
// Inputs:
//           Z - a zonotope of dimension n, with h generators
//
// Outputs:
//           pZ - the polynomial zonotope of Z: center c (n), dependent generators G (h, n),
//             exponents I (h, h) and the h identifiers of Z, else new ones; no independent
//             generators
//
// See also: PolyZonotope::PolyZonotope, interval

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       07-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The exponent matrix I of h generators over h factors.
Exponents aux_identity(int64_t h) {
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
    }
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::poly_zonotope are wrong.
void aux_check_inputs(const Zonotope &Z) {
    // a matrix zonotope is one set, its vectors are checked in turn
    if (!(Z.elem_rank() == 2 || Z.tensor_elements() || Z.center().ndim() == 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("a zonotope converts one at a time, not as a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope Zonotope::poly_zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. tensors and matrices: the set of the vectors, with their shape
    if (tensor_elements() || elem_rank_ == 2) {
        const Shape shape = tensor_elements() ? tensor_shape() : elem_shape();
        return with_tensor_shape(with_tensor_shape(*this, Shape{shape.numel()}).poly_zonotope(),
                                 shape);
    }

    // 2. number of generators
    const int64_t h = nr_generators();
    // 3. no independent generators
    const Tensor GI = center().zeros_like({0, dim()});
    // 4. the generators are dependent, each on the factor of its identifier, else a new one
    return PolyZonotope(center(), generators(), GI, aux_identity(h),
                        has_ids() ? ids() : PolyZonotope::fresh_ids(h));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
