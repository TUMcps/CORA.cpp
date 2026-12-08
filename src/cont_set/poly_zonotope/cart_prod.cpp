// cart_prod - the Cartesian product of a polynomial zonotope with a zonotope, as CORA's cartProd_
//
// The centers stack, the dependent generators get zero rows below, and the generators of the
// zonotope are independent, on the block diagonal of the independent generators.
//
// Syntax:
//           S = pZ.cart_prod(Z);
//
// Inputs:
//           Z - a zonotope or a box of any dimension
//
// Outputs:
//           S - the product, of the dimension n + dim(Z)
//
// See also: plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::cart_prod are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("cart_prod: the zonotope must be a single set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::cart_prod(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z);
    }

    // 1. dimensions and generator counts
    const int64_t n = dim(), n2 = Z.dim(), q = GI_.shape()[0], q2 = Z.nr_generators();
    // 2. zeros after the dependent generators; the independent ones on the block diagonal
    const Tensor G = Tensor::concat({G_, G_.zeros_like({G_.shape()[0], n2})}, -1);
    // 3. independent generators of this set
    const Tensor top = Tensor::concat({GI_, GI_.zeros_like({q, n2})}, -1);
    // 4. independent generators of the other set
    const Tensor bottom = Tensor::concat({GI_.zeros_like({q2, n}), Z.generators()}, -1);
    // 5. the product
    return {Tensor::concat({c_, Z.center()}, -1),
            G,
            Tensor::concat({top, bottom}, -2),
            E_,
            id_,
            detail::Normalized{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
