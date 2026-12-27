// cart_prod - the Cartesian product of a polynomial zonotope with another set
//
// The centers stack, the dependent generators get zero columns for the new coordinates, and the
// generators of the zonotope become independent generators, on the block diagonal below those of
// the polynomial zonotope. The factors and exponents stay. Of a polynomial zonotope pZ2 both blocks
// stand on the diagonal, and its factors get new identifiers, as the sets are independent.
//
// Syntax:
//           S = pZ.cart_prod(Z);
//           S = pZ.cart_prod(pZ2);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           Z - a zonotope of dimension n2, not a batch
//           pZ2 - a polynomial zonotope of dimension n2
//
// Outputs:
//           S - the product, exact, of dimension n + n2: center (n + n2), dependent generators (h,
//             n + n2) with the exponents of pZ, independent generators (q + q2, n + n2) for the q
//             of pZ and the q2 of Z
//
// Guarantee: exact
//
// See also: plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::cart_prod are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the zonotope must be a single set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::cart_prod(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;

    // 1. the factors of S get new identifiers
    std::vector<int64_t> id = id_;
    std::ranges::copy(fresh_ids(int64_t(S.id_.size())), std::back_inserter(id));
    // 2. the blocks side by side
    return {Tensor::concat({c_, S.c_}, -1),
            diagonal_blocks(G_, S.G_),
            diagonal_blocks(GI_, S.GI_),
            priv_block_exponents(E_, int64_t(id_.size()), S.E_, int64_t(S.id_.size())),
            std::move(id),
            detail::Normalized{}};
}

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
