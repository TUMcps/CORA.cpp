// cart_prod - the Cartesian product of two constrained polynomial zonotopes
//
// Each set keeps its factors and its constraint, on blocks: the centers stack, the generator rows
// are block diagonal with +0 elsewhere, the exponents and the constraints stand side by side. The
// identifiers are 1, ..., p for the p factors of both sets.
//
// Syntax:
//           S = cPZ.cart_prod(cPZ2);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n > 0
//           cPZ2 - a constrained polynomial zonotope of dimension n2 > 0 (Error::wrong_value for
//             dimension 0)
//
// Outputs:
//           S - the product, exact, of dimension n + n2
//
// Guarantee: exact
//
// See also: plus

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/cartProd_.m
// CORA: contSet/@conPolyZono/private/priv_updateConstraints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "global/blocks.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::cart_prod are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(self.dim() > 0 && S.dim() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("a set of no dimension has no product"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::cart_prod(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the number of factors of each set
    const int64_t p1 = int64_t(ids().size()), p2 = int64_t(S.ids().size());
    // 2. the product: the blocks side by side, the constraints of both
    return priv_set(Tensor::concat({c(), S.c()}, 0), diagonal_blocks(generators(), S.generators()),
                    diagonal_blocks(independent_generators(), S.independent_generators()),
                    priv_block_exponents(exponents(), p1, S.exponents(), p2),
                    cons_.cart_prod(S.cons_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
