// intersect - the intersection of two constrained polynomial zonotopes
//
// Both sets are made dependent first: their independent generators become dependent generators on
// new factors (dependent). The result is the first set on the factors of both, its generators
// padded by +0 rows, with the rows of both constraints and n agreement rows G1' a1 - G2' a2 = c2 -
// c1 that pin the two points together.
//
// Syntax:
//           S = cPZ.intersect(cPZ2);
//           T = cPZ.dependent();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           cPZ2 - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           S - the intersection (Error::dimension_mismatch if the dimensions differ)
//           T - the set with its independent generators made dependent: no independent generators
//
// See also: plus, exact_plus

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::intersect are wrong.
void aux_check_inputs(const ConPolyZono &self, const ConPolyZono &S) {
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("intersect: the sets differ in dimension"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::dependent() const {
    // check inputs
    InputChecks checks;

    // 1. the numbers of generators and factors
    const int64_t p = int64_t(ids().size()), q = independent_generators().shape()[0];
    // 2. the independent generators as dependent ones on fresh factors
    const PolyZonotope P(c(), Tensor::concat({generators(), independent_generators()}, 0),
                         c().zeros_like({0, dim()}),
                         priv_block_exponents(exponents(), p, priv_identity_exponents(q), q),
                         priv_append_fresh_ids(ids(), q), detail::Verbatim{});
    // 3. the dependent form
    return {P, cons_.pad_vars(q)};
}

ConPolyZono ConPolyZono::intersect(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. both sets in dependent form
    const ConPolyZono a = dependent(), b = S.dependent();
    // 2. their numbers of factors
    const int64_t p1 = int64_t(a.ids().size()), p2 = int64_t(b.ids().size());
    // 3. the number of generators of the other set
    const int64_t h2 = b.generators().shape()[0];
    // 4. the exponents of both on the factors side by side
    const Exponents E = priv_block_exponents(a.exponents(), p1, b.exponents(), p2);
    // 5. the rows that make both sets agree
    const Tensor rows =
        Tensor::concat({a.generators(), b.generators().zeros_like() - b.generators()}, 0)
            .matrix_transpose();
    // 6. the agreement as constraints
    const PolyLevelSet agree(rows, priv_plus_zero(b.c() - a.c()), E, p1 + p2);
    // 7. the intersection: the first set with the constraints of both and the agreement
    return priv_set(a.c(), Tensor::concat({a.generators(), c().zeros_like({h2, dim()})}, 0),
                    c().zeros_like({0, dim()}), E, a.cons_.cart_prod(b.cons_).and_rows(agree));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
