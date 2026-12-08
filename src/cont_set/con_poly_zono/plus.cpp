// plus - the Minkowski sum of a constrained polynomial zonotope, as CORA's plus
//
// With a constrained polynomial zonotope the centers add and both sets keep their factors, side by
// side: the generators and the constraints join on blocks (CORALean's plus), the identifiers are
// 1..p as CORA sets them. A zonotope or a point joins the independent part (CORA's plus).
//
// Syntax:
//           S = cPZ.plus(S2);
//           S = cPZ + Z;
//           S = cPZ + v;
//
// Inputs:
//           S2 - a set of the same dimension, or a point v (n)
//
// Outputs:
//           S - the sum
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_same_dim are wrong.
void aux_check_inputs(int64_t n, int64_t m) {
    if (!(n == m)) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the sets differ in dimension, " +
                                                 std::to_string(n) + " and " + std::to_string(m));
    }
}

/// The dimensions agree, else Error::dimension_mismatch.
void aux_same_dim(int64_t n, int64_t m) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n, m);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::plus are wrong.
void aux_check_inputs(const ConPolyZono &self, const Tensor &v) {
    if (!(v.ndim() == 1 && v.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the point needs " + std::to_string(self.dim()) +
                                                 " entries, got the shape " +
                                                 shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::plus(const ConPolyZono &S) const {
    // check inputs
    InputChecks checks;

    // 1. the dimensions must match
    aux_same_dim(dim(), S.dim());
    // 2. the number of factors of each set
    const int64_t p1 = int64_t(ids().size()), p2 = int64_t(S.ids().size());
    // 3. the sum: the centers add, the generators and constraints side by side
    return priv_set(c() + S.c(), Tensor::concat({generators(), S.generators()}, 0),
                    Tensor::concat({independent_generators(), S.independent_generators()}, 0),
                    priv_block_exponents(exponents(), p1, S.exponents(), p2),
                    cons_.cart_prod(S.cons_));
}

ConPolyZono ConPolyZono::plus(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;

    // 1. the dimensions must match
    aux_same_dim(dim(), Z.dim());
    // 2. the zonotope joins the independent generators
    const PolyZonotope P(c() + Z.center(), generators(),
                         Tensor::concat({independent_generators(), Z.generators()}, 0), exponents(),
                         ids(), detail::Verbatim{});
    // 3. the sum, the constraints stay
    return {P, cons_};
}

ConPolyZono ConPolyZono::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. a point moves the center
    return {PolyZonotope(c() + v, generators(), independent_generators(), exponents(), ids(),
                         detail::Verbatim{}),
            cons_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
