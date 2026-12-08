// con_poly_zono - the constrained polynomial zonotope of a constrained zonotope
//
// Every generator of the constrained zonotope becomes a dependent generator of its own factor: the
// exponents are the identity and the factors are numbered 1, ..., h. The rows A x = b of the
// constraint are on the identity monomials. The set has no independent generators.
//
// Syntax:
//           ConPolyZono cPZ = cz.con_poly_zono();
//
// Inputs:
//           cz - a constrained zonotope of dimension n, with h generators and p constraints, not a
//             batch
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of cz: center c (n), dependent generators
//             G (h, n), exponents I (h, h), identifiers 1, ..., h, no independent generators
//             (0, n), and the constraint A x = b with A (p, h), b (p) on the monomials of degree 1
//
// See also: zonotope, ConPolyZono::ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::con_poly_zono are wrong.
void aux_check_inputs(const ConZonotope &cz) {
    if (!(cz.c().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("con_poly_zono: a constrained polynomial zonotope is a single set, "
                              "not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConZonotope::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. every generator on a factor of its own: the identity exponents
    const int64_t h = generators().shape()[0];
    const Exponents E = priv_identity_exponents(h);
    // 2. the rows A x = b on the monomials of degree 1 (b + 0: a zero is +0)
    const PolyLevelSet rows(A(), priv_plus_zero(b()), E, h);
    // 3. the set, without independent generators
    return priv_set(c(), generators(), c().zeros_like({0, dim()}), E, rows);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
