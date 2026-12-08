// con_poly_zono - the constrained polynomial zonotope of a zonotope
//
// Every generator of the zonotope becomes a dependent generator of its own factor: the exponents
// are the identity and the factors are numbered 1, ..., h. The set has no independent generators
// and no constraint.
//
// Syntax:
//           ConPolyZono cPZ = Z.con_poly_zono();
//
// Inputs:
//           Z - a zonotope of dimension n, with h generators, not a batch
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of Z: center c (n), dependent generators
//             G (h, n), exponents I (h, h), identifiers 1, ..., h, no independent generators
//             (0, n) and no constraint row
//
// See also: poly_zonotope, ConPolyZono::ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::con_poly_zono are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("con_poly_zono: a constrained polynomial zonotope is a single set, "
                              "not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Zonotope::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. every generator on a factor of its own: the identity exponents
    const Exponents E = priv_identity_exponents(nr_generators());
    // 2. no constraint on the factors
    const PolyLevelSet none = PolyLevelSet::none(center(), nr_generators());
    // 3. the set, without independent generators
    return priv_set(center(), generators(), center().zeros_like({0, dim()}), E, none);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
