// con_poly_zono - the constrained polynomial zonotope of an interval
//
// The zonotope of the interval has the center c = (inf + sup)/2 and one generator per side, of the
// radius max(sup - c, c - inf); none is dropped, also not a generator of radius 0. Every generator
// is a dependent generator of its own factor, as Zonotope::con_poly_zono makes it: the exponents
// are the identity, the factors are numbered 1, ..., n, and there is no constraint.
//
// Syntax:
//           ConPolyZono cPZ = I.con_poly_zono();
//
// Inputs:
//           I - an interval of dimension n, not empty; an interval matrix is Error::wrong_value
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of the interval: center c (n), dependent
//             generators diag(r) (n, n), exponents I (n, n), identifiers 1, ..., n
//
// See also: zonotope, ConPolyZono::ConPolyZono

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::con_poly_zono are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::not_supported,
                  std::string("con_poly_zono: the empty interval has no constrained polynomial "
                              "zonotope here"));
    }
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "con_poly_zono: the interval must be a vector interval, got the shape " +
                      shape_text(I.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Interval::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the zonotope of the interval with a generator per side
    const Zonotope Z = priv_box_zonotope(*this);
    // 2. its constrained polynomial zonotope
    return Z.con_poly_zono();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
