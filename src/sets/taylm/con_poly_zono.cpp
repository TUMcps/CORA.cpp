// con_poly_zono - the constrained polynomial zonotope of a list of Taylor models
//
// The polynomial zonotope of the models (poly_zonotope) without a constraint: model i is
// coordinate i, the variables are the factors 1, ..., k, the remainders are independent
// generators. The set is the set of the models: exact.
//
// Syntax:
//           cPZ = Taylm::con_poly_zono(T);
//
// Inputs:
//           T - the Taylor models of the n coordinates, a list (Error::wrong_value if empty)
//
// Outputs:
//           cPZ - the constrained polynomial zonotope of dimension n, without constraints
//
// Guarantee: exact
//
// See also: poly_zonotope, ConPolyZono

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the list of Taylm::con_poly_zono is empty.
void aux_check_inputs(const std::vector<Taylm> &T) {
    if (!(!T.empty())) {
        CORA_FAIL(Error::wrong_value, "the list of Taylor models must not be empty");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Taylm::con_poly_zono(const std::vector<Taylm> &T) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(T);
    }

    // 1. the polynomial zonotope of the models, without a constraint
    return ConPolyZono(poly_zonotope(T));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
