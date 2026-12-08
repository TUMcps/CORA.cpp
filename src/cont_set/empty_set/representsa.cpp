// representsa - whether the empty set is also a set of another type, as emptySet.representsa_
//
// False for "origin", "point", "halfspace", "hyperplane", "parallelotope", "probZonotope" and
// "fullspace". "levelSet" (not supported by CORA either) and "polygon" (CORA's switch has no
// case) are Error::not_supported. The converted set (CORA's second output) is not returned: use
// the conversions.
//
// Syntax:
//           bool res = E.representsa(type);
//           bool res = E.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type ("origin", "point", "emptySet", "capsule", ...)
//           tol - checked and relaxes nothing; default: the repository tolerance
//
// Outputs:
//           res - true for every type that has an empty member, and for "convexSet"
//
// See also: Fullspace::representsa, Interval::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/representsa_.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include "cont_set/cont_set/private/priv_set_type.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    if (!(!priv_type_in(type, {"levelSet", "polygon"}))) {
        CORA_FAIL(Error::not_supported, "representsa: the comparison of the empty set to '" + type +
                                            "' is not supported");
    }
    check_tol(tol, "representsa");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool EmptySet::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol);
    }

    // 1. empty types
    return !priv_type_in(type, {"origin", "point", "halfspace", "hyperplane", "parallelotope",
                                "probZonotope", "fullspace"});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
