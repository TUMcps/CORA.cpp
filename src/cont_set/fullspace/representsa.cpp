// representsa - whether the whole space is also a set of another class
//
// The whole space is an interval (with infinite bounds), a convex set and a whole space. R^0 is a
// member of every class but "origin", "point" and "parallelotope". Raises Error::wrong_value for an
// unknown type and Error::not_supported for "levelSet" and "polygon" (n >= 1). The set converted to
// the type is not returned: use the conversions.
//
// Syntax:
//           b = F.representsa(type);
//           b = F.representsa(type, tol);
//
// Inputs:
//           F - the whole space of dimension n
//           type - the class to compare with, one of:
//             "interval", "convexSet", "fullspace"                    true
//             "capsule", "conPolyZono", "conHyperplane",              false (n >= 1)
//             "conZonotope", "ellipsoid", "halfspace",                false (n >= 1)
//             "hyperplane", "origin", "parallelotope",                false (n >= 1)
//             "point", "polytope", "polyZonotope",                    false (n >= 1)
//             "probZonotope", "zonoBundle", "zonotope", "emptySet"    false (n >= 1)
//             "levelSet", "polygon"                                   Error::not_supported (n >= 1)
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - whether the whole space is such a set
//
// See also: EmptySet::representsa, Interval::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/representsa_.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include "cont_set/cont_set/private/priv_set_type.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::representsa are wrong.
void aux_check_inputs(const std::string &type, int64_t n, const Tol &tol) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    if (!(n == 0 || !priv_type_in(type, {"levelSet", "polygon"}))) {
        CORA_FAIL(Error::not_supported, "representsa: the comparison of the whole space to '" +
                                            type + "' is not supported");
    }
    check_tol(tol, "representsa");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Fullspace::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, n_, tol);
    }

    // 1. R^0
    if (n_ == 0) {
        return !priv_type_in(type, {"origin", "point", "parallelotope"});
    }
    // 2. the types of the whole space
    return priv_type_in(type, {"interval", "convexSet", "fullspace"});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
