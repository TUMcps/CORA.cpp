// representsa - whether the empty set is also a set of another class
//
// The empty set is a member of every class that has an empty set, and no member of the classes that
// need a point: the answer depends on the type only. Raises Error::wrong_value for an unknown type
// and Error::not_supported for "levelSet" and "polygon". The set converted to the type is not
// returned: use the conversions.
//
// Syntax:
//           b = E.representsa(type);
//           b = E.representsa(type, tol);
//
// Inputs:
//           E - the empty set
//           type - the class to compare with:
//             "capsule", "conPolyZono", "conHyperplane",    true
//             "conZonotope", "ellipsoid", "interval", "polytope",true
//             "polyZonotope", "zonoBundle", "zonotope",     true
//             "emptySet", "convexSet",                      true
//             "origin", "point", "halfspace", "hyperplane", false
//             "parallelotope", "probZonotope", "fullspace", false
//             "levelSet", "polygon",                        Error::not_supported
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - whether the empty set is such a set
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
