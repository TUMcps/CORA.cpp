// representsa - whether a probabilistic zonotope is of another class
//
// A probabilistic zonotope is a family of Gaussian laws, not a set: it is a "probZonotope" and
// never an empty set, a hyperplane or the full space (a constructed one has a dimension n >= 1 and
// a zonotope of means). The other classes of sets are refused, as in CORA.
//
// Syntax:
//           res = P.representsa(type);
//           res = P.representsa(type, tol);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           type - the class to compare with:
//             "probZonotope"   always
//             "emptySet"       never
//             "hyperplane"     never
//             "fullspace"      never
//             any other class of sets: refused (Error::not_supported)
//           tol - unused, as no answer depends on it; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the probabilistic zonotope is of the class
//
// See also: Zonotope::representsa

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@probZonotope/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "sets/cont_set/private/priv_set_type.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless type is a class of sets that a probabilistic zonotope is compared with, and tol a
/// tolerance.
void aux_check_inputs(const std::string &type, const Tol &tol) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is no class of sets");
    }
    check_tol(tol);
    if (!(priv_type_in(type, {"probZonotope", "emptySet", "hyperplane", "fullspace"}))) {
        CORA_FAIL(Error::not_supported, "the comparison of a probabilistic zonotope with '" + type +
                                            "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ProbZonotope::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol);
    }

    // 1. result: only its own class
    return type == "probZonotope";
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
