// representsa - whether a set is exactly a set of another kind
//
// The class answers for the kinds it knows ("emptySet", "origin", "point", "interval", "zonotope",
// "polytope", ...); a kind it does not know is its error. Error::noops for a class without it.
//
// Syntax:
//           res = S.representsa(type);
//           res = S.representsa(type, tol);
//
// Inputs:
//           S - a set
//           type - the kind: any string, the classes list theirs
//           tol - the tolerance; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - true if S is a set of the kind up to tol
//
// See also: Zonotope::representsa, Polytope::representsa

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/cont_set/private/priv_noops.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ContSet::representsa(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return representsa_impl(type, tol);
}

bool ContSet::representsa_impl(const std::string &, Tol) const { priv_noops("representsa", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
