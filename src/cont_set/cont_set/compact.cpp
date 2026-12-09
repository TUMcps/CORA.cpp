// compact - a set without redundant data, in the class of the set
//
// A zonotope drops zero or aligned generators (default: the zero ones), a polytope redundant rows
// or vertices, a constrained polynomial zonotope merges monomials of equal exponents and drops
// unused factors; an interval, the empty set and the whole space are returned as they are, without
// reading the arguments. A class whose compact has methods (a zonotope, a polytope, a constrained
// polynomial zonotope) gets method and tol checked here (Error::wrong_value for an unknown method
// or a negative tol). Error::noops for a class without compact_impl: the polynomial and the
// constrained zonotope have their own PolyZonotope::compact and ConZonotope::compact.
//
// Syntax:
//           R = S.compact();
//           R = S.compact(method);
//           R = S.compact(method, tol);
//
// Inputs:
//           S - a set
//           method - which redundancy is removed; a variant of the class (optional, default: the
//             class's own, see its compact)
//           tol - what counts as zero or parallel, nonnegative; optional, default: the repository
//             tolerance
//
// Outputs:
//           R - the same set without redundant parts, in the class of S
//
// See also: Zonotope::compact, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/compact.m
// CORA: contSet/@contSet/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::compact are wrong.
void aux_check_inputs(const std::optional<std::vector<std::string>> &compact_methods_impl,
                      const Tol &tol, const std::optional<std::string> &method) {
    if (const auto &methods = compact_methods_impl) {
        check_tol(tol, "compact"); // the check of tol
        const bool known =
            !method || std::find(methods->begin(), methods->end(), *method) != methods->end();
        if (!(known)) {
            CORA_FAIL(Error::wrong_value,
                      "compact: the method '" + *method + "' is not one of the class's");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Set ContSet::compact(const std::optional<std::string> &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(compact_methods_impl(), tol, method);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return compact_impl(method, tol);
}

std::optional<std::vector<std::string>> ContSet::compact_methods_impl() const {
    // 1. no methods
    return std::nullopt;
}

Set ContSet::compact_impl(const std::optional<std::string> &, Tol) const {
    // 1. not implemented
    priv_noops("compact", *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
