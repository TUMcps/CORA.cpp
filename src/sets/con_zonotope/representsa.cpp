// representsa - whether a constrained zonotope is also a set of another type
//
// The answer is exact. The converted set is not returned. Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = cz.representsa(type);
//           res = cz.representsa(type, tol);
//
// Inputs:
//           cz - constrained zonotope, not a batch
//           type - the type to compare with:
//             "emptySet"       no factor vector satisfies the constraints (a linear program)
//             "origin"         the interval enclosure of the set is the origin
//             "point"          the interval enclosure of the set is a point
//             "interval"       no constraints and the generators lie on the axes
//             "zonotope"       no constraints
//             "hyperplane"     dimension 1 and a point
//             "conZonotope"    always
//             "polytope"       always
//             "polyZonotope"   always
//             "zonoBundle"     always
//             "convexSet"      always
//             "conPolyZono"    always
//             "halfspace"      never
//             "probZonotope"   never
//             "fullspace"      never
//             "capsule"        Error::not_supported
//             "conHyperplane"  Error::not_supported
//             "ellipsoid"      Error::not_supported
//             "levelSet"       Error::not_supported
//             "parallelotope"  Error::not_supported
//             "polygon"        Error::not_supported
//           tol - what counts as zero (as for a zonotope); optional, default: the repository
//             tolerance
//
// Outputs:
//           res - whether the set is exactly such a set
//
// See also: is_full_dim, Zonotope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conZonotope/representsa_.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_set_type.h"
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The types that no set represents (halfspace, probZonotope, fullspace); nothing for the others.
std::optional<bool> aux_never(const std::string &type) {
    if (type == "halfspace" || type == "probZonotope" || type == "fullspace") {
        return false;
    }
    return std::nullopt;
}

/// Whether the set represents a type decided by its interval enclosure or its constraints.
bool aux_by_shape(const ConZonotope &self, const std::string &type, double tol) {
    if (type == "hyperplane") {
        return self.dim() == 1 && self.interval().representsa("point", tol);
    }
    // a set without constraints is the zonotope of its generators
    if (type == "zonotope") {
        return self.A().numel() == 0;
    }
    if (type == "interval") {
        return self.A().numel() == 0 &&
               Zonotope(self.c(), self.generators()).representsa(type, tol);
    }
    // conZonotope, polytope, polyZonotope, zonoBundle, convexSet and conPolyZono
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &c) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol_arg, c.dtype());
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single set, not a batch"));
    }
    if (!(type != "conHyperplane" && type != "capsule" && type != "ellipsoid" &&
          type != "levelSet" && type != "parallelotope" && type != "polygon")) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of a constrained zonotope with '" + type + "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConZonotope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, c_);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, c_.dtype(), *this);
    // 2. the types that no set represents
    const std::optional<bool> never = aux_never(type);
    // 3. the answer, if there is one
    if (never) {
        return *never;
    }
    // 4. empty: no point
    if (type == "emptySet") {
        return priv_is_empty(priv_host_con_zonotope(*this));
    }
    // 5. a point: the interval enclosure is one
    if (type == "origin" || type == "point") {
        return interval().representsa(type, tol);
    }
    // 6. the other types
    return aux_by_shape(*this, type, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
