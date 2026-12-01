// representsa - whether a constrained zonotope is also a set of another type
//
// "emptySet": no factor vector satisfies the constraints (a linear program); "origin", "point":
// the box around the set is that; "interval": no constraints and a box; "zonotope": no
// constraints; "hyperplane": a point in one dimension (CORA says true for every set of one
// dimension, docs/cora-differences.md); "conZonotope", "polytope", "polyZonotope", "zonoBundle",
// "convexSet", "conPolyZono": true; "halfspace", "probZonotope", "fullspace": false.
// "conHyperplane", "capsule", "ellipsoid", "levelSet" and "parallelotope" are
// Error::not_supported, as in CORA, and so is "polygon", for which CORA has no case. The
// converted set (CORA's second output) is not returned. Not a batch.
//
// Syntax:
//           bool res = cz.representsa(type);   bool res = cz.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type ("origin", "point", "interval", "zonotope", ...)
//           tol - what counts as zero (as for a zonotope); default: the repository tolerance
//
// Outputs:
//           res - whether the set is exactly such a set
//
// See also: is_full_dim, Zonotope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@conZonotope/representsa_.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/cont_set/private/priv_set_type.h"
#include "cora/global/tensor/tolerance.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &c) {
    if (!(priv_is_set_type(type)))
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    check_tol(tol_arg, c.dtype(), "representsa");
    if (!(c.ndim() == 1))
        CORA_FAIL(Error::not_supported,
                  std::string("representsa: it supports a single set, not a batch"));
    if (!(type != "conHyperplane" && type != "capsule" && type != "ellipsoid" &&
          type != "levelSet" && type != "parallelotope" && type != "polygon"))
        CORA_FAIL(Error::not_supported,
                  "representsa: the comparison of a constrained zonotope with '" + type +
                      "' is not supported");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConZonotope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(type, tol_arg, c_);

    const double tol = resolve_tol(tol_arg, c_.dtype());

    if (type == "halfspace" || type == "probZonotope" || type == "fullspace") return false;
    if (type == "emptySet") return priv_is_empty(priv_host_con_zonotope(*this));
    if (type == "origin" || type == "point") return interval().representsa(type, tol);
    if (type == "hyperplane") return dim() == 1 && interval().representsa("point", tol);
    // a set without constraints is the zonotope of its generators
    if (type == "zonotope") return A().numel() == 0;
    if (type == "interval") return A().numel() == 0 && Zonotope(c_, G_).representsa(type, tol);
    // conZonotope, polytope, polyZonotope, zonoBundle, convexSet and conPolyZono
    return true;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
