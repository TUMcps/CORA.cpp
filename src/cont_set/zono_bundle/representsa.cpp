// representsa - whether a zonotope bundle is also a set of another type
//
// "origin" and "emptySet" are decided on the constrained zonotope (a linear program); "interval":
// every member is a box, or the dimension is one (CORA tests the first member in every round);
// "conZonotope", "polytope", "polyZonotope", "zonoBundle", "convexSet", "conPolyZono", "levelSet":
// true; "halfspace", "hyperplane", "probZonotope", "fullspace": false. "point", "zonotope",
// "capsule", "ellipsoid", "conHyperplane", "parallelotope" and "polygon" are Error::not_supported,
// as in CORA. The converted set is not returned. Not a batch.
//
// Syntax:
//           bool res = bundle.representsa(type);
//           bool res = bundle.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type
//           tol - what counts as zero; default: the repository tolerance
//
// Outputs:
//           res - whether the set is exactly such a set
//
// See also: ConZonotope::representsa, Zonotope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@zonoBundle/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_set_type.h"
#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const std::vector<Zonotope> &Z) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol_arg, Z.front().center().dtype(), "representsa");
    priv_check_batch(Z.front().center().expand_dims(-1), "representsa");
    if (!(!priv_type_in(type, {"point", "zonotope", "capsule", "ellipsoid", "conHyperplane",
                               "parallelotope", "polygon"}))) {
        CORA_FAIL(Error::not_supported, "representsa: the comparison of a zonotope bundle with '" +
                                            type + "' is not supported");
    }
}

/// Whether every member is a box.
bool aux_every_member_is_box(const std::vector<Zonotope> &members, double tol) {
    for (const Zonotope &Z : members) {
        if (!Z.representsa("interval", tol)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, Z_);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());
    // 2. types a bundle never is
    if (priv_type_in(type, {"halfspace", "hyperplane", "probZonotope", "fullspace"})) {
        return false;
    }
    // 3. the origin and the empty set: decided by the intersection of the members
    if (type == "origin" || type == "emptySet") {
        return con_zonotope().representsa(type, tol);
    }
    // 4. other types than the box hold for any bundle
    if (type != "interval") {
        return true;
    }
    // 5. a box has a box for every member, and so has the empty set
    return dim() == 1 || priv_bundle_is_empty(*this) || aux_every_member_is_box(Z_, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
