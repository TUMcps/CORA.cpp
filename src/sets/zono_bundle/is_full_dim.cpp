// is_full_dim - whether a zonotope bundle has a nonempty interior
//
// Every member must be full-dimensional and so must the intersection, which is decided on its
// constrained zonotope (CORA decides it on the polytope of the bundle; there is no Polytope yet).
// While the programs are checked, true is a proof of an interior point (priv_interior_proved).
//
// Syntax:
//           res = bundle.is_full_dim();
//           res = bundle.is_full_dim(tol);
//
// Inputs:
//           tol - the rank tolerance; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - true if the bundle has a nonempty interior; not for a batch
//
// See also: con_zonotope, ConZonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/zono_bundle/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const std::vector<Zonotope> &Z) {
    check_tol(tol_arg, Z.front().center().dtype());
    priv_check_batch(Z.front().center().expand_dims(-1));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, Z_);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. checked: only with a proof of an interior point of the intersection
    if (linprog_checked()) {
        return priv_interior_proved(Z_, priv_host_con_zonotope(con_zonotope()), tol);
    }
    // 3. else every member must be full dimensional
    for (const Zonotope &Z : Z_) {
        if (!priv_zonotope_full_dim_tolerance(Z.generators(),
                                              resolve_tol(tol, Z.center().dtype()))) {
            return false;
        }
    }
    // 4. and the intersection of the members
    return con_zonotope().is_full_dim(tol);
}

bool ZonoBundle::is_full_dim_impl(Tol tol) const {
    // 1. a batch cannot be decided, checks on or off
    priv_check_batch(Z_.front().center().expand_dims(-1));
    // 2. the same as for one set
    return is_full_dim(tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
