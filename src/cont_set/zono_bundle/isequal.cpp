// isequal - whether two zonotope bundles are the same set
//
// False for other dimensions; true if the members agree one by one (Zonotope::isequal with tol,
// where CORA uses its default); else each bundle must contain the other.
//
// Syntax:
//           res = bundle.isequal(S);
//           res = bundle.isequal(S, tol);
//
// Inputs:
//           S - a bundle
//           tol - default: the repository tolerance (docs/architecture.md); optional
//
// Outputs:
//           res - whether the bundles are equal; not for a batch
//
// See also: contains, Zonotope::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonoBundle/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the bundles have as many members and every pair of the same position is equal.
bool aux_members_equal(const ZonoBundle &bundle, const ZonoBundle &S, double tol) {
    if (bundle.parallel_sets() != S.parallel_sets()) {
        return false;
    }
    for (std::size_t i = 0; i < bundle.zonotopes().size(); ++i) {
        if (!bundle.zonotopes()[i].isequal(S.zonotopes()[i], tol)) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const std::vector<Zonotope> &Z, const ZonoBundle &S) {
    check_tol(tol_arg, Z.front().center().dtype(), "isequal");
    priv_check_batch(Z.front().center().expand_dims(-1), "isequal");
    priv_check_batch((S.zonotopes().front()).center().expand_dims(-1), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::isequal(const ZonoBundle &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, Z_, S);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. bundles of different dimensions differ
    if (S.dim() != dim()) {
        return false;
    }
    // 3. the members agree, in this order or in the other
    return aux_members_equal(*this, S, tol) ||
           (contains(S, "exact", tol) && S.contains(*this, "exact", tol));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
