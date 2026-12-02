// is_full_dim - whether a zonotope bundle has a nonempty interior
//
// Every member must be full-dimensional and so must the intersection, which is decided on its
// constrained zonotope (CORA decides it on the polytope of the bundle; there is no Polytope yet).
//
// Syntax:
//           res = bundle.is_full_dim();
//           res = bundle.is_full_dim(tol);
//
// Inputs:
//           tol - the rank tolerance; default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - true if the bundle has a nonempty interior; not for a batch
//
// See also: con_zonotope, ConZonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::is_full_dim(Tol tol_arg) const {
    detail::Entry entry;
    const double tol = resolve_tol(entry, tol_arg, Z_.front().center().dtype(), "is_full_dim");
    const detail::Refusal batch =
        priv_batch_refusal(Z_.front().center().expand_dims(-1), "is_full_dim");
    CORA_CHECK(!batch, batch->first, [&] { return batch->second; });
    for (const Zonotope &Z : Z_)
        if (!Z.is_full_dim(tol)) return false;
    return con_zonotope().is_full_dim(tol);
}

bool ZonoBundle::is_full_dim_impl(Tol tol) const {
    // the entry of ContSet checked the tolerance only: a batch cannot be decided, checks on or off
    const detail::Refusal batch =
        priv_batch_refusal(Z_.front().center().expand_dims(-1), "is_full_dim");
    if (batch) CORA_FAIL(batch->first, batch->second);
    return is_full_dim(tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
