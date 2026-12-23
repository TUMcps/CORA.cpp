// is_full_dim - whether a zonotope has a nonempty interior
//
// The generators span the space up to a tolerance relative to the largest singular value. While
// the answers are checked (linprog_checked: by default on the lean backend) a true must in addition
// be proved by a right inverse of the generators with a small residual; a false then refutes
// nothing.
//
// Syntax:
//           res = Z.is_full_dim();
//           res = Z.is_full_dim(tol);
//
// Inputs:
//           Z - a zonotope of dimension n
//           tol - singular values up to tol times the largest count as zero;
//             optional, default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - true if the set has an interior
//
// See also: Zonotope::is_full_dim_subspace, is_bounded, compact

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_certificates.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the call is refused: a batch (a rank per zonotope).
void aux_check_inputs(const Tensor &G) {
    if (G.ndim() != 2) {
        CORA_FAIL(Error::not_supported, (std::string("a rank per zonotope: it supports a "
                                                     "single zonotope, not a batch")));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &G) {
    check_tol(tol_arg, G.dtype());
    aux_check_inputs(G);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, G_);
    }

    // 1. the rank of the generators up to a relative tolerance
    const bool full = priv_zonotope_full_dim_tolerance(G_, resolve_tol(tol_arg, G_.dtype()));
    // 2. checked: a true only with CORALean's right inverse
    return full && (!linprog_checked() || priv_zonotope_full_dim_certificate(G_));
}

bool Zonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
