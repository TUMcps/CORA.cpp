// is_full_dim - whether a zonotope has a nonempty interior
//
// Where the answers are checked (on the lean backend, or LinProgCheckScope("on")) true is
// CORALean's proof: a right inverse of the generators with a small residual, bit for bit as
// Zonotope.isFullDimWith; the tolerance plays no role, and false refutes nothing. Elsewhere the
// generators span the space up to a tolerance relative to the largest singular value.
//
// Syntax:
//           res = Z.is_full_dim();
//           res = Z.is_full_dim(tol);
//
// Inputs:
//           Z - a zonotope of dimension n
//           tol - unchecked only: singular values up to tol times the largest count as zero;
//             optional, default: the repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - true if the set has an interior
//
// See also: Zonotope::is_full_dim_subspace, is_bounded, compact

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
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

    // 1. checked: true only by CORALean's right inverse
    if (linprog_checked()) {
        return priv_zonotope_full_dim_certificate(G_);
    }
    // 2. else the rank of the generators up to a relative tolerance
    return priv_zonotope_full_dim_tolerance(G_, resolve_tol(tol_arg, G_.dtype()));
}

bool Zonotope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
