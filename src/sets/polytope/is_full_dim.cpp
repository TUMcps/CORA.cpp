// is_full_dim - whether a polytope has a nonempty interior
//
// Where the answers are checked (on the lean backend, or LinProgCheckScope("on")) true is proved:
// for vertices by CORALean's check, a right inverse of the bordered vertex matrix, bit for bit as
// VPolytope.isFullDimWith (no tolerance); for halfspaces by half the slack of a linear program,
// which every row keeps at its point in exact arithmetic (tol only refuses thin sets). False
// refutes nothing then. Elsewhere the answer is numerical (is_full_dim_subspace.cpp,
// private/priv_full_dim.cpp). Not a batch.
//
// Syntax:
//           res = P.is_full_dim();
//           res = P.is_full_dim(tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           tol - the rank tolerance (unchecked only) and that of flat opposite rows; optional,
//             default: the repository tolerance
//
// Outputs:
//           res - whether the interior is nonempty
//
// See also: Polytope::is_full_dim_subspace, Polytope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/isFullDim.m
// CORA: contSet/@polytope/private/priv_isFullDim_V.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_certificates.h"
#include "sets/polytope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &like) {
    check_tol(tol_arg, like.dtype());
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Polytope::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, is_h_rep() ? A_ : V_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. checked: true only by a proof for the form the set holds
    if (linprog_checked()) {
        return is_v_rep() ? priv_vertex_full_dim_certificate(V_)
                          : priv_polytope_full_dim_halfspaces(*this, tol);
    }
    // 3. else the numerical answer
    return priv_polytope_full_dim_tolerance(*this, tol);
}

bool Polytope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
