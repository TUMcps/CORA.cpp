// is_full_dim - whether a polytope has a nonempty interior
//
// Numerical (private/priv_full_dim.cpp): vertices and lines by their span, halfspaces by the slack
// of a linear program. While the answers are checked (linprog_checked: by default on the lean
// backend) a true must in addition be proved: for vertices by a right inverse of the bordered
// vertex matrix; for halfspaces by half the slack, which every row keeps at the program's point in
// exact arithmetic. A false then refutes nothing. Not a batch.
//
// Syntax:
//           res = P.is_full_dim();
//           res = P.is_full_dim(tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           tol - the rank tolerance and that of flat opposite rows; optional,
//             default: the repository tolerance
//
// Outputs:
//           res - whether the interior is nonempty
//
// See also: Polytope::is_full_dim_subspace, Polytope::representsa

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   23-December-2026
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


// The proof ---------------------------------------------------------------------------------------

/// Whether an interior is proved: vertices by their right inverse, a line by the slack of its
/// halfspaces; halfspaces of a higher dimension are proved within the test itself.
bool aux_proved(const Polytope &P, double tol) {
    if (P.is_v_rep()) {
        return priv_vertex_full_dim_certificate(P.V());
    }
    return P.dim() != 1 || priv_polytope_full_dim_halfspaces(P, tol);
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
    // 2. the numerical answer; for halfspaces of dimension above 1 it holds the proof if checked
    const bool full = priv_polytope_full_dim_tolerance(*this, tol);
    // 3. checked: a true only with the proof for the form the set holds
    return full && (!linprog_checked() || aux_proved(*this, tol));
}

bool Polytope::is_full_dim_impl(Tol tol) const { return is_full_dim(tol); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
