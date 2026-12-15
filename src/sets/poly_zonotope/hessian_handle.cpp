// hessian_handle - the Hessian of the polynomial of a one-dimensional polynomial zonotope
//
// The set has one coordinate, f(x) = c + sum_j g_j x^E_j (fhandle), with the variables x_0, ...,
// x_(d-1) for the factors id_diff and then the parameters for the factors id_param. Entry (j, k)
// is the second derivative of f along x_j and x_k, so the matrix is (d, d) and symmetric; a zero
// entry is the constant 0 (Expr::is_zero), so the zero pattern shows. Generators of
// magnitude at most tol are left out first.
//
// Syntax:
//           H = pZ.hessian_handle();
//           H = pZ.hessian_handle(id_diff);
//           H = pZ.hessian_handle(id_diff, id_param);
//           H = pZ.hessian_handle(id_diff, id_param, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension 1 (Error::wrong_value otherwise)
//           id_diff - the identifiers of the factors to differentiate along (d); optional,
//             default: the identifiers of pZ
//           id_param - the identifiers of the parameters; together with id_diff distinct and every
//             factor of pZ among them (Error::wrong_value otherwise); optional, default: none
//           tol - the magnitude up to which a generator counts as zero; optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           H - the Hessian (d, d) as expressions, one list per row
//
// Guarantee: exact
//
// See also: fhandle, jacobian_handle, added_terms_hessian

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@polyZonotope/hessianHandle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the set is not one-dimensional, the identifiers are wrong or tol is invalid.
void aux_check_inputs(const PolyZonotope &S, const std::optional<std::vector<int64_t>> &id_diff,
                      const std::vector<int64_t> &id_param, Tol tol) {
    if (!(S.dim() == 1)) {
        CORA_FAIL(Error::wrong_value, "the set must be one-dimensional");
    }
    priv_check_handle_ids(S, priv_concat_ids(id_diff.value_or(S.ids()), id_param));
    check_tol(tol, S.center().dtype());
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Expr>>
PolyZonotope::hessian_handle(const std::optional<std::vector<int64_t>> &id_diff,
                             const std::vector<int64_t> &id_param, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, id_diff, id_param, tol);
    }

    // 1. the polynomial in id_diff (default: all) and the parameters, small generators left out
    const std::vector<Expr> f = priv_handle_polynomial(*this, id_diff.value_or(id_), id_param, tol);
    // 2. its second derivatives along the factors id_diff
    return priv_hessian_exprs(f[0], id_diff.value_or(id_).size());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
