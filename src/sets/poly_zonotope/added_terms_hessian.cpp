// added_terms_hessian - the Hessian of the sum of the coordinates weighted by multipliers
//
// The polynomial f (fhandle) has n coordinates; with multipliers l_1, ..., l_n the function
// sum_i l_i f_i(x) has the Hessian H(x, p, l) = sum_i l_i Hess f_i(x) along the factors id_diff,
// the term that the multipliers add to the Hessian of a Lagrangian. The variables are x_0, ...,
// x_(d-1) for the factors id_diff, the parameters for the factors id_param, then the n
// multipliers, in that order. Generators of magnitude at most tol are left out first. The matrix
// is (d, d) and symmetric; a zero entry is the constant 0 (Expr::is_zero), so the
// zero pattern shows.
//
// Syntax:
//           H = pZ.added_terms_hessian();
//           H = pZ.added_terms_hessian(id_diff);
//           H = pZ.added_terms_hessian(id_diff, id_param);
//           H = pZ.added_terms_hessian(id_diff, id_param, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           id_diff - the identifiers of the factors to differentiate along (d); optional,
//             default: the identifiers of pZ
//           id_param - the identifiers of the parameters; together with id_diff distinct and every
//             factor of pZ among them (Error::wrong_value otherwise); optional, default: none
//           tol - the magnitude up to which a generator counts as zero; optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           H - the Hessian (d, d) as expressions of x, p and l, one list per row
//
// Guarantee: exact
//
// See also: hessian_handle, jacobian_handle, fhandle

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@polyZonotope/addedTermsHessian.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The weighted sum sum_i l_i f_i, the multiplier l_i the variable first + i.
Expr aux_weighted_sum(const std::vector<Expr> &f, std::size_t first) {
    Expr g(0.0);
    for (std::size_t i = 0; i < f.size(); ++i) {
        g = g + Expr::var(int(first + i)) * f[i];
    }
    return g;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the identifiers are wrong or tol is invalid.
void aux_check_inputs(const PolyZonotope &S, const std::vector<int64_t> &vars, Tol tol) {
    priv_check_handle_ids(S, vars);
    check_tol(tol, S.center().dtype());
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Expr>>
PolyZonotope::added_terms_hessian(const std::optional<std::vector<int64_t>> &id_diff,
                                  const std::vector<int64_t> &id_param, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, priv_concat_ids(id_diff.value_or(id_), id_param), tol);
    }

    // 1. the factors to differentiate along (default: all)
    const std::vector<int64_t> diff = id_diff.value_or(id_);
    // 2. the polynomial in them and the parameters, without the generators up to tol
    const std::vector<Expr> f = priv_handle_polynomial(*this, diff, id_param, tol);
    // 3. the coordinates weighted by the multipliers, which follow the parameters
    const Expr g = aux_weighted_sum(f, diff.size() + id_param.size());
    // 4. its second derivatives along the factors id_diff
    return priv_hessian_exprs(g, diff.size());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
