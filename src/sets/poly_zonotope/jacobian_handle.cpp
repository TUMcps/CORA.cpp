// jacobian_handle - the Jacobian of the polynomial of a polynomial zonotope as expressions
//
// The variables are x_0, ..., x_(d-1) for the factors id_diff, then the parameters for the
// factors id_param, in that order. Entry (i, k) is the derivative of coordinate i of the
// polynomial (fhandle) along x_k, so the matrix is (n, d); an entry that is zero is the constant
// 0 (Expr::is_zero), so the zero pattern shows. Evaluated at the factors, the entries are
// the exact derivatives of the polynomial.
//
// Syntax:
//           J = pZ.jacobian_handle();
//           J = pZ.jacobian_handle(id_diff);
//           J = pZ.jacobian_handle(id_diff, id_param);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           id_diff - the identifiers of the factors to differentiate along (d); optional,
//             default: the identifiers of pZ
//           id_param - the identifiers of the other factors, the parameters; together with id_diff
//             distinct and every factor of pZ among them (Error::wrong_value otherwise);
//             optional, default: none
//
// Outputs:
//           J - the Jacobian (n, d) as expressions, one list per coordinate
//
// Guarantee: exact
//
// See also: fhandle, hessian_handle, jacobian

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@polyZonotope/jacobianHandle.m
// CORA: contSet/@polyZonotope/private/priv_checkDiffParamIds.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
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
// Checks ------------------------------------------------------------------------------------------

/// Raises if the identifiers repeat one or miss a factor of the set.
void aux_check_inputs(const PolyZonotope &S, const std::vector<int64_t> &id_diff,
                      const std::vector<int64_t> &id_param) {
    priv_check_handle_ids(S, priv_concat_ids(id_diff, id_param));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Expr>>
PolyZonotope::jacobian_handle(const std::optional<std::vector<int64_t>> &id_diff,
                              const std::vector<int64_t> &id_param) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, id_diff.value_or(id_), id_param);
    }

    // 1. the variables: the factors to differentiate along (default: all), then the parameters
    const std::vector<int64_t> diff = id_diff.value_or(id_), vars = priv_concat_ids(diff, id_param);
    // 2. the polynomial of every coordinate
    const std::vector<Expr> f = priv_poly_exprs(*this, vars);
    // 3. one row per coordinate
    std::vector<std::vector<Expr>> J(f.size());
    // 4. the derivatives along the variables of id_diff, row by row
    for (std::size_t i = 0; i < f.size(); ++i) {
        for (std::size_t k = 0; k < diff.size(); ++k) {
            J[i].push_back(f[i].diff(int(k)));
        }
    }
    // 5. the Jacobian
    return J;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
