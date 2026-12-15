// fhandle - the polynomial of a polynomial zonotope as symbolic expressions
//
// Coordinate i of the dependent part is the polynomial f_i(x) = c_i + sum_j G(j, i) x^E_j of the
// factors, written as an expression (tensor::Expr) of the variables x_0, x_1, ...: the variable
// x_k is the factor with the identifier ids[k]. The set is {f(x) + GI' y | x, y in [-1, 1]}; the
// independent part GI' y is not in the expressions. An expression is evaluated (eval), enclosed
// over a box (enclose) and differentiated (diff), which jacobian_handle and hessian_handle use.
//
// Syntax:
//           std::vector<Expr> f = pZ.fhandle();
//           std::vector<Expr> f = pZ.fhandle(ids);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           ids - the identifiers of the variables x_0, x_1, ..., distinct, every factor of pZ
//             among them (Error::wrong_value otherwise); optional, default: the identifiers of pZ
//
// Outputs:
//           f - the n expressions of the dependent part, a list
//
// Guarantee: exact
//
// See also: jacobian_handle, hessian_handle, resolve

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@polyZonotope/fhandle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/settings.h"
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

/// Raises if the identifiers of fhandle repeat one or miss a factor.
void aux_check_inputs(const PolyZonotope &S, const std::optional<std::vector<int64_t>> &ids) {
    if (ids) {
        priv_check_handle_ids(S, *ids);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Expr> PolyZonotope::fhandle(const std::optional<std::vector<int64_t>> &ids) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ids);
    }

    // 1. the polynomial of every coordinate in the variables of the identifiers
    return priv_poly_exprs(*this, ids.value_or(id_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
