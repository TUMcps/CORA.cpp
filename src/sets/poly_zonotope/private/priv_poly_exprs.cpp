// priv_poly_exprs - the dependent part of a polynomial zonotope as symbolic expressions
//
// priv_poly_exprs: coordinate i is the expression c_i + sum_j G(j, i) prod_k x_v(k)^E[j][k] of the
// variables x_0, x_1, ..., where v(k) is the position of the identifier of factor k in the list
// vars; a generator entry of magnitude at most tol is left out. priv_check_handle_ids: the
// identifiers of the variables are distinct and include every factor of the set.
// priv_concat_ids: two lists of identifiers one after the other. priv_handle_polynomial: the
// expressions in the variables diff then id_param, without the entries up to tol.
// priv_hessian_exprs: the matrix of the second derivatives of an expression along its first d
// variables, symmetric.
//
// Syntax:
//           std::vector<Expr> f = priv_poly_exprs(S, vars, tol);
//           priv_check_handle_ids(S, vars);
//           std::vector<int64_t> vars = priv_concat_ids(id_diff, id_param);
//           std::vector<Expr> f = priv_handle_polynomial(S, diff, id_param, tol);
//           std::vector<std::vector<Expr>> H = priv_hessian_exprs(f, d);
//
// See also: fhandle, jacobian_handle, hessian_handle, added_terms_hessian

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the polynomial of fhandle as an Expr, shared by the handles of the derivatives

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The monomial prod_k x_v(k)^e[k] of the exponents e over the variables of the factors.
Expr aux_monomial(const std::vector<int> &e, const std::vector<int> &variable) {
    Expr m(1.0);
    for (std::size_t k = 0; k < e.size(); ++k) {
        if (e[k] > 0) {
            m = m * pow(Expr::var(variable[k]), e[k]);
        }
    }
    return m;
}

/// The position of each factor of S in the list vars.
std::vector<int> aux_variables(const PolyZonotope &S, const std::vector<int64_t> &vars) {
    std::vector<int> variable;
    for (int64_t id : S.ids()) {
        variable.push_back(int(priv_find_id(vars, id)));
    }
    return variable;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Expr> priv_poly_exprs(const PolyZonotope &S, const std::vector<int64_t> &vars,
                                  double tol) {
    // 1. the variable of every factor, the generators on the host
    const std::vector<int> variable = aux_variables(S, vars);
    const std::vector<double> c = S.center().data(), G = S.generators().data();
    const auto n = std::size_t(S.dim());
    // 2. the center of every coordinate
    std::vector<Expr> f(c.begin(), c.end());
    // 3. every generator times its monomial, in the coordinates where it is not zero
    for (std::size_t j = 0; j < S.exponents().size(); ++j) {
        const Expr m = aux_monomial(S.exponents()[j], variable);
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(G[j * n + i]) > tol) {
                f[i] = f[i] + G[j * n + i] * m;
            }
        }
    }
    // 4. the expressions
    return f;
}

void priv_check_handle_ids(const PolyZonotope &S, const std::vector<int64_t> &vars) {
    // 1. the identifiers of the variables are distinct
    if (!(std::set<int64_t>(vars.begin(), vars.end()).size() == vars.size())) {
        CORA_FAIL(Error::wrong_value, "the identifiers must be distinct");
    }
    // 2. every factor of the set is a variable
    for (int64_t id : S.ids()) {
        if (!(priv_find_id(vars, id) >= 0)) {
            CORA_FAIL(Error::wrong_value, "the identifiers must include every factor of the set");
        }
    }
}

std::vector<int64_t> priv_concat_ids(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    // 1. a, then b
    std::vector<int64_t> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

std::vector<Expr> priv_handle_polynomial(const PolyZonotope &S, const std::vector<int64_t> &diff,
                                         const std::vector<int64_t> &id_param, Tol tol) {
    // 1. the expressions in diff then id_param, the entries up to tol left out
    return priv_poly_exprs(S, priv_concat_ids(diff, id_param),
                           resolve_tol(tol, S.center().dtype()));
}

std::vector<std::vector<Expr>> priv_hessian_exprs(const Expr &f, std::size_t d) {
    // 1. the matrix, zero at first
    std::vector<std::vector<Expr>> H(d, std::vector<Expr>(d, Expr(0.0)));
    // 2. the lower triangle from the first derivatives, mirrored, row by row
    for (std::size_t j = 0; j < d; ++j) {
        const Expr fj = f.diff(int(j));
        for (std::size_t k = 0; k <= j; ++k) {
            H[j][k] = fj.diff(int(k));
            H[k][j] = H[j][k];
        }
    }
    // 3. the second derivatives
    return H;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
