// priv_fit - a polynomial that is small on one side of points, fitted by linear programs
//
// The variables of every program are (z, c): the least z with -D c <= z in the tight rows, D c <= 0
// in every row, and either sum(c) = +1 or -1, or c >= 0.1 for the chosen columns.
//
// Syntax:
//           std::vector<double> coeff = priv_fit_normalized(D, k, tight);
//
// Inputs:
//           D - monomial values (N, k), row-major
//           k - the number of monomials
//           tight - the rows whose largest -D c is minimized
//
// Outputs:
//           coeff - the coefficients; Error::solver_issue if no program is solved
//
// See also: priv_fit.h
//
// References:
//    [1] A. A. Ahmadi, P. A. Parrilo. "Sum of squares certificates for stability of planar,
//        homogeneous, and switched systems", IEEE Transactions on Automatic Control, 2017.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/enclosePoints.m
// CORA: contSet/@polyZonotope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/level_set/private/priv_fit.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/linprog.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Programs ----------------------------------------------------------------------------------------

/// Appends to E every completion of the exponents e to n entries of sum at most order in total.
void aux_extend(std::vector<std::vector<int>> &E, std::vector<int> &e, int n, int order) {
    if (int(e.size()) == n) {
        E.push_back(e);
        return;
    }
    for (int k = 0; k <= order; ++k) {
        e.push_back(k);
        aux_extend(E, e, n, order - k);
        e.pop_back();
    }
}


// Solving -----------------------------------------------------------------------------------------

/// The program over (z, c) with D c <= 0 and -z - D c <= 0 in the first `tight` rows.
LinProg aux_program(const std::vector<double> &D, std::size_t k, std::size_t tight) {
    const std::size_t rows = D.size() / k;
    LinProg lp;
    lp.n = int(k) + 1;
    lp.f.assign(k + 1, 0.0);
    lp.f[0] = 1.0;
    for (std::size_t i = 0; i < rows; ++i) {
        lp.Aineq.push_back(0.0);
        for (std::size_t j = 0; j < k; ++j) {
            lp.Aineq.push_back(D[i * k + j]);
        }
    }
    for (std::size_t i = 0; i < tight; ++i) {
        lp.Aineq.push_back(-1.0);
        for (std::size_t j = 0; j < k; ++j) {
            lp.Aineq.push_back(-D[i * k + j]);
        }
    }
    lp.bineq.assign(rows + tight, 0.0);
    return lp;
}

/// The solution without z; none if the program has none.
std::optional<std::pair<double, std::vector<double>>> aux_solve(const LinProg &lp) {
    const LinProgResult r = linprog(lp, false);
    if (r.status != LinProgResult::Status::optimal) {
        return std::nullopt;
    }
    return std::make_pair(r.fval, std::vector<double>(r.x.begin() + 1, r.x.end()));
}

/// The coefficients, or Error::solver_issue.
std::vector<double> aux_require(std::optional<std::pair<double, std::vector<double>>> s) {
    if (!s) {
        CORA_FAIL(Error::solver_issue, std::string("no polynomial found by the linear program"));
    }
    return std::move(s->second);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<int>> priv_exponents(int n, int order) {
    // 1. digit by digit, the degree that is left for the later ones
    std::vector<std::vector<int>> E;
    std::vector<int> e;
    aux_extend(E, e, n, order);
    // 2. all of them
    return E;
}

std::vector<double> priv_monomials(const std::vector<double> &points,
                                   const std::vector<double> &center,
                                   const std::vector<std::vector<int>> &E) {
    // 1. one row per point
    const std::size_t n = center.size(), N = n == 0 ? 0 : points.size() / n;
    std::vector<double> D;
    D.reserve(N * E.size());

    // 2. every monomial at every centered point
    for (std::size_t i = 0; i < N; ++i) {
        for (const std::vector<int> &e : E) {
            double value = 1;
            for (std::size_t d = 0; d < n; ++d) {
                value *= std::pow(points[i * n + d] - center[d], e[d]);
            }
            D.push_back(value);
        }
    }
    // 3. the matrix, row-major
    return D;
}

std::vector<double> priv_fit_normalized(const std::vector<double> &D, std::size_t k,
                                        std::size_t tight) {
    // 1. the program with the sum of the coefficients fixed
    LinProg lp = aux_program(D, k, tight);
    lp.Aeq.assign(k + 1, 1.0);
    lp.Aeq[0] = 0.0;
    // 2. both signs of the sum
    lp.beq = {1.0};
    const auto plus = aux_solve(lp);
    // 3. and the other sign
    lp.beq = {-1.0};
    const auto minus = aux_solve(lp);
    // 4. the lower cost
    const bool first = !minus || (plus && plus->first < minus->first);
    return aux_require(first ? plus : minus);
}

std::vector<double> priv_fit_positive(const std::vector<double> &D, std::size_t k,
                                      const std::vector<std::size_t> &positive) {
    // 1. the program over every row
    LinProg lp = aux_program(D, k, D.size() / k);
    // 2. the chosen coefficients at least 0.1
    for (const std::size_t j : positive) {
        std::vector<double> row(k + 1, 0.0);
        row[j + 1] = -1.0;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(-0.1);
    }
    // 3. its solution
    return aux_require(aux_solve(lp));
}

tensor::Expr priv_polynomial(const std::vector<double> &coeff,
                             const std::vector<std::vector<int>> &E,
                             const std::vector<double> &center) {
    // 1. term by term
    tensor::Expr f = 0.0;
    // 2. coefficient times the powers
    for (std::size_t i = 0; i < coeff.size(); ++i) {
        tensor::Expr term = coeff[i];
        for (std::size_t d = 0; d < center.size(); ++d) {
            term = term * tensor::pow(tensor::Expr::var(int(d)) - center[d], E[i][d]);
        }
        f = f + term;
    }
    // 3. the sum
    return f;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
