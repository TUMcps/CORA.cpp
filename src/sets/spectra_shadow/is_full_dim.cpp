// is_full_dim - whether a spectrahedral shadow has an interior
//
// The affine span grows one direction at a time: from a point x0 of the set, the point x - x0 of
// largest coordinate orthogonal to the span X found so far (within the unit box, so that the
// programs are bounded), until none is longer than tol. While the programs are checked
// (linprog_checked) is_full_dim is true only with a proof in exact arithmetic (priv_exact_shadow).
//
// Syntax:
//           bool res = S.is_full_dim();
//           auto [res, X] = S.is_full_dim_subspace();
//           auto [res, X] = S.is_full_dim_subspace(tol);
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//           tol - the infinity norm that counts; optional, default: 1e-6
//
// Outputs:
//           res - whether the set has an interior
//           X - a basis of the span of the set as columns (n, k), the identity if res
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The programs ------------------------------------------------------------------------------------

using Columns = std::vector<std::vector<double>>;

/// The vector x = G' beta + shift - X w as a row per coordinate of (beta, w).
Columns aux_coordinates(const std::vector<double> &G, std::size_t n, std::size_t m,
                        const Columns &X) {
    Columns rows(n, std::vector<double>(m + X.size(), 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            rows[i][j] = G[j * n + i];
        }
        for (std::size_t l = 0; l < X.size(); ++l) {
            rows[i][m + l] = -X[l][i];
        }
    }
    return rows;
}

/// The program of the coordinates: X'x = 0, -1 <= x <= 1 and -1 <= w <= 1.
LinProg aux_box(const Columns &rows, const std::vector<double> &shift, const Columns &X) {
    LinProg lp;
    lp.n = int(rows.front().size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (const double sign : {1.0, -1.0}) {
            for (const double v : rows[i]) {
                lp.Aineq.push_back(sign * v);
            }
            lp.bineq.push_back(1.0 - sign * shift[i]);
        }
    }
    // the part along the span is in the box too, or a set without bounds leaves w free
    for (std::size_t i = 0; i < 2 * X.size(); ++i) {
        lp.Aineq.resize(lp.Aineq.size() + std::size_t(lp.n), 0.0);
        lp.Aineq[lp.Aineq.size() - X.size() + i % X.size()] = i < X.size() ? 1.0 : -1.0;
        lp.bineq.push_back(1.0);
    }
    for (const std::vector<double> &column : X) {
        std::vector<double> row(std::size_t(lp.n), 0.0);
        double value = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            value -= column[i] * shift[i];
            for (std::size_t j = 0; j < row.size(); ++j) {
                row[j] += column[i] * rows[i][j];
            }
        }
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(value);
    }
    return lp;
}

/// The point x of the largest coordinate, either way, orthogonal to the span X; zeros if none.
std::vector<double> aux_farthest(const Tensor &A, const Columns &rows,
                                 const std::vector<double> &shift, const Columns &X) {
    LinProg lp = aux_box(rows, shift, X);
    std::vector<double> farthest(rows.size(), 0.0);
    double best = 0.0;
    for (std::size_t i = 0; i < 2 * rows.size(); ++i) {
        const std::size_t axis = i % rows.size();
        const double sign = i < rows.size() ? 1.0 : -1.0;
        lp.f = rows[axis];
        for (double &v : lp.f) {
            v *= -sign;
        }
        const ShadowOptimum r = priv_minimize(A, lp);
        if (r.status != ShadowOptimum::Status::optimal || sign * shift[axis] - r.value <= best) {
            continue;
        }
        best = sign * shift[axis] - r.value;
        for (std::size_t k = 0; k < rows.size(); ++k) {
            farthest[k] = shift[k];
            for (std::size_t j = 0; j < r.x.size(); ++j) {
                farthest[k] += rows[k][j] * r.x[j];
            }
        }
    }
    return farthest;
}


// The span ----------------------------------------------------------------------------------------

/// The direction x at unit length, without its entries of rounding; none if it is short.
std::optional<std::vector<double>> aux_direction(std::vector<double> x, double tol) {
    double largest = 0.0, square = 0.0;
    for (double &v : x) {
        largest = std::max(largest, std::abs(v));
        v = std::abs(v) <= 1e-2 * tol ? 0.0 : v;
        square += v * v;
    }
    if (largest <= tol) {
        return std::nullopt;
    }
    for (double &v : x) {
        v /= std::sqrt(square);
    }
    return x;
}

/// The basis of the span of S, column by column; empty for the empty set.
Columns aux_span(const SpectraShadow &S, double tol) {
    const std::vector<double> G = priv_host(S.generators());
    const std::optional<std::vector<double>> beta = priv_feasible(S);
    Columns X;
    if (!beta || std::all_of(G.begin(), G.end(), [&](double v) { return std::abs(v) <= tol; })) {
        return X;
    }
    // the set shifted by a point x0 of it
    const std::vector<double> x0 = priv_point(S, *beta), c = priv_host(S.c());
    std::vector<double> shift = c;
    for (std::size_t i = 0; i < shift.size(); ++i) {
        shift[i] -= x0[i];
    }
    while (X.size() < c.size()) {
        const Columns rows = aux_coordinates(G, c.size(), std::size_t(S.num_generators()), X);
        const auto next = aux_direction(aux_farthest(S.A(), rows, shift, X), tol);
        if (!next) {
            break;
        }
        X.push_back(*next);
    }
    return X;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<bool, Tensor> SpectraShadow::is_full_dim_subspace(Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol, c_.dtype());
    }

    // 1. the span
    const Columns X = aux_span(*this, tol ? *tol : numerics::kShadowSubspace);
    // 2. all directions: the identity
    const int64_t n = dim(), k = int64_t(X.size());
    // 3. as many as dimensions
    if (k == n) {
        return {true, c_.eye_like(n)};
    }
    // 4. the basis, one vector per column
    std::vector<double> basis(std::size_t(n * k));
    // 5. filled row by row
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t l = 0; l < k; ++l) {
            basis[std::size_t(i * k + l)] = X[std::size_t(l)][std::size_t(i)];
        }
    }
    // 6. not full
    return {false, Tensor::like(c_, basis, {n, k})};
}

bool SpectraShadow::is_full_dim_impl(Tol tol) const {
    // 1. checked: only with a proof of an interior point
    if (linprog_checked() && num_generators() > 0) {
        const ShadowRows rows = priv_shadow_rows(A_);
        const std::optional<std::vector<double>> hint = priv_shadow_middle(*this, rows);
        return hint &&
               priv_shadow_interior(*this, rows, *hint, tol ? *tol : numerics::kShadowSubspace);
    }
    // 2. else the span has all directions
    return is_full_dim_subspace(tol).first;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
