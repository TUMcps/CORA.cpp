// priv_rescale_iter - CORALean ranges of the factors of a constrained zonotope ("iter")
//
// See also: priv_rescale_iter.h
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/private/priv_ksi_iterative.m
// CORALean: ContSet/ConZonotope/Float/Operations/RescaleIter.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/con_zonotope/private/priv_rescale_iter.h"

#include "global/nearest_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

using cora::Iv;
using cora::priv_max;
using cora::priv_min;
using cora::priv_point;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The multipliers ---------------------------------------------------------------------------------

/// The pivot (row, column) of the largest share of its row over the factor columns, among the rows
/// from i on and the columns not yet used; none up to the tolerance.
std::optional<std::pair<std::size_t, std::size_t>>
aux_pivot(const std::vector<std::vector<double>> &M, const std::vector<bool> &used, std::size_t i,
          double tol) {
    double best = 0;
    std::optional<std::pair<std::size_t, std::size_t>> found;
    for (std::size_t j = 0; j < used.size(); ++j) {
        if (used[j]) {
            continue;
        }
        for (std::size_t r = i; r < M.size(); ++r) {
            double sum = 0;
            for (std::size_t k = 0; k < used.size(); ++k) {
                sum = used[k] ? sum : sum + std::fabs(M[r][k]);
            }
            const double v = sum <= 0 ? 0.0 : std::fabs(M[r][j]) / sum;
            if (best < v) {
                best = v;
                found = {r, j};
            }
        }
    }
    return best <= tol ? std::nullopt : found;
}

/// The pivot tolerance: max(p, m + 1) eps times the infinity norm of [A b].
double aux_tolerance(const std::vector<double> &A, const std::vector<double> &b, std::size_t m,
                     double eps) {
    double norm = 0;
    for (std::size_t r = 0; r < b.size(); ++r) {
        double row = std::fabs(b[r]);
        for (std::size_t j = 0; j < m; ++j) {
            row += std::fabs(A[r * m + j]);
        }
        norm = norm < row ? row : norm;
    }
    return double(std::max(b.size(), m + 1)) * eps * norm;
}

/// The rows of I after Gauss-Jordan elimination of [A I].
std::vector<std::vector<double>> aux_multipliers(const std::vector<double> &A,
                                                 const std::vector<double> &b, std::size_t m,
                                                 double eps) {
    const std::size_t p = b.size();
    std::vector<std::vector<double>> M(p, std::vector<double>(m + p, 0.0));
    for (std::size_t r = 0; r < p; ++r) {
        std::copy_n(A.begin() + std::ptrdiff_t(r * m), m, M[r].begin());
        M[r][m + r] = 1;
    }
    const double tol = aux_tolerance(A, b, m, eps);
    std::vector<bool> used(m, false);
    for (std::size_t i = 0; i < std::min(p, m); ++i) {
        const auto pivot = aux_pivot(M, used, i, tol);
        if (!pivot) {
            continue;
        }
        const auto [r, c] = *pivot;
        // the pivot row to the top, scaled to 1, leaves every other row without this column
        std::swap(M[i], M[r]);
        used[c] = true;
        const double p_c = M[i][c];
        std::vector<double> scaled = M[i];
        for (double &x : scaled) {
            x /= p_c;
        }
        for (std::size_t q = 0; q < p; ++q) {
            const double factor = M[q][c];
            for (std::size_t k = 0; k < m + p; ++k) {
                M[q][k] = M[q][k] - factor * scaled[k];
            }
        }
        M[i] = std::move(scaled);
    }
    for (std::vector<double> &row : M) {
        row.erase(row.begin(), row.begin() + std::ptrdiff_t(m));
    }
    return M;
}


// The pass ----------------------------------------------------------------------------------------

/// A combined equality row alpha x = beta.
struct Row {
    std::vector<Iv> alpha;
    Iv beta;
};

/// The combination y of the equality rows, in intervals.
Row aux_combination(const std::vector<double> &A, const std::vector<double> &b, std::size_t m,
                    const std::vector<double> &y) {
    Row row{std::vector<Iv>(m, priv_point(0)), priv_point(0)};
    for (std::size_t r = 0; r < b.size(); ++r) {
        for (std::size_t k = 0; k < m; ++k) {
            row.alpha[k] =
                priv_plus(row.alpha[k], priv_times(priv_point(y[r]), priv_point(A[r * m + k])));
        }
        row.beta = priv_plus(row.beta, priv_times(priv_point(y[r]), priv_point(b[r])));
    }
    return row;
}

/// Factor j narrowed by the row, where alpha_j excludes 0; false where its range is empty.
bool aux_narrow(const Row &row, FactorRanges &x, std::size_t j) {
    if (!(0 < row.alpha[j].lo || row.alpha[j].hi < 0)) {
        return true;
    }
    Iv sum = priv_point(0);
    for (std::size_t k = 0; k < row.alpha.size(); ++k) {
        if (k != j) {
            sum = priv_plus(sum, priv_times(row.alpha[k], Iv{x.lo[k], x.hi[k]}));
        }
    }
    const Iv q = priv_rdivide(priv_minus(row.beta, sum), row.alpha[j]);
    const double lo = priv_max(x.lo[j], q.lo), hi = priv_min(x.hi[j], q.hi);
    if (hi < lo) {
        return false;
    }
    x.lo[j] = lo;
    x.hi[j] = hi;
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<FactorRanges> priv_rescale_iter(const std::vector<double> &A,
                                              const std::vector<double> &b, int64_t m, double eps) {
    // 1. every factor starts in [-1, 1]
    const auto h = std::size_t(m);
    FactorRanges x{std::vector<double>(h, -1.0), std::vector<double>(h, 1.0)};
    // 2. one pass over the combined rows, the factors in order
    for (const std::vector<double> &y : aux_multipliers(A, b, h, eps)) {
        const Row row = aux_combination(A, b, h, y);
        for (std::size_t j = 0; j < h; ++j) {
            if (!aux_narrow(row, x, j)) {
                return std::nullopt;
            }
        }
    }
    // 3. the narrowed ranges
    return x;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
