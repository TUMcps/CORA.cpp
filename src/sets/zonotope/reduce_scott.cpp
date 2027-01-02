// reduce_scott - fewer generators for a zonotope, by the method of Scott et al.
//
// The generators are brought to the form [T, T R] by Gauss-Jordan elimination with pivoting on
// n independent generators T. Each of the m - order n steps removes the generator r (a column of R)
// whose removal costs least volume, prod(1 + |r|) - (1 + sum |r|), and widens the n generators T by
// the factors 1 + |r|. If the generators do not span the n dimensions, Combastel's method is used.
// The result contains the zonotope and has at most order * n generators. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_scott();
//           Zred = Z.reduce_scott(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_combastel
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScott.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The result of the pivoting: the order of the columns, and whether the n x m matrix has full row
/// rank.
struct Pivots {
    std::vector<int64_t> columns;
    bool full_rank = true;
};

/// The largest entry of the rows [i, n) and columns [i, m) of A after each row is divided by its
/// 1-norm, with its row and column (NaN entries are ignored).
struct Pivot {
    double value = -1.0;
    std::size_t row = 0, column = 0;
};

Pivot aux_pivot(const std::vector<std::vector<double>> &A, std::size_t i) {
    // 1. the 1-norm of each row of the submatrix
    std::vector<double> norm(A.size(), 0.0);
    for (std::size_t r = i; r < A.size(); ++r) {
        for (std::size_t c = i; c < A[r].size(); ++c) {
            norm[r] += std::abs(A[r][c]);
        }
    }
    // 2. the largest scaled entry, the first column first, then the first row
    Pivot best;
    for (std::size_t c = i; c < A[0].size(); ++c) {
        for (std::size_t r = i; r < A.size(); ++r) {
            const double v = std::abs(A[r][c]) / norm[r];
            if (v > best.value) {
                best = {v, r, c};
            }
        }
    }
    return best;
}

/// Gauss-Jordan elimination with full pivoting on the n x m matrix A (columns = the generators):
/// the n pivot columns come first in the order of the result.
Pivots aux_pivot_columns(std::vector<std::vector<double>> A) {
    // 1. the tolerance, from the 1-norm of the rows
    const std::size_t n = A.size(), m = A[0].size();
    double norm = 0.0;
    for (const auto &row : A) {
        double sum = 0.0;
        for (const double v : row) {
            sum += std::abs(v);
        }
        norm = std::max(norm, sum);
    }
    const double tol = double(std::max(n, m)) * machine_eps() * norm;
    // 2. one pivot per row
    Pivots out;
    out.columns.resize(m);
    for (std::size_t c = 0; c < m; ++c) {
        out.columns[c] = int64_t(c);
    }
    for (std::size_t i = 0; i < n; ++i) {
        const Pivot p = aux_pivot(A, i);
        if (p.value <= tol || std::isnan(p.value) || p.value < 0) {
            out.full_rank = false;
            continue;
        }
        // move the pivot to the diagonal, then eliminate its column from every other row
        std::swap(A[i], A[p.row]);
        for (auto &row : A) {
            std::swap(row[i], row[p.column]);
        }
        std::swap(out.columns[i], out.columns[p.column]);
        const double pivot = A[i][i];
        for (std::size_t c = i; c < m; ++c) {
            A[i][c] /= pivot;
        }
        for (std::size_t r = 0; r < n; ++r) {
            if (r != i) {
                const double factor = A[r][i];
                for (std::size_t c = i; c < m; ++c) {
                    A[r][c] -= factor * A[i][c];
                }
            }
        }
    }
    return out;
}

/// The column of R (n, k) whose removal costs least: prod(1 + |r|) - (1 + sum |r|), the first.
int64_t aux_cheapest(const Tensor &R) {
    const Tensor a = R.detach().abs();
    const std::vector<double> cost = (a + 1.0).prod(-2).data(), sums = a.sum(-2).data();
    std::vector<double> costs(cost.size());
    for (std::size_t j = 0; j < cost.size(); ++j) {
        costs[j] = cost[j] - (1.0 + sums[j]);
    }
    return priv_smallest(costs, 1)[0];
}


/// The generators as the columns of an n x m matrix on the host.
std::vector<std::vector<double>> aux_columns(const Tensor &G) {
    const std::size_t m = std::size_t(G.shape()[0]), n = std::size_t(G.shape()[1]);
    const std::vector<double> flat = G.detach().matrix_transpose().data();
    std::vector<std::vector<double>> A(n, std::vector<double>(m));
    for (std::size_t i = 0; i < flat.size(); ++i) {
        A[i / m][i % m] = flat[i];
    }
    return A;
}

/// The generators (one per row) after `removed` removals: the independent generators T widened by
/// the cheapest of the others R (in the coordinates of T), then T R.
Tensor aux_remove_cheapest(const Tensor &G, const Pivots &pivots, int64_t removed,
                           std::vector<int64_t> &source) {
    // 1. T: n independent generators, R: the others in their coordinates, columns
    const int64_t n = G.shape()[1];
    const Tensor Gc = G.matrix_transpose();
    Tensor T =
        Gc.take(std::vector<int64_t>(pivots.columns.begin(), pivots.columns.begin() + n), -1);
    Tensor R = T.solve(
        Gc.take(std::vector<int64_t>(pivots.columns.begin() + n, pivots.columns.end()), -1));
    // 2. remove the cheapest column of R `removed` times, widening T
    for (int64_t step = 0; step < removed; ++step) {
        const int64_t j = aux_cheapest(R);
        const Tensor widen = R.slice(-1, j, j + 1).abs() + 1.0;
        T = T.multiply(widen.matrix_transpose());
        // widened generators are new factors, the removed one leaves the list
        const std::vector<double> factor = widen.detach().data();
        for (int64_t i = 0; i < n; ++i) {
            if (factor[std::size_t(i)] != 1.0) {
                source[std::size_t(i)] = -1;
            }
        }
        source.erase(source.begin() + std::ptrdiff_t(n + j));
        R = R.take(priv_complement(R.shape()[1], {j}), -1).divide(widen);
    }
    // 3. the generators [T, T R], one per row
    return Tensor::concat({T, T.matmul(R)}, -1).matrix_transpose();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_scott are wrong.
void aux_check_inputs(const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_scott(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
        priv_check_range({c_, G_});
    }

    // 1. how many generators go
    const int64_t removed = nr_generators() - order * dim();
    // 2. few enough generators: nothing to reduce
    if (removed <= 0) {
        return *this;
    }
    // 3. the pivoting on the generators as columns
    const Pivots pivots = aux_pivot_columns(aux_columns(G_));
    // 4. the generators do not span the space: Combastel
    if (!pivots.full_rank) {
        return reduce_combastel(order);
    }
    // 5. the cheapest are removed, the others widened; source: which of G_ each one still is
    std::vector<int64_t> source = pivots.columns;
    const Zonotope S{c_, aux_remove_cheapest(G_, pivots, removed, source)};
    return priv_source_ids(S, *this, source);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
