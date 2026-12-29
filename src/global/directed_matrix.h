// directed_matrix - sums and matrix products between two doubles
//
// Each entry sums its terms from the last index down with directed rounding (directed_rounding.h),
// so that the exact result lies between the two matrices.
//
// Syntax:
//           double s = detail::sum_up(n, f);
//           detail::MatrixBounds K = detail::point_matrix(a, k);
//           detail::MatrixBounds P = detail::product(K, A);
//
// Inputs:
//           n - the number of terms
//           f - the term of an index
//           a - the entries of a matrix, row by row
//           k - its number of rows
//           A - the bounds of a matrix
//
// Outputs:
//           s - at least the sum of the terms (sum_down: at most)
//           K - the matrix as its own bounds
//           P - the bounds of the product
//
// See also: directed_rounding.h

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no directed rounding

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/directed_rounding.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::detail {

/// The bounds of a matrix, row by row.
struct MatrixBounds {
    std::vector<double> lo, hi; ///< the entries
    std::size_t rows, cols;     ///< the size
};

/// The sum of f(j), j < n, rounded up.
template <class F>
double sum_up(std::size_t n, const F &f) {
    double s = 0;
    for (std::size_t j = n; j-- > 0;) {
        s = add_up(f(j), s);
    }
    return s;
}

/// The sum of f(j), j < n, rounded down.
template <class F>
double sum_down(std::size_t n, const F &f) {
    double s = 0;
    for (std::size_t j = n; j-- > 0;) {
        s = add_down(f(j), s);
    }
    return s;
}

/// A matrix of the given number of rows as its own bounds.
inline MatrixBounds point_matrix(const std::vector<double> &entries, std::size_t rows) {
    return {entries, entries, rows, rows > 0 ? entries.size() / rows : 0};
}

/// The bounds of A B.
inline MatrixBounds product(const MatrixBounds &A, const MatrixBounds &B) {
    const std::size_t n = A.cols;
    MatrixBounds P{{}, {}, A.rows, B.cols};
    P.lo.resize(P.rows * P.cols);
    P.hi.resize(P.rows * P.cols);
    for (std::size_t e = 0; e < P.lo.size(); ++e) {
        const std::size_t i = e / P.cols, j = e % P.cols;
        // the corners of each product of two intervals
        P.lo[e] = sum_down(n, [&](std::size_t l) {
            const std::size_t a = i * n + l, b = l * B.cols + j;
            return std::min({mul_down(A.lo[a], B.lo[b]), mul_down(A.lo[a], B.hi[b]),
                             mul_down(A.hi[a], B.lo[b]), mul_down(A.hi[a], B.hi[b])});
        });
        P.hi[e] = sum_up(n, [&](std::size_t l) {
            const std::size_t a = i * n + l, b = l * B.cols + j;
            return std::max({mul_up(A.lo[a], B.lo[b]), mul_up(A.lo[a], B.hi[b]),
                             mul_up(A.hi[a], B.lo[b]), mul_up(A.hi[a], B.hi[b])});
        });
    }
    return P;
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
