// nn_poly_testing - random polynomial zonotopes and fits for the tests of the layers of order k
//
// Syntax:
//           const PolyZonotope P = aux_set(rnd, kDims[0]);
//           const auto a = aux_coeffs(rnd, P.dim(), 2);
//
// See also: oracle_testing.h

// Authors:       Claude Opus 5.5, Claude Opus 5.6, Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace test::oracle::nn_poly {

using cora::Tensor;
using cora::sets::Exponents;
using cora::sets::PolyZonotope;

/// The shape of a random set: n dimensions, h dependent generators over p factors, q independent.
struct Dims {
    int64_t n, h, p, q;
};

/// A random set with exponents 0..2 (none constant), every third column repeating an earlier one.
inline PolyZonotope aux_set(Random &rnd, const Dims &s) {
    Exponents E;
    for (int64_t l = 0; l < s.h; ++l) {
        std::vector<int> col(std::size_t(s.p), 0);
        for (int &e : col) {
            e = static_cast<int>(rnd.uniform(0, 3));
        }
        if (std::all_of(col.begin(), col.end(), [](int e) { return e == 0; })) {
            col[0] = 1;
        }
        E.push_back(l % 3 == 2 ? E[std::size_t(l - 2)] : col);
    }
    std::vector<int64_t> id(std::size_t(s.p));
    for (int64_t i = 0; i < s.p; ++i) {
        id[std::size_t(i)] = i + 1;
    }
    // small generators, so that the powers stay in range; the draws of CORA's columns, as rows
    const Tensor c = rnd.point(s.n), G = rnd.matrix(s.n, s.h) * 0.5,
                 GI = rnd.matrix(s.n, s.q) * 0.25;
    return {c, G.matrix_transpose(), GI.matrix_transpose(), E, id, cora::sets::detail::Verbatim{}};
}

/// Row i of an (n, m) tensor.
inline std::vector<double> aux_row(const Tensor &T, int64_t i) {
    const int64_t m = T.shape()[1];
    const std::vector<double> data = T.data();
    return {data.begin() + i * m, data.begin() + (i + 1) * m};
}

/// The (n, m) tensor of n rows of m entries.
inline Tensor aux_tensor(const std::vector<std::vector<double>> &rows, int64_t m) {
    std::vector<double> data;
    for (const std::vector<double> &row : rows) {
        data.insert(data.end(), row.begin(), row.end());
    }
    return Tensor::from_data(data, {int64_t(rows.size()), m});
}

/// The coefficients (n, k + 1) lowest degree first, of lists highest first padded to degree k.
inline Tensor aux_lowest_first(const std::vector<std::vector<double>> &highest_first, int k) {
    std::vector<std::vector<double>> rows;
    for (const std::vector<double> &a : highest_first) {
        std::vector<double> row(a.rbegin(), a.rend());
        row.resize(std::size_t(k) + 1, 0.0);
        rows.push_back(row);
    }
    return aux_tensor(rows, k + 1);
}

/// Random coefficients of degree k, highest first, one list per row.
inline std::vector<std::vector<double>> aux_coeffs(Random &rnd, int64_t n, int k) {
    std::vector<std::vector<double>> out(static_cast<std::size_t>(n));
    for (std::vector<double> &a : out) {
        for (int j = 0; j <= k; ++j) {
            a.push_back(rnd.uniform(-1.0, 1.0));
        }
    }
    return out;
}

/// The shapes the ops are tried on.
inline const std::vector<Dims> kDims = {{1, 1, 1, 0}, {2, 2, 2, 1}, {2, 4, 2, 0}, {3, 3, 3, 2}};

} // namespace test::oracle::nn_poly

// ---------------------------------------  END OF CODE  ---------------------------------------- //
