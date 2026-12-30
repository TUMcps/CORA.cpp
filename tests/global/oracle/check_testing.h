// check_testing - what the tests of the oracle's checks of an answer share
//
// CORA.cpp computes a decomposition or solves a program; the oracle checks its answer exactly, with
// the witnesses found here.
//
// Syntax:
//           yes(what, "ellipsoid.checkRadius", request);
//           no(what, "ellipsoid.checkRadius", wrong_request);
//
// See also: oracle_testing.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace test::oracle::check_answer {

using cora::Json;
using cora::Tensor;

/// The tolerance of the checks.
constexpr double kTol = 1e-8;

/// The verdict of the op at the dtype nearest.
inline bool verdict(const std::string &op, Json request) {
    request.set("op", op).set("dtype", "nearest");
    return cora::lean::call(request).at("value").boolean;
}

/// The check says yes.
inline void yes(const std::string &what, const std::string &op, const Json &request) {
    test::check(verdict(op, request), what + ": " + op + " refuses the answer");
}

/// The check says no: the answer of the request is wrong.
inline void no(const std::string &what, const std::string &op, const Json &request) {
    test::check(!verdict(op, request), what + ": " + op + " accepts a wrong answer");
}

/// A number on the wire.
inline Json num(double x) { return cora::lean::wire_scalar(x); }

/// The entries of a vector on the wire.
inline Json vec(const Tensor &v) { return cora::lean::wire_scalars(v.data()); }
inline Json vec(const std::vector<double> &v) { return cora::lean::wire_scalars(v); }

/// The rows of a matrix (m, n) on the wire.
inline Json rows(const Tensor &M) {
    const int64_t m = M.size(0), n = M.size(1);
    const std::vector<double> data = M.data();
    std::vector<std::vector<double>> out;
    out.reserve(std::size_t(m));
    for (int64_t i = 0; i < m; ++i) {
        out.emplace_back(data.begin() + i * n, data.begin() + (i + 1) * n);
    }
    return cora::lean::wire_rows(out);
}

/// The request of an op of dimension n.
inline Json request(int64_t n) { return Json::object().set("n", Json(n)).set("tol", num(kTol)); }

/// x with A x = b by elimination with pivots; A is (k, k), in rows.
inline std::vector<double> solve(std::vector<std::vector<double>> A, std::vector<double> b) {
    const std::size_t k = b.size();
    for (std::size_t c = 0; c < k; ++c) {
        std::size_t p = c;
        for (std::size_t i = c + 1; i < k; ++i) {
            if (std::abs(A[i][c]) > std::abs(A[p][c])) {
                p = i;
            }
        }
        std::swap(A[p], A[c]);
        std::swap(b[p], b[c]);
        for (std::size_t i = 0; i < k; ++i) {
            if (i == c || A[c][c] == 0.0) {
                continue;
            }
            const double f = A[i][c] / A[c][c];
            for (std::size_t j = c; j < k; ++j) {
                A[i][j] -= f * A[c][j];
            }
            b[i] -= f * b[c];
        }
    }
    for (std::size_t c = 0; c < k; ++c) {
        b[c] = A[c][c] == 0.0 ? 0.0 : b[c] / A[c][c];
    }
    return b;
}

/// The scalar product.
inline double dot(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

} // namespace test::oracle::check_answer

// ---------------------------------------  END OF CODE  ---------------------------------------- //
