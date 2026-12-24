// polytope_programs_oracle_testing - random polytopes for the oracle tests of the linear programs
//
// Bounded polytopes (a box and random rows, equalities too), unbounded, empty (opposite
// halfspaces, a row 0 <= b with b < 0), lower-dimensional (equalities) and without rows.
//
// Syntax:
//           for (const PolytopeCase &c : test::oracle::polytope_cases(rnd, n)) { ... }
//
// See also: oracle_testing.h, test_lean_polytope_programs.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace test::oracle {

using cora::sets::HostH;
using cora::sets::Row;
using cora::sets::Rows;
inline constexpr double kInf = std::numeric_limits<double>::infinity();

/// A polytope on the host and for the oracle.
struct PolytopeCase {
    HostH H;
    lean::HalfspaceData P;
};

/// The case of the rows (each of n numbers) and the offsets.
inline PolytopeCase polytope_case(int64_t n, const Rows &A, const Row &b, const Rows &Ae = {},
                                  const Row &be = {}) {
    PolytopeCase c;
    c.H = {n, A, b, Ae, be};
    c.P = {n, A, b, Ae, be};
    return c;
}

/// The polytope of the halfspaces and equalities of rows (at least one halfspace).
inline cora::sets::Polytope box_polytope(const cora::sets::HostH &H) {
    const auto matrix = [&](const cora::sets::Rows &rows) {
        std::vector<double> data;
        for (const cora::sets::Row &r : rows) {
            data.insert(data.end(), r.begin(), r.end());
        }
        return cora::Tensor::from_data(data, {int64_t(rows.size()), H.n});
    };
    return {matrix(H.A), cora::Tensor::from_data(H.b, {int64_t(H.b.size())}), matrix(H.Ae),
            cora::Tensor::from_data(H.be, {int64_t(H.be.size())})};
}

/// n numbers.
inline Row random_row(Random &rnd, int64_t n) {
    Row r(std::size_t(n), 0.0);
    for (double &x : r) {
        x = rnd.scalar();
    }
    return r;
}

/// The unit row of the axis j with the sign.
inline Row axis_row(int64_t n, int64_t j, double sign) {
    Row r(std::size_t(n), 0.0);
    r[std::size_t(j)] = sign;
    return r;
}

/// A bounded polytope around a point: the sides of a box, random rows through a slack, and p
/// equalities that the point satisfies.
inline PolytopeCase bounded_case(Random &rnd, int64_t n, int64_t extra, int64_t p) {
    const Row x0 = random_row(rnd, n);
    Rows A, Ae;
    Row b, be;
    for (int64_t j = 0; j < n; ++j) {
        for (const double sign : {1.0, -1.0}) {
            A.push_back(axis_row(n, j, sign));
            b.push_back(sign * x0[std::size_t(j)] + rnd.uniform(0.5, 2.0));
        }
    }
    for (int64_t i = 0; i < extra + p; ++i) {
        const Row a = random_row(rnd, n);
        double value = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            value += a[std::size_t(j)] * x0[std::size_t(j)];
        }
        if (i < extra) {
            A.push_back(a);
            b.push_back(value + rnd.uniform(0.0, 1.0));
        } else {
            Ae.push_back(a);
            be.push_back(value);
        }
    }
    return polytope_case(n, A, b, Ae, be);
}

/// The polytopes of n dimensions of the kinds above.
inline std::vector<PolytopeCase> polytope_cases(Random &rnd, int64_t n) {
    std::vector<PolytopeCase> cases;
    cases.push_back(bounded_case(rnd, n, 0, 0));
    cases.push_back(bounded_case(rnd, n, 3, 0));
    if (n >= 2) {
        cases.push_back(bounded_case(rnd, n, 2, 1));
    }
    // unbounded: a few random rows, a single halfspace
    Rows A;
    Row b;
    for (int64_t i = 0; i < n; ++i) {
        A.push_back(random_row(rnd, n));
        b.push_back(rnd.uniform(0.5, 2.0));
    }
    cases.push_back(polytope_case(n, A, b));
    cases.push_back(polytope_case(n, {axis_row(n, 0, 1.0)}, {1.0}));
    // empty: opposite halfspaces, a row 0 <= b with b < 0, an equality 0 = 1
    cases.push_back(polytope_case(n, {axis_row(n, 0, 1.0), axis_row(n, 0, -1.0)}, {-1.0, -1.0}));
    cases.push_back(polytope_case(n, {Row(std::size_t(n), 0.0)}, {-1.0}));
    cases.push_back(
        polytope_case(n, {axis_row(n, 0, 1.0)}, {1.0}, {Row(std::size_t(n), 0.0)}, {1.0}));
    // zero rows: 0 <= 0 and 0 = 0 hold, 0 = -1 does not
    const Row zero(std::size_t(n), 0.0);
    cases.push_back(polytope_case(n, {axis_row(n, 0, 1.0), zero}, {1.0, 0.0}, {zero}, {0.0}));
    cases.push_back(polytope_case(n, {axis_row(n, 0, 1.0)}, {1.0}, {zero}, {-1.0}));
    // a point: equalities that fix every coordinate
    Rows Ae;
    Row be;
    for (int64_t j = 0; j < n; ++j) {
        Ae.push_back(axis_row(n, j, 1.0));
        be.push_back(rnd.scalar());
    }
    cases.push_back(polytope_case(n, {}, {}, Ae, be));
    // no rows
    cases.push_back(polytope_case(n, {}, {}));
    return cases;
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
