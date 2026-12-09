// center - a point near the middle of a polytope
//
// Method "chebyshev" is the center of the largest ball in the set, from the halfspaces (a linear
// program; for equalities alone their solution). Method "avg" is the mean of the extreme vertices.
// R^n gives the origin. The empty set, a set whose Chebyshev radius is unbounded, and a set whose
// equalities leave a freedom give NaN. In one dimension the result is the middle of the two
// vertices. Not a batch, except for "avg" of the vertices of a single set.
//
// Syntax:
//           c = P.center();
//           c = P.center(method);
//
// Inputs:
//           P - polytope of dimension n
//           method - how the center is chosen:
//             "chebyshev" (default)   the center of the largest inscribed ball
//             "avg"                   the mean of the extreme vertices
//
// Outputs:
//           c - the point (n)
//
// See also: interval, Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Pieces of the center ----------------------------------------------------------------------------

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// The tensor of the numbers as a point (n) on the backend of the polytope's data.
Tensor aux_column(const Polytope &P, const Row &values) {
    return priv_vector_tensor(P.is_h_rep() ? P.A() : P.V(), values);
}

/// The center of the empty set: NaN, as the empty interval's.
Tensor aux_none(const Polytope &P) { return aux_column(P, Row(std::size_t(P.dim()), kNaN)); }

/// The center of a one-dimensional polytope from its vertices: the vertex, the middle of two, NaN
/// if one is infinite, nothing if there is none.
Tensor aux_center_1d(const Polytope &P) {
    Row v;
    if (P.is_v_rep()) {
        for (const Row &point : priv_host_points(P.V())) {
            v.push_back(point[0]);
        }
    } else {
        bool empty = false;
        v = priv_vertices_1d(priv_host_h(P.constraints()), empty);
    }
    if (v.empty()) {
        return aux_none(P);
    }
    if (v.size() == 1) {
        return aux_column(P, {v[0]});
    }
    if (std::isinf(v[0]) || std::isinf(v[1])) {
        return aux_column(P, {kNaN});
    }
    return aux_column(P, {(v[0] + v[1]) / 2.0});
}

/// The mean of the extreme vertices.
Tensor aux_center_avg(const Polytope &P) {
    if (P.is_v_rep()) {
        const Rows points = priv_host_points(P.V());
        // of several vertices only the extreme ones count
        const Tensor V = points.size() > 1 ? P.V().take(priv_extreme_points(points), -2) : P.V();
        return V.mean(-2);
    }
    const Rows vertices = priv_polytope_vertices(P);
    const int64_t n = P.dim();
    if (vertices.empty()) {
        return aux_none(P);
    }
    Row mean(std::size_t(n), 0.0);
    for (const Row &v : vertices) {
        for (int64_t i = 0; i < n; ++i) {
            mean[std::size_t(i)] += v[std::size_t(i)];
        }
    }
    for (double &x : mean) {
        x /= double(vertices.size());
    }
    return aux_column(P, mean);
}

/// The solution of the equalities alone: the point if there is exactly one, NaN if they leave a
/// freedom, nothing if they contradict each other (by elimination with partial pivoting).
std::optional<Row> aux_equalities_only(const HostH &H) {
    Rows M = H.Ae;
    Row r = H.be;
    const std::size_t rows = M.size(), n = std::size_t(H.n);
    double scale = 1.0;
    for (const Row &row : M) {
        for (const double x : row) {
            scale = std::max(scale, std::abs(x));
        }
    }
    // eliminate column by column with partial pivoting
    std::vector<std::size_t> pivot_column;
    std::size_t done = 0;
    for (std::size_t c = 0; c < n && done < rows; ++c) {
        std::size_t pivot = done;
        for (std::size_t i = done + 1; i < rows; ++i) {
            if (std::abs(M[i][c]) > std::abs(M[pivot][c])) {
                pivot = i;
            }
        }
        if (std::abs(M[pivot][c]) <= numerics::kPolytopeRank * scale) {
            continue;
        }
        std::swap(M[done], M[pivot]);
        std::swap(r[done], r[pivot]);
        for (std::size_t i = 0; i < rows; ++i) {
            if (i == done) {
                continue;
            }
            const double f = M[i][c] / M[done][c];
            for (std::size_t j = 0; j < n; ++j) {
                M[i][j] -= f * M[done][j];
            }
            // eliminate the pivot column from the other rows
            r[i] -= f * r[done];
        }
        pivot_column.push_back(c);
        ++done;
    }
    // a row without coefficients but with an offset contradicts the others
    for (std::size_t i = done; i < rows; ++i) {
        if (std::abs(r[i]) > numerics::kPolytopeRank * scale) {
            return std::nullopt;
        }
    }
    if (done < n) {
        return Row(n, kNaN);
    }
    Row x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[pivot_column[i]] = r[i] / M[i][pivot_column[i]];
    }
    return x;
}

/// The Chebyshev center of the halfspaces of P: the point, NaN, or nothing for the empty set.
Tensor aux_center_chebyshev(const Polytope &P) {
    const HostH H = priv_host_h(P.constraints());
    const std::optional<Row> c =
        H.A.empty() && !H.Ae.empty() ? aux_equalities_only(H) : priv_chebyshev_center(H);
    if (!c) {
        return aux_none(P);
    }
    return aux_column(P, *c);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::center are wrong.
void aux_check_inputs(const std::string &method) {
    if (!(method == "chebyshev" || method == "avg")) {
        CORA_FAIL(Error::wrong_value,
                  "center: the method must be 'chebyshev' or 'avg', got '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The center --------------------------------------------------------------------------------------

Tensor Polytope::center_impl() const { return center("chebyshev"); }

Tensor Polytope::center(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the backend
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 2. dimension
    const int64_t n = dim();
    // 3. R^n has the origin as its center, a set without vertices none
    if (priv_is_fullspace(*this)) {
        return like.zeros_like({n});
    }

    // 4. no vertices: no center
    if (priv_has_no_vertices(*this)) {
        return aux_none(*this);
    }
    // 5. in 1D the middle of the bounds
    if (n == 1) {
        return aux_center_1d(*this);
    }
    // 6. the average or the Chebyshev center
    return method == "avg" ? aux_center_avg(*this) : aux_center_chebyshev(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
