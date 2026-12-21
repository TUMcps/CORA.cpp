// priv_host - the host form of a polytope and the small predicates the operations share
//
// Syntax:
//           HostH H = priv_host_h(P.constraints());
//           Rows V = priv_polytope_vertices(P);
//           bool full = priv_is_fullspace(P, tol);
//           bool full = priv_is_fullspace(P);
//
// Inputs:
//           P - a single polytope (the host form), any polytope (the predicates)
//           tol - how far a row may be from trivial; optional, default: 0
//
// Outputs:
//           R - the rows of the halfspaces and vertices, whether the set is R^n
//
// See also: priv_compact, priv_vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB reads its matrices as they are

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of a single matrix (rows, cols) on the host.
Rows aux_rows_of(const Tensor &M) {
    const int64_t rows = M.shape()[0], cols = M.shape()[1];
    const std::vector<double> flat = M.data();
    Rows out(static_cast<std::size_t>(rows), Row(static_cast<std::size_t>(cols)));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            out[i][j] = flat[std::size_t(i * cols + j)];
        }
    }
    return out;
}

/// The matrix (rows, cols) of rows, on the backend of `like`.
Tensor aux_matrix(const Tensor &like, const Rows &rows, int64_t cols) {
    std::vector<double> flat;
    for (const Row &row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return Tensor::like(like, flat, {int64_t(rows.size()), cols});
}

/// The largest absolute entry of the matrix.
double aux_max_abs(const Rows &M) {
    double scale = 0.0;
    for (const Row &row : M) {
        for (const double x : row) {
            scale = std::max(scale, std::abs(x));
        }
    }
    return scale;
}

/// Forward elimination of M x = r with the largest entry of the column as pivot; false if a pivot
/// is not larger than pivot_tol times the largest entry of M (scale).
bool aux_eliminate(Rows &M, Row &r, double pivot_tol, double scale) {
    const std::size_t n = r.size();
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t pivot = c;
        for (std::size_t i = c + 1; i < n; ++i) {
            if (std::abs(M[i][c]) > std::abs(M[pivot][c])) {
                pivot = i;
            }
        }
        if (std::abs(M[pivot][c]) <= pivot_tol * scale) {
            return false;
        }
        std::swap(M[c], M[pivot]);
        std::swap(r[c], r[pivot]);
        for (std::size_t i = c + 1; i < n; ++i) {
            const double f = M[i][c] / M[c][c];
            for (std::size_t j = c; j < n; ++j) {
                M[i][j] -= f * M[c][j];
            }
            r[i] -= f * r[c];
        }
    }
    return true;
}

/// The solution x of the upper triangular system M x = r.
Row aux_back_substitute(const Rows &M, const Row &r) {
    const std::size_t n = r.size();
    Row x(n);
    for (std::size_t i = n; i-- > 0;) {
        double sum = r[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            sum -= M[i][j] * x[j];
        }
        x[i] = sum / M[i][i];
    }
    return x;
}

/// Whether a halfspace form has only trivial rows: every row 0 <= b with b >= 0 (up to tol), every
/// equality 0 = 0 (up to tol).
bool aux_trivial_rows(const Polytope &P, double tol) {
    if (!P.is_h_rep()) {
        return false;
    }
    const auto zero = [tol](const Tensor &t) {
        return t.numel() == 0 || t.detach().abs().max().item() <= tol;
    };
    return zero(P.A()) && zero(P.Ae()) && zero(P.be()) &&
           (P.b().numel() == 0 || P.b().detach().min().item() >= -tol);
}

/// Whether a vertex form in 1D has vertices at both infinities: it is R.
bool aux_whole_line(const Polytope &P) {
    if (!(P.is_v_rep() && P.dim() == 1 && P.V().numel() > 0)) {
        return false;
    }
    const Tensor V = P.V().detach();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    return V.min().item() == -kInf && V.max().item() == kInf;
}

/// The vertices of a vertex form: one vertex, or any number in 1D, are minimal; else the ones that
/// are not extreme go.
Rows aux_extreme_vertices(const Polytope &P) {
    Rows points = priv_host_points(P.V());
    if (points.size() <= 1 || P.dim() == 1) {
        return points;
    }
    Rows kept;
    for (const int64_t k : priv_extreme_points(points)) {
        kept.push_back(points[std::size_t(k)]);
    }
    return kept;
}

/// The endpoints of a one-dimensional halfspace form, as points.
Rows aux_endpoints_1d(const HostH &H) {
    bool empty = false;
    const Row v = priv_vertices_1d(H, empty);
    Rows points;
    for (const double x : v) {
        points.push_back({x});
    }
    return points;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Host form ---------------------------------------------------------------------------------------

HostH priv_host_h(const Polytope::Constraints &C) {
    // 1. a batch has no single constraint matrix
    if (C.A.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "a linear program per set: it supports a "
                                        "single polytope, not a batch");
    }
    // 2. the host form, and the dimension
    HostH H;
    H.n = C.A.shape()[1];
    // 3. the inequalities as host numbers
    H.A = aux_rows_of(C.A);
    H.b = C.b.data();
    // 4. the equalities
    H.Ae = aux_rows_of(C.Ae);
    H.be = C.be.data();
    // 5. the host form
    return H;
}

Polytope::Constraints priv_tensors_h(const Tensor &like, const HostH &H) {
    // 1. the rows and offsets as tensors of the backend of `like`
    return {aux_matrix(like, H.A, H.n), Tensor::like(like, H.b, {int64_t(H.b.size())}),
            aux_matrix(like, H.Ae, H.n), Tensor::like(like, H.be, {int64_t(H.be.size())})};
}

Rows priv_host_points(const Tensor &V) {
    // 1. a batch has no single list of points
    if (V.ndim() != 2) {
        CORA_FAIL(Error::not_supported,
                  "the vertices of a batch are not supported by this operation");
    }
    // 2. row k of V (p, n) is the point k
    return aux_rows_of(V);
}

Tensor priv_points_tensor(const Tensor &like, int64_t n, const Rows &points) {
    // 1. the points are the rows of (p, n)
    return aux_matrix(like, points, n);
}

Tensor priv_vector_tensor(const Tensor &like, const Row &values) {
    // 1. the numbers as a vector
    return Tensor::like(like, values, {int64_t(values.size())});
}


// Small linear algebra ----------------------------------------------------------------------------

double priv_dot(const Row &a, const Row &b) {
    // 1. the sum, from zero
    double sum = 0.0;
    // 2. the products added in order
    for (std::size_t k = 0; k < a.size(); ++k) {
        sum += a[k] * b[k];
    }
    // 3. the dot product
    return sum;
}

double priv_norm(const Row &a) { return std::sqrt(priv_dot(a, a)); }

std::optional<Row> priv_solve(Rows M, Row r, double pivot_tol) {
    // 1. the largest entry of M, the scale of the pivots
    const double scale = aux_max_abs(M);
    // 2. forward elimination; a small pivot means no unique solution
    if (!aux_eliminate(M, r, pivot_tol, scale)) {
        return std::nullopt;
    }
    // 3. back substitution
    return aux_back_substitute(M, r);
}


// Predicates --------------------------------------------------------------------------------------

bool priv_is_fullspace(const Polytope &P, double tol) {
    // 1. a halfspace form with only trivial rows is R^n
    if (aux_trivial_rows(P, tol)) {
        return true;
    }
    // 2. in 1D the vertices at both infinities are R
    return aux_whole_line(P);
}

bool priv_has_no_vertices(const Polytope &P) {
    // 1. every member is flagged empty, or a vertex form has no vertex
    return P.empty_mask().all() || (P.is_v_rep() && P.V().size(-2) == 0);
}

bool priv_polytope_is_empty(const Polytope &P) {
    // 1. the mask says it
    if (P.empty_mask().all()) {
        return true;
    }
    // 2. a vertex form is empty without vertices
    if (P.is_v_rep()) {
        return P.V().size(-2) == 0;
    }
    // 3. a halfspace form by the linear programs of its rows
    return priv_is_empty(priv_host_h(P.constraints()));
}

bool priv_polytope_is_bounded(const Polytope &P) {
    // 1. vertices are finite in several dimensions; in 1D a bound can be infinite
    if (P.is_v_rep()) {
        return P.dim() > 1 || P.V().numel() == 0 || P.V().detach().isinf().max().item() == 0.0;
    }
    // 2. a halfspace form is bounded by the programs along the axes
    return priv_is_bounded(priv_host_h(P.constraints()));
}


bool priv_polytope_solver_bounded(const Polytope &P) {
    // 1. vertices are finite in several dimensions; in 1D a bound can be infinite
    if (P.is_v_rep()) {
        return P.dim() > 1 || P.V().numel() == 0 || P.V().detach().isinf().max().item() == 0.0;
    }
    // 2. a halfspace form by the solver along the axes
    return priv_solver_bounded(priv_host_h(P.constraints()));
}


// Vertices ----------------------------------------------------------------------------------------

Rows priv_polytope_vertices(const Polytope &P) {
    // 1. a vertex form: its vertices that are extreme
    if (P.is_v_rep()) {
        return aux_extreme_vertices(P);
    }
    // 2. a halfspace set: the host form
    const HostH H = priv_host_h(P.constraints());
    // 3. in 1D the endpoints
    if (H.n == 1) {
        return aux_endpoints_1d(H);
    }
    // 4. else the enumeration of the vertices
    return priv_vertices(H);
}

void priv_require_enclosable(const Polytope &P, const std::string &target) {
    // 1. the tensor of the polytope, which shows a batch
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    // 2. a batch has no enclosure
    if (like.ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
    // 3. nor has an unbounded set
    if (priv_is_fullspace(P) || !priv_polytope_solver_bounded(P)) {
        CORA_FAIL(Error::special_error,
                  "Polytope is unbounded and can therefore not be enclosed by " + target + ".");
    }
}

Tensor priv_place(const Tensor &M, int64_t N, const std::vector<int64_t> &dims, int axis) {
    // 1. the number of positions the line of M moves to
    const int64_t n = int64_t(dims.size());
    // 2. the source line of each of the N positions: the extra zero line n
    std::vector<int64_t> source(std::size_t(N), n);
    // 3. unless a line of M moves there
    for (int64_t i = 0; i < n; ++i) {
        source[std::size_t(dims[std::size_t(i)])] = i;
    }
    // 4. the numbers of rows and columns of M
    const std::vector<int64_t> shape = M.shape();
    const int64_t rows = shape[shape.size() - 2], cols = shape.back();
    // 5. the zero line that the other positions take
    const Tensor zero = axis == -1 ? zeros_block(M, rows, 1) : zeros_block(M, 1, cols);
    // 6. M with the zero line, its lines taken from the source positions
    return Tensor::concat({M, zero}, axis).take(source, axis);
}


// Hull weights ------------------------------------------------------------------------------------

Polytope::Constraints priv_half_scaled(const Polytope::Constraints &C, int64_t k, bool left) {
    // 1. the rows [M, 0_k, -o/2] or [0_k, M, o/2]
    const auto rows = [k, left](const Tensor &M, const Tensor &o) {
        const Tensor zeros = zeros_block(M, M.shape()[M.ndim() - 2], k);
        const Tensor weight = o.expand_dims(-1) * (left ? -0.5 : 0.5);
        return left ? Tensor::concat({M, zeros, weight}, -1)
                    : Tensor::concat({zeros, M, weight}, -1);
    };
    // 2. the inequalities and the equalities, the offsets halved
    return {rows(C.A, C.b), C.b * 0.5, rows(C.Ae, C.be), C.be * 0.5};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
