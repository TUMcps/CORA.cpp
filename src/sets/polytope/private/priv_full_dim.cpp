// priv_full_dim - full dimension of a polytope up to a tolerance, its span, and halfspaces
//
// Numerical answers: a vertex polytope is full-dimensional if its centered vertices have rank n,
// where singular values up to tol times the largest (or within the rounding of the vertices) count
// as zero. A one-dimensional halfspace set is if it has two vertices (one at infinity counts). A
// halfspace set without equalities is if no pair of opposite rows is flat or empty and the largest
// slack of all rows is positive: half the solver's slack is checked at its point in exact
// arithmetic where the answers are checked (linprog_checked). The subspace of a halfspace set (a
// basis of the directions of the affine hull) is found by one linear program per axis and step.
// priv_polytope_full_dim_halfspaces is that test for halfspaces of any dimension. Not a batch.
//
// Syntax:
//           bool res = priv_polytope_full_dim_tolerance(P, tol);
//           bool res = priv_polytope_full_dim_halfspaces(P, tol);
//           [res, X] = P.is_full_dim_subspace(tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           tol - the rank tolerance and that of flat opposite rows
//
// Outputs:
//           res - whether the interior is nonempty
//           X - a basis (n, k) of the span of the set: the identity if res, else k < n columns
//
// See also: Polytope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA.cpp: coracpp/polytope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <vector>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The halfspace tests -----------------------------------------------------------------------------

/// The vertices of a one-dimensional set as numbers: none if empty.
Row aux_vertices_1d(const Polytope &P) {
    bool empty = false;
    return priv_vertices_1d(priv_host_h(P.constraints()), empty);
}

/// Whether the rows have an anti-parallel pair that is flat or empty (a test on the
/// normalized rows): a x <= b and -a x <= c with -c >= b.
bool aux_flat_pair(HostH H, double tol) {
    priv_normalize_rows(H);
    for (std::size_t r = 0; r < H.A.size(); ++r) {
        for (std::size_t c = 0; c < r; ++c) {
            if (!within_tol(priv_dot(H.A[r], H.A[c]), -1.0, machine_eps())) {
                continue;
            }
            if (-H.b[c] > H.b[r] || within_tol(-H.b[c], H.b[r], tol)) {
                return true;
            }
        }
    }
    return false;
}

/// Whether every row keeps the slack s at x: a_i'x + s <= b_i in exact arithmetic.
bool aux_slack_holds(const HostH &H, const Row &x, double s) {
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        ExactRational lhs = ExactRational::from_double(s);
        for (std::size_t j = 0; j < x.size(); ++j) {
            lhs = lhs + ExactRational::from_double(H.A[i][j]) * ExactRational::from_double(x[j]);
        }
        if (!(lhs <= ExactRational::from_double(H.b[i]))) {
            return false;
        }
    }
    return true;
}

/// Whether a halfspace set without equalities has an interior: the largest common slack t <= limit
/// of A x + t <= b is positive, proved (linprog_checked) by half the solver's slack at its point x
/// in exact arithmetic. Where the solver finds no bound on t, the limit 1 gives the point.
bool aux_slack_positive(const HostH &H, double limit = kInf) {
    LinProg lp;
    lp.n = int(H.n + 1);
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.f[std::size_t(H.n)] = -1.0;
    for (Row row : H.A) {
        row.push_back(1.0);
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    }
    lp.bineq = H.b;
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.lb[std::size_t(H.n)] = 0.0;
    lp.ub.assign(std::size_t(lp.n), kInf);
    lp.ub[std::size_t(H.n)] = limit;
    const LinProgResult r = linprog(lp);
    // no bound on the slack: a point with the slack 1 shows it
    if (r.status == LinProgResult::Status::unbounded) {
        return limit == kInf && aux_slack_positive(H, 1.0);
    }
    if (r.status != LinProgResult::Status::optimal) {
        return false;
    }
    // a slack beyond the tolerance, half of it kept by every row at the solver's point
    const Row x(r.x.begin(), r.x.begin() + std::ptrdiff_t(H.n));
    return !within_tol(0.0, r.fval, numerics::kPolytopeFullDim) && r.fval < 0.0 &&
           (!linprog_checked() || aux_slack_holds(H, x, -0.5 * r.fval));
}


// The subspace ------------------------------------------------------------------------------------

/// The farthest the set reaches along +-e_i in the part orthogonal to the span X, and where: the
/// halfspaces in the variables (x, lambda) with z = x + X lambda and X'x = 0;
/// none if every extent is zero.
std::optional<Row> aux_perpendicular_extent(const HostH &H, const Rows &X) {
    const std::size_t n = std::size_t(H.n), k = X.size();
    HostH ext{H.n + int64_t(k), {}, H.b, {}, H.be};
    const auto widen = [&](const Row &a) {
        Row row = a;
        for (const Row &column : X) {
            row.push_back(priv_dot(a, column));
        }
        return row;
    };
    for (const Row &a : H.A) {
        ext.A.push_back(widen(a));
    }
    for (const Row &a : H.Ae) {
        ext.Ae.push_back(widen(a));
    }
    for (const Row &column : X) {
        Row row = column;
        row.resize(n + k, 0.0);
        ext.Ae.push_back(row);
        ext.be.push_back(0.0);
    }
    // the extent along every signed axis, by one program each
    double best = 0.0;
    std::optional<Row> maximizer;
    for (std::size_t i = 0; i < 2 * n; ++i) {
        Row y(n + k, 0.0);
        y[i % n] = i < n ? 1.0 : -1.0;
        Support s = priv_support(ext, y, true);
        // an unbounded extent: fix the value 1 of the objective to get a point
        if (s.status == Support::Status::unbounded) {
            HostH fixed = ext;
            fixed.Ae.push_back(y);
            fixed.be.push_back(1.0);
            s = priv_support(fixed, y, true);
            s.value = kInf;
        }
        if (s.status == Support::Status::infeasible || s.value <= best) {
            continue;
        }
        best = s.value;
        maximizer = Row(s.x.begin(), s.x.begin() + std::ptrdiff_t(n));
    }
    return maximizer;
}

/// The affine span of a nonempty set: shift to a point of
/// the set, then add the direction of the farthest extent orthogonal to the span so far.
Rows aux_halfspace_span(const Polytope &P) {
    HostH H = priv_host_h(P.constraints());
    const std::optional<Row> x0 = priv_chebyshev_center(H);
    if (!x0 || std::isnan((*x0)[0])) {
        return {};
    }
    // the set shifted by -x0: the offsets lose A x0
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        H.b[i] -= priv_dot(H.A[i], *x0);
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        H.be[i] -= priv_dot(H.Ae[i], *x0);
    }
    Rows span;
    for (int64_t i = 0; i < H.n; ++i) {
        const std::optional<Row> x = aux_perpendicular_extent(H, span);
        double largest = 0.0;
        if (x) {
            for (const double v : *x) {
                largest = std::max(largest, std::abs(v));
            }
        }
        if (largest <= numerics::kPolytopeSubspace) {
            break;
        }
        const double norm = priv_norm(*x);
        Row unit = *x;
        for (double &v : unit) {
            v /= norm;
        }
        span.push_back(unit);
    }
    return span;
}


// The vertex form ---------------------------------------------------------------------------------

/// The number of singular values of the centered vertices (n, p) that count: above tol times the
/// largest, and above what rounding the vertices V leaves of the mean.
int64_t aux_spread_rank(const Tensor &V, const Tensor &centered, double tol) {
    if (centered.numel() == 0) {
        return 0;
    }
    const std::vector<double> s = centered.svd()[1].data();
    const double rounding =
        16.0 * machine_eps(V.dtype()) * V.abs().max().item() * std::sqrt(double(V.shape()[1]));
    int64_t rank = 0;
    for (const double v : s) {
        rank += v > tol * s[0] && v > rounding ? 1 : 0;
    }
    return rank;
}

/// The basis of the span of the centered vertices: the left singular
/// vectors of the nonzero singular values; the vertices as columns (n, p).
std::pair<bool, Tensor> aux_vertex_span(const Tensor &vertices, double tol) {
    const Tensor V = vertices.matrix_transpose();
    const int64_t n = V.shape()[0];
    // a line has an interior if its two ends differ (an end at infinity does)
    if (n == 1) {
        const bool full = V.numel() > 0 && !within_tol(V.min().item(), V.max().item(), tol);
        return {full, full ? identity_block(V, 1) : zeros_block(V, 1, 0)};
    }
    const Tensor centered = V - V.mean(-1, true);
    const int64_t rank = aux_spread_rank(V, centered, tol);
    if (rank == n) {
        return {true, identity_block(V, n)};
    }
    if (rank == 0) {
        return {false, zeros_block(V, n, 0)};
    }
    return {false, centered.svd()[0].slice(-1, 0, rank)};
}


// Steps -------------------------------------------------------------------------------------------

/// The span of a one-dimensional set in halfspace form: two vertices (or a half-line) have an
/// interior, a point or nothing has none.
std::pair<bool, Tensor> aux_span_1d(const Polytope &P) {
    const bool full = aux_vertices_1d(P).size() == 2;
    return {full, full ? identity_block(P.A(), 1) : zeros_block(P.A(), 1, 0)};
}

/// The span of a set of two and more dimensions in halfspace form: none if empty, else the basis
/// of its affine span.
std::pair<bool, Tensor> aux_span_halfspaces(const Polytope &P) {
    const int64_t n = P.dim();
    if (priv_polytope_is_empty(P)) {
        return {false, zeros_block(P.A(), n, 0)};
    }
    const Rows span = aux_halfspace_span(P);
    if (int64_t(span.size()) == n) {
        return {true, identity_block(P.A(), n)};
    }
    // the vectors of the span are the columns of the basis
    return {false, priv_points_tensor(P.A(), n, span).matrix_transpose()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::is_full_dim_subspace are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &like) {
    check_tol(tol_arg, like.dtype());
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_polytope_full_dim_tolerance(const Polytope &P, double tol) {
    // 1. vertices and lines: by the subspace
    if (P.is_v_rep() || P.dim() == 1) {
        return P.is_full_dim_subspace(tol).first;
    }
    // 2. the halfspaces
    return priv_polytope_full_dim_halfspaces(P, tol);
}

bool priv_polytope_full_dim_tolerance(const Polytope &P) {
    // 1. at the default tolerance
    return priv_polytope_full_dim_tolerance(
        P, resolve_tol(std::nullopt, (P.is_h_rep() ? P.A() : P.V()).dtype()));
}

bool priv_polytope_full_dim_halfspaces(const Polytope &P, double tol) {
    // 1. the halfspaces
    const HostH H = priv_host_h(P.constraints());
    // 2. equalities leave no interior; else opposite rows must not touch and some slack must remain
    return H.Ae.empty() && !aux_flat_pair(H, tol) && aux_slack_positive(H);
}

std::pair<bool, Tensor> Polytope::is_full_dim_subspace(Tol tol_arg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(tol_arg, is_h_rep() ? A_ : V_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. the vertices
    if (is_v_rep()) {
        return aux_vertex_span(V_, tol);
    }
    // 3. in 1D the vertices of the halfspaces
    if (dim() == 1) {
        return aux_span_1d(*this);
    }
    // 4. else the span of the halfspaces
    return aux_span_halfspaces(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
