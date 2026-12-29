// priv_back_reach_point - see priv_back_reach_point.h
//
// Syntax:
//           std::optional<BackReachRows> s = priv_back_reach_rows(data);
//           std::vector<double> d = priv_back_reach_offsets(s, rho);
//           bool inside = priv_back_reach_holds(s, z);
//
// Inputs:
//           data - the system, the target and the sets
//           rho - the largest magnitude of a box that holds the set
//           z - a point
//
// Outputs:
//           s - the halfspaces after the steps
//           d - the offsets with the error of the normals
//           inside - whether the point satisfies the halfspaces
//
// See also: priv_back_reach_parts, priv_sampled_distance
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", IEEE Transactions on Automatic Control, 2026.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORALean: ContDynamics/LinearSys/Operations/BackReachRowsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/BackReachPointFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_back_reach_point.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"
#include "global/directed_matrix.h"
#include "global/directed_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::add_down;
using cora::detail::add_up;
using cora::detail::div_down;
using cora::detail::MatrixBounds;
using cora::detail::mul_up;
using cora::detail::point_matrix;
using cora::detail::product;
using cora::detail::sub_down;
using cora::detail::sub_up;
using cora::detail::sum_down;
using cora::detail::sum_up;

using Vec = std::vector<double>;


// Sizes of matrices and sets ----------------------------------------------------------------------

/// The sum of the magnitudes of each row of X.
Vec aux_row_norm(const Vec &X, std::size_t rows) {
    Vec r(rows);
    const std::size_t cols = rows > 0 ? X.size() / rows : 0;
    for (std::size_t i = 0; i < rows; ++i) {
        r[i] = sum_up(cols, [&](std::size_t j) { return std::abs(X[i * cols + j]); });
    }
    return r;
}

/// The largest entry, at least 0.
double aux_largest(const Vec &v) {
    double m = 0;
    for (const double x : v) {
        m = std::max(m, x);
    }
    return m;
}

/// The largest magnitude of the points of a set.
double aux_size(const MappedSet &S, std::size_t n) {
    const std::size_t m = S.c.size();
    Vec reach = aux_row_norm(S.G, m);
    for (std::size_t j = 0; j < m; ++j) {
        reach[j] = add_up(std::abs(S.c[j]), reach[j]);
    }
    return mul_up(aux_largest(aux_row_norm(S.B, n)), aux_largest(reach));
}

/// h^2/8 a^2 e^{h a} for a = |A|, by e^x <= (1 - x/256)^-256; empty for h a >= 256.
std::optional<double> aux_bend(const Vec &A, std::size_t n, double h) {
    const double x = mul_up(h, aux_largest(aux_row_norm(A, n)));
    const double y = sub_down(1, x * 0x1p-8);
    if (!(add_up(0, 0x1p-64) <= y)) {
        return std::nullopt;
    }
    double e = -div_down(-1, y);
    for (int i = 0; i < 8; ++i) {
        e = mul_up(e, e);
    }
    return mul_up(mul_up(x, x), e) * 0.125;
}


// A step ------------------------------------------------------------------------------------------

/// A step: its matrices, the errors of their rows, the bend, and the sizes of the sets.
struct Step {
    MatrixBounds M, T;
    double delta, gamma, h, grow_M, grow_T, size_U, size_W;
};


// The input and the disturbance -------------------------------------------------------------------

/// What the input takes off the rows V, whose errors are zeta, at least.
Vec aux_input_gain(const MatrixBounds &V, const Vec &zeta, const MappedSet &U, double size) {
    const MatrixBounds c = product(V, point_matrix(U.c, U.c.size()));
    const MatrixBounds G = product(V, point_matrix(U.G, U.c.size()));
    Vec rho(V.rows);
    for (std::size_t i = 0; i < V.rows; ++i) {
        const double generators = sum_down(G.cols, [&](std::size_t g) {
            const std::size_t e = i * G.cols + g;
            return std::max({0.0, G.lo[e], -G.hi[e]});
        });
        rho[i] = sub_down(add_down(c.lo[i], generators), mul_up(zeta[i], size));
    }
    return rho;
}

/// The largest value of -L w over the disturbances w, for rows L with the errors eta.
Vec aux_disturbance(const Vec &L, const Vec &eta, const MappedSet &W, double size) {
    const std::size_t k = eta.size(), n = L.size() / k;
    const MatrixBounds V = product(point_matrix(L, k), point_matrix(W.B, n));
    const MatrixBounds c = product(V, point_matrix(W.c, W.c.size()));
    const MatrixBounds G = product(V, point_matrix(W.G, W.c.size()));
    Vec s(k);
    for (std::size_t i = 0; i < k; ++i) {
        const double generators = sum_up(G.cols, [&](std::size_t g) {
            const std::size_t e = i * G.cols + g;
            return std::max(std::abs(G.lo[e]), std::abs(G.hi[e]));
        });
        s[i] = add_up(add_up(-c.lo[i], generators), mul_up(eta[i], size));
    }
    return s;
}

/// The error of the row i of a product with a matrix whose rows are at most `grow`.
double aux_error(const Vec &length, const BackReachRows &s, const Step &step, double grow,
                 std::size_t i) {
    return add_up(mul_up(length[i], step.delta), mul_up(s.spread[i], grow));
}

/// One more step of the halfspaces.
BackReachRows aux_next(const BackReachRows &s, const Step &step, const BackReachData &data) {
    const std::size_t k = s.spread.size(), n = s.normal.size() / k;
    const Vec length = aux_row_norm(s.normal, k);
    const MatrixBounds L = point_matrix(s.normal, k), P = product(L, step.M);
    // 1. the next normals and their error, and that of the rows of the input
    BackReachRows next{P.lo, Vec(k), Vec(k)};
    Vec zeta(k);
    for (std::size_t i = 0; i < k; ++i) {
        const double rounding =
            sum_up(n, [&](std::size_t j) { return sub_up(P.hi[i * n + j], P.lo[i * n + j]); });
        next.spread[i] = add_up(add_up(rounding, mul_up(length[i], step.delta)),
                                mul_up(s.spread[i], step.grow_M));
        zeta[i] = aux_error(length, s, step, step.grow_T, i);
    }
    // 2. the input, and the disturbance at both ends of the step
    const MatrixBounds V = product(product(L, step.T), point_matrix(data.U.B, n));
    const Vec rho = aux_input_gain(V, zeta, data.U, step.size_U);
    const Vec w0 = aux_disturbance(s.normal, s.spread, data.W, step.size_W),
              w1 = aux_disturbance(next.normal, next.spread, data.W, step.size_W);
    // 3. the offsets, with the bend between the ends
    for (std::size_t i = 0; i < k; ++i) {
        const double bend = mul_up(mul_up(step.gamma, add_up(length[i], s.spread[i])), step.size_W);
        const double J = add_up(std::max(w0[i], w1[i]), bend);
        next.offset[i] = add_up(sub_up(s.offset[i], rho[i]), mul_up(step.h, J));
    }
    return next;
}

/// The value of the normal i at the point z, rounded up.
double aux_value(const BackReachRows &s, const Vec &z, std::size_t i) {
    const double *N = s.normal.data() + i * z.size();
    return sum_up(z.size(), [&](std::size_t j) { return mul_up(N[j], z[j]); });
}

/// Whether every value is finite.
bool aux_finite(const Vec &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

/// The matrices of a step and their proven errors; empty without them.
std::optional<Step> aux_step(const BackReachData &data) {
    const std::size_t n = std::size_t(data.A.size(0));
    const std::optional<double> d =
        priv_sampled_distance(data.A, data.A.eye_like(data.A.size(0)), data.time_step,
                              Tensor::concat({data.M, data.T}, 1));
    const std::optional<double> gamma = aux_bend(data.A.data(), n, data.time_step);
    if (!d || !gamma) {
        return std::nullopt;
    }
    const Vec M = data.M.data(), T = data.T.data();
    // the 1-norm of a row of errors
    const double delta = sum_up(n, [&](std::size_t) { return *d; });
    return Step{point_matrix(M, n),
                point_matrix(T, n),
                delta,
                *gamma,
                data.time_step,
                add_up(aux_largest(aux_row_norm(M, n)), delta),
                add_up(aux_largest(aux_row_norm(T, n)), delta),
                aux_size(data.U, n),
                aux_size(data.W, n)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<BackReachRows> priv_back_reach_rows(const BackReachData &data) {
    // 1. the matrices of a step
    const std::optional<Step> step = aux_step(data);
    // 2. without their proven distance there is no proof
    if (!step) {
        return std::nullopt;
    }
    // 3. the target
    BackReachRows s{data.C, Vec(data.d.size(), 0.0), data.d};
    // 4. the steps from it
    for (int64_t k = 0; k < data.steps; ++k) {
        s = aux_next(s, *step, data);
    }
    // 5. nothing is proven of numbers that are not finite
    const bool finite = aux_finite(s.normal) && aux_finite(s.spread) && aux_finite(s.offset);
    return finite ? std::optional<BackReachRows>(std::move(s)) : std::nullopt;
}

std::vector<double> priv_back_reach_offsets(const BackReachRows &s, double rho) {
    // 1. three times the box
    const double beta = add_up(add_up(rho, rho), rho);
    std::vector<double> d = s.offset;
    // 2. the error of the normals over it
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = add_up(d[i], mul_up(s.spread[i], beta));
    }
    // 3. the offsets
    return d;
}

bool priv_back_reach_holds(const BackReachRows &s, const std::vector<double> &z) {
    // 1. every halfspace, its value rounded up
    for (std::size_t i = 0; i < s.offset.size(); ++i) {
        if (!(aux_value(s, z, i) <= s.offset[i])) {
            return false;
        }
    }
    // 2. all hold
    return true;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
