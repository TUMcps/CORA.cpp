// priv_inner_cut - see priv_inner.h
//
// The start polytope C x <= d is mapped by x -> M (x - x*) + c and loses the box [-r, r] of the
// error: normals N = C K, K the inverse of M, and offsets d - C x* + N c - |N| r, each rounded so
// that no state is added. The error is the box of the step and the proven distance of M to the
// exact exponential over the box of the start set. The offsets then lose |C K - N| q and
// |C|_1 |I - K M| w over the box Y of the polytope, q the reach of Y and w that of its preimages.
//
// Syntax:
//           std::optional<InnerCut> cut = priv_inner_cut(data);
//           bool sound = priv_inner_correct(data, Y, *cut);
//
// Inputs:
//           data - the matrices, the start polytope, its box, x* and the error of the step
//           Y - the box of the polytope cut.normal y <= cut.offset0
//
// Outputs:
//           cut - the polytope; empty if e^{A dt} has no enclosure
//           sound - whether K is near enough to the inverse of M; then cut.offset holds the offsets
//
// See also: priv_lin_reach_inner, priv_sampled_distance
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", L-CSS 2024.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReachInner.m
// CORALean: ContDynamics/NonlinearSys/Operations/InnerCutFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_sampled_distance.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"
#include "global/directed_matrix.h"
#include "global/directed_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using cora::detail::add_down;
using cora::detail::add_up;
using cora::detail::MatrixBounds;
using cora::detail::mul_down;
using cora::detail::mul_up;
using cora::detail::point_matrix;
using cora::detail::product;
using cora::detail::sub_down;
using cora::detail::sub_up;
using cora::detail::sum_down;
using cora::detail::sum_up;


// Bounds ------------------------------------------------------------------------------------------

/// A bound of |x - c| for x between lo and hi.
double aux_reach(double lo, double hi, double c) {
    return std::max(std::abs(sub_up(hi, c)), std::abs(sub_up(c, lo)));
}

/// The bounds of the product of the matrices A (rows, n) and B (n, n), row by row.
MatrixBounds aux_product(const Vec &A, const Vec &B, std::size_t n) {
    return product(point_matrix(A, A.size() / n), point_matrix(B, n));
}

/// The largest row sum of f(i, j) over the n rows and columns, at least 0.
template <class F>
double aux_row_norm(std::size_t n, const F &f) {
    double out = 0;
    for (std::size_t i = 0; i < n; ++i) {
        out = std::max(out, sum_up(n, [&](std::size_t j) { return f(i, j); }));
    }
    return out;
}

/// The box of a zonotope, rounded outward.
Box aux_box(const sets::Zonotope &Z) {
    const Vec c = Z.center().data(), G = Z.generators().data();
    const std::size_t n = c.size(), m = n > 0 ? G.size() / n : 0;
    Box b{Vec(n), Vec(n)};
    for (std::size_t i = 0; i < n; ++i) {
        const double r = sum_up(m, [&](std::size_t j) { return std::abs(G[j * n + i]); });
        b.lo[i] = sub_down(c[i], r);
        b.hi[i] = add_up(c[i], r);
    }
    return b;
}


// The polytope ------------------------------------------------------------------------------------

/// The center of the error and its radius: the box Z of the step and delta over the start box.
void aux_error(const InnerCutData &p, double delta, InnerCut &cut) {
    const std::size_t n = p.xs.size();
    const Box Z = aux_box(p.error);
    const double s =
        sum_up(n, [&](std::size_t j) { return aux_reach(p.X.lo[j], p.X.hi[j], p.xs[j]); });
    cut.center.resize(n);
    cut.radius.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        cut.center[j] = 0.5 * add_up(Z.lo[j], Z.hi[j]);
        cut.radius[j] = add_up(aux_reach(Z.lo[j], Z.hi[j], cut.center[j]), mul_up(delta, s));
    }
}

/// d - C x* + N c - |N| r for the row i, rounded down.
double aux_offset(const InnerCutData &p, const InnerCut &cut, std::size_t i) {
    const std::size_t n = p.xs.size();
    const double *C = p.C.data() + i * n, *N = cut.normal.data() + i * n;
    const double start =
        sub_down(p.d[i], sum_up(n, [&](std::size_t j) { return mul_up(C[j], p.xs[j]); }));
    const double moved =
        add_down(start, sum_down(n, [&](std::size_t j) { return mul_down(N[j], cut.center[j]); }));
    return sub_down(
        moved, sum_up(n, [&](std::size_t j) { return mul_up(std::abs(N[j]), cut.radius[j]); }));
}

/// Whether every value is finite.
bool aux_finite(const Vec &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

/// The largest row sum of |I - K M|.
double aux_inverse_error(const InnerCutData &p) {
    const std::size_t n = p.xs.size();
    const MatrixBounds KM = aux_product(p.K.data(), p.M.data(), n);
    return aux_row_norm(n, [&](std::size_t i, std::size_t j) {
        return aux_reach(KM.lo[i * n + j], KM.hi[i * n + j], i == j ? 1.0 : 0.0);
    });
}

/// How far the points of the box Y with the error are from its center.
Vec aux_box_reach(const Box &Y, const InnerCut &cut) {
    Vec q(Y.lo.size());
    for (std::size_t j = 0; j < q.size(); ++j) {
        q[j] = add_up(aux_reach(Y.lo[j], Y.hi[j], cut.center[j]), cut.radius[j]);
    }
    return q;
}

/// How much the offsets lose where the points of the box Y are at most q from the error's center.
Vec aux_losses(const InnerCutData &p, const InnerCut &cut, const Vec &q, double kappa) {
    const std::size_t n = p.xs.size();
    const Vec K = p.K.data();
    // twice the size of the preimages under K, for K M within 1/2 of the identity
    const double half = aux_row_norm(
        n, [&](std::size_t i, std::size_t j) { return mul_up(std::abs(K[i * n + j]), q[j]); });
    const double w = add_up(half, half);
    // the rounded normals, and the inverse
    const MatrixBounds CK = aux_product(p.C, K, n);
    Vec loss(p.d.size());
    for (std::size_t i = 0; i < loss.size(); ++i) {
        const double normals = sum_up(n, [&](std::size_t j) {
            const std::size_t e = i * n + j;
            return mul_up(aux_reach(CK.lo[e], CK.hi[e], cut.normal[e]), q[j]);
        });
        const double size = sum_up(n, [&](std::size_t j) { return std::abs(p.C[i * n + j]); });
        loss[i] = add_up(normals, mul_up(mul_up(size, kappa), w));
    }
    return loss;
}

/// The normals and the offsets of the image less the error.
void aux_image(const InnerCutData &p, InnerCut &cut) {
    cut.normal = aux_product(p.C, p.K.data(), p.xs.size()).lo;
    cut.offset0.resize(p.d.size());
    for (std::size_t i = 0; i < p.d.size(); ++i) {
        cut.offset0[i] = aux_offset(p, cut, i);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<InnerCut> priv_inner_cut(const InnerCutData &data) {
    // 1. how far the computed exponential is from the exact one
    const std::optional<double> delta =
        priv_sampled_distance(data.A, data.A.zeros_like().slice(1, 0, 0), data.time_step, data.M);
    // 2. without it there is no proof
    if (!delta) {
        return std::nullopt;
    }
    // 3. the error of the step around its center, and the image less the error
    InnerCut cut;
    aux_error(data, *delta, cut);
    aux_image(data, cut);
    // 4. nothing is proven of numbers that are not finite
    const bool finite = aux_finite(cut.normal) && aux_finite(cut.offset0);
    return finite ? std::optional<InnerCut>(std::move(cut)) : std::nullopt;
}

bool priv_inner_correct(const InnerCutData &data, const Box &Y, InnerCut &cut) {
    // 1. the distance of K M from the identity
    const double kappa = aux_inverse_error(data);
    // 2. K must be near the inverse of M
    if (!(kappa <= 0.5)) {
        return false;
    }
    // 3. what the rounded normals and the inverse miss over the box
    cut.offset = aux_losses(data, cut, aux_box_reach(Y, cut), kappa);
    // 4. the offsets less that
    for (std::size_t i = 0; i < cut.offset.size(); ++i) {
        cut.offset[i] = sub_down(cut.offset0[i], cut.offset[i]);
    }
    // 5. nothing is proven of numbers that are not finite
    return aux_finite(cut.offset);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
