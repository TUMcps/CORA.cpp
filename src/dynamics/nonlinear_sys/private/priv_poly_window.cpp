// priv_poly_window - the linear step from a polynomial zonotope of the poly-adaptive algorithm
//
// The system x' = A x + u with the input u in V, from the polynomial zonotope X0: the window over
// the step and the differences to its start, and the set at the end for a constant input with a
// polynomial zonotope over the factors of X0. The
// matrix [e^{A dt}] and the correction F are interval matrices, so the factors of X0 stay. The
// input V is time-varying, its center held through hull(0, u). Its solutions are term by term
// sums of the series boxes: a summed series matrix bounds only a constant input, which only the
// integral of e^{As} at the end of the step does. The pieces are reduced adaptively at zeta_z
// before they are added. The varying input is used as it is: the reductions keep its generators in
// check (a box cap on it widened W01 by 2.5 %).
//
// Syntax:
//           auto series = PolySeries::make(A, dt, taylor_terms);
//           PolyStart start = priv_poly_start(*series, X0, zeta_z);
//           PolyZonotope Rti = priv_poly_window(*series, V, start, zeta_z);
//           PolyZonotope Rdiff = priv_poly_differences(*series, V, start, zeta_z);
//           PolyZonotope Rtp = priv_poly_point(*series, V, start, Vs, zeta_z);
//
// Inputs:
//           series - the matrices of A at dt
//           V - the input set
//           X0 - the start set
//           zeta_z - the reduction factor
//           Vs - the static error, a polynomial zonotope (priv_poly_point)
//
// Outputs:
//           start - what the step computes of X0 alone
//           Rti - the window over the step
//           Rdiff - its differences to the start of the step
//           Rtp - the set at the end of the step
//
// See also: priv_lin_reach_poly_adaptive_pass.cpp, priv_poly_ops.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       12-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/initReach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Mat = std::vector<double>;

/// The first order from max(taylor_terms, 2) (within 4096) with ||dt A|| <= (order + 2) / 2.
std::optional<int> aux_order(const Mat &A, std::size_t n, double dt, int taylor_terms) {
    const double nrm = priv_float_dense_norm(priv_float_dense_scale(dt, A), n);
    const int first = std::max(taylor_terms, 2);
    for (int eta = first; eta < first + 4096; ++eta) {
        if (nrm <= double(eta + 2) * 0.5) {
            return eta;
        }
    }
    return std::nullopt;
}

/// The first number s < 128 of halvings with ||dt A / 2^s|| <= 1/2; none for dt not above 0.
std::optional<int> aux_halvings(const Mat &A, std::size_t n, double dt) {
    for (int s = 0; dt > 0 && s < 128; ++s) {
        if (priv_float_dense_norm(priv_float_dense_scale(priv_float_halved(dt, s), A), n) <= 0.5) {
            return s;
        }
    }
    return std::nullopt;
}

/// The zonotope of the host data: center c (n) and the generator rows G (h, n) row-major.
Zonotope aux_zonotope(const Tensor &like, const Vec &c, const Vec &G, std::size_t n,
                      std::size_t h) {
    const auto N = static_cast<int64_t>(n), H = static_cast<int64_t>(h);
    return {Tensor::like(like, c, {N}),
            h == 0 ? like.zeros_like({0, N}) : Tensor::like(like, G, {H, N})};
}


/// The interval matrix of the bounds (lo, hi), shaped like A.
Interval aux_box(const Tensor &A, const std::pair<Mat, Mat> &b) {
    const Shape shape{A.size(-1), A.size(-1)};
    return Interval::matrix(Tensor::like(A, b.first, shape), Tensor::like(A, b.second, shape));
}

/// The powers of [A, A] by left multiplication, from the identity to eta.
std::vector<Mat> aux_powers(const Mat &a, std::size_t n, int eta) {
    std::vector<Mat> powers{priv_float_dense_identity(n)};
    for (int i = 1; i <= eta; ++i) {
        powers.push_back(priv_float_dense_matmul(a, powers.back(), n));
    }
    return powers;
}

/// [F]: the orders 2 to eta each spanning the interval between it and 0, then the remainder E.
Interval aux_correction(const Tensor &A, double dt, int eta, const std::vector<Mat> &powers,
                        std::size_t n, double E) {
    Mat lo(n * n, 0.0), hi(n * n, 0.0);
    for (int i = eta; i >= 2; --i) {
        const double c = priv_float_corr_coeff_low_tight(i) * priv_float_taylor_coeff(dt, i).second;
        const auto [t_lo, t_hi] = priv_float_dense_box_scale(c, 0.0, powers[std::size_t(i)]);
        for (std::size_t e = 0; e < n * n; ++e) {
            lo[e] = std::min(t_lo[e], 0.0) + lo[e];
            hi[e] = std::max(t_hi[e], 0.0) + hi[e];
        }
    }
    for (std::size_t e = 0; e < n * n; ++e) {
        lo[e] -= E;
        hi[e] += E;
    }
    return aux_box(A, {lo, hi});
}

/// The integral of e^{As}: the terms added in order, then the remainder w = dt E.
Interval aux_integral(const Tensor &A, const std::vector<Interval> &terms, std::size_t n,
                      double w) {
    Mat s_lo(n * n), s_hi(n * n);
    for (std::size_t i = 0; i < terms.size(); ++i) {
        const std::vector<double> t_lo = terms[i].inf().data(), t_hi = terms[i].sup().data();
        for (std::size_t e = 0; e < n * n; ++e) {
            s_lo[e] = i == 0 ? t_lo[e] : s_lo[e] + t_lo[e];
            s_hi[e] = i == 0 ? t_hi[e] : s_hi[e] + t_hi[e];
        }
    }
    for (std::size_t e = 0; e < n * n; ++e) {
        s_lo[e] += -w;
        s_hi[e] += w;
    }
    return aux_box(A, {s_lo, s_hi});
}

/// The matrices of the series at the order eta and the halvings: [e^{A dt}], [F], the integral,
/// the spread [-dt E, dt E] of the remainder, and the box of every order of the input solution.
struct SeriesMatrices {
    Interval e_adt, F, integral, spread;
    std::vector<Interval> terms;
};

SeriesMatrices aux_series_matrices(const Tensor &A, const Mat &a, std::size_t n, double dt, int eta,
                                   int halvings) {
    // [e^{A dt}] and the powers of [A, A]
    Interval e_adt = aux_box(A, priv_exp_squaring(a, n, dt, halvings));
    const std::vector<Mat> powers = aux_powers(a, n, eta);
    // the box of every order of the input solution
    std::vector<Interval> terms;
    for (int i = 0; i <= eta; ++i) {
        const auto [lo, hi] = priv_float_taylor_coeff(dt, i + 1);
        terms.push_back(aux_box(A, priv_float_dense_box_scale(lo, hi, powers[std::size_t(i)])));
    }
    // the remainder E(dt) and [-dt E, dt E]
    const double E =
        priv_float_remainder_bound(priv_float_dense_norm(priv_float_dense_scale(dt, a), n), eta);
    const double w = dt * E;
    Interval spread = aux_box(A, {Mat(n * n, -w), Mat(n * n, w)});
    Interval F = aux_correction(A, dt, eta, powers, n, E);
    Interval integral = aux_integral(A, terms, n, w);
    return {std::move(e_adt), std::move(F), std::move(integral), std::move(spread),
            std::move(terms)};
}

/// mid(M) and the residual radius of the box M - mid(M), row-major (m, n).
std::pair<Mat, Mat> aux_mid_radius(const Vec &lo, const Vec &hi) {
    Mat C(lo.size()), R(lo.size());
    for (std::size_t e = 0; e < lo.size(); ++e) {
        C[e] = (lo[e] + hi[e]) * 0.5;
        R[e] = std::max(std::abs(lo[e] - C[e]), std::abs(hi[e] - C[e]));
    }
    return {std::move(C), std::move(R)};
}

/// What a coordinate j of the nominal part reaches: |c_j| + the row sum of |G|, G the generator
/// rows (h, n) row-major.
Vec aux_reach(const Vec &c, const Vec &G, std::size_t n, std::size_t h) {
    Vec reach(n);
    for (std::size_t j = 0; j < n; ++j) {
        double sum = 0;
        for (std::size_t l = h; l-- > 0;) {
            sum = std::abs(G[l * n + j]) + sum;
        }
        reach[j] = std::abs(c[j]) + sum;
    }
    return reach;
}

/// The center and the generators of M Z by mid(M), then the box generators of the residual.
std::pair<Vec, Vec> aux_map_rows(const Mat &C, const Mat &R, const Vec &reach, const Vec &c,
                                 const Vec &G, std::size_t m, std::size_t n, std::size_t h) {
    const auto dot = [&](std::size_t i, auto column) {
        double sum = 0;
        for (std::size_t k = n; k-- > 0;) {
            sum = priv_float_mul(C[i * n + k], column(k)) + sum;
        }
        return sum;
    };
    Vec c_out(m), G_out(m * (h + m), 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        c_out[i] = dot(i, [&](std::size_t k) { return c[k]; });
        for (std::size_t l = 0; l < h; ++l) {
            G_out[l * m + i] = dot(i, [&](std::size_t k) { return G[l * n + k]; });
        }
        double box = 0;
        for (std::size_t k = n; k-- > 0;) {
            box = priv_float_mul(R[i * n + k], reach[k]) + box;
        }
        G_out[(h + i) * m + i] = box;
    }
    return {std::move(c_out), std::move(G_out)};
}

/// The solutions of the constant segment [0, u] of the center and of V without it, reduced.
std::pair<Zonotope, Zonotope> aux_window_inputs(const PolySeries &series, const Zonotope &V,
                                                const Tensor &zero, int64_t n, double zeta_z) {
    // the segment [0, u] of the center, V without it (a point has n zero generators)
    const Zonotope point_zero(zero, zero.zeros_like({n, n})),
        point_u(V.center(), zero.zeros_like({n, n}));
    const Zonotope seg = priv_lin_comb(point_zero, point_u);
    const Zonotope V0(zero, V.generators());
    return {series.input_solution(seg).reduce_adaptive(zeta_z),
            series.input_solution(V0).reduce_adaptive(zeta_z)};
}

/// The hull of {0} and ([e^{A dt}] - I) X0, plus [F] X0, reduced: the differences to the start.
PolyZonotope aux_difference_hull(const PolySeries &series, const PolyZonotope &X0,
                                 const PolyZonotope &FX, const Tensor &zero, int64_t n,
                                 double zeta_z) {
    // the (n, n) identity (eye_like of the column vector alone would not be)
    const Tensor eye = X0.center().eye_like(n);
    const Interval e_adt_minus_i =
        Interval::matrix(series.e_adt().inf() + eye * -1.0, series.e_adt().sup() + eye * -1.0);
    const PolyZonotope origin(zero, zero.zeros_like({0, n}), zero.zeros_like({n, n}), {}, {},
                              sets::detail::Verbatim{});
    return priv_reduce_adaptive_poly(
        priv_poly_plus(priv_poly_lin_comb(origin, priv_poly_interval_map(e_adt_minus_i, X0)), FX),
        zeta_z);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The series --------------------------------------------------------------------------------------

std::optional<PolySeries> PolySeries::make(const Tensor &A, double dt, int taylor_terms,
                                           bool raise) {
    // 1. the number of states, the matrix on the host and the order
    const auto n = static_cast<std::size_t>(A.size(-1));
    const Mat a = A.data();
    const std::optional<int> eta = raise ? aux_order(a, n, dt, taylor_terms) : taylor_terms;
    // 2. none if no order is admissible
    if (!eta) {
        return std::nullopt;
    }
    // 3. the number of halvings that brings dt A to norm 1/2
    const std::optional<int> halvings = aux_halvings(a, n, dt);
    // 4. none if no number does
    if (!halvings) {
        return std::nullopt;
    }
    // 5. the matrices of the series
    SeriesMatrices m = aux_series_matrices(A, a, n, dt, *eta, *halvings);
    // 6. the series
    return PolySeries(*eta, std::move(m.e_adt), std::move(m.F), std::move(m.integral),
                      std::move(m.spread), std::move(m.terms));
}


// The map by an interval matrix -------------------------------------------------------------------

Zonotope priv_interval_map(const Interval &M, const Zonotope &Z) {
    // 1. the backend (columns (n, 1)), and the sizes of M and the number of generators of Z
    const Tensor like = Z.center().expand_dims(-1);
    const auto m = static_cast<std::size_t>(M.inf().size(-2)),
               n = static_cast<std::size_t>(M.inf().size(-1));
    const auto h = static_cast<std::size_t>(Z.nr_generators());
    // 2. the data on the host: entry k of generator l is G[l n + k] (the generator rows)
    const Vec lo = M.inf().data(), hi = M.sup().data(), c = Z.center().data(),
              G = Z.generators().data();
    // 3. mid(M) and the residual radius of the box M - mid(M)
    const auto [C, R] = aux_mid_radius(lo, hi);
    // 4. what a coordinate of the nominal part reaches
    const Vec reach = aux_reach(c, G, n, h);
    // 5. the center and the generators mapped by mid(M), the box generators of the residual
    const auto [c_out, G_out] = aux_map_rows(C, R, reach, c, G, m, n, h);
    // 6. the zonotope of the image
    return aux_zonotope(like, c_out, G_out, m, h + m);
}


// The input solution ------------------------------------------------------------------------------

Zonotope PolySeries::input_solution(const Zonotope &Z) const {
    // 1. the box of the order 0 applied to Z
    Zonotope S = priv_interval_map(terms_[0], Z);
    // 2. the other orders added in turn
    for (std::size_t i = 1; i < terms_.size(); ++i) {
        S = S.plus(priv_interval_map(terms_[i], Z));
    }
    // 3. the remainder
    return S.plus(priv_interval_map(spread_, Z));
}


// The steps ---------------------------------------------------------------------------------------

PolyStart priv_poly_start(const PolySeries &series, const PolyZonotope &X0, double zeta_z) {
    // 1. the number of states, and a zero of the backend
    const int64_t n = X0.dim();
    const Tensor zero = X0.center().zeros_like();
    // 2. [F] X0
    PolyZonotope FX = priv_poly_interval_map(series.F(), X0);
    // 3. [e^{A dt}] X0
    PolyZonotope e_adt_x = priv_poly_interval_map(series.e_adt(), X0);
    // 4. the hull of {0} and ([e^{A dt}] - I) X0, plus [F] X0, reduced
    PolyZonotope spread = aux_difference_hull(series, X0, FX, zero, n, zeta_z);
    // 5. the parts
    return {X0, std::move(FX), std::move(e_adt_x), std::move(spread)};
}

PolyZonotope priv_poly_window(const PolySeries &series, const Zonotope &V, const PolyStart &start,
                              double zeta_z) {
    // 1. the number of states, and a zero of the backend
    const int64_t n = start.X0.dim();
    const Tensor zero = start.X0.center().zeros_like();
    // 2. the solutions of the input: its center held through hull(0, u), and the varying part
    const auto [PuR, PU] = aux_window_inputs(series, V, zero, n, zeta_z);
    // 3. the segments between X0 and [e^{A dt}] X0 at the same factors, plus [F] X0, reduced
    const PolyZonotope hom = priv_reduce_adaptive_poly(
        priv_poly_plus(priv_poly_enclose_columns(start.X0, start.e_adt), start.FX), zeta_z);
    // 4. the window
    return priv_poly_plus(priv_poly_plus(hom, PuR), PU);
}

PolyZonotope priv_poly_differences(const PolySeries &series, const Zonotope &V,
                                   const PolyStart &start, double zeta_z) {
    // 1. the number of states, and a zero of the backend
    const int64_t n = start.X0.dim();
    const Tensor zero = start.X0.center().zeros_like();
    // 2. the solutions of the input
    const auto [PuR, PU] = aux_window_inputs(series, V, zero, n, zeta_z);
    // 3. the differences to the start
    return priv_poly_plus(start.spread, PuR.plus(PU));
}

PolyZonotope priv_poly_point(const PolySeries &series, const Zonotope &V, const PolyStart &start,
                             const PolyZonotope &Vs, double zeta_z) {
    // 1. the number of states, and a zero of the backend
    const int64_t n = start.X0.dim();
    const Tensor zero = start.X0.center().zeros_like();
    // 2. the input: V with the time-varying (independent) part of Vs, its center held
    const Zonotope Vt = V.plus(Zonotope(zero, Vs.independent_generators()));
    const Zonotope point_u(Vt.center(), zero.zeros_like({n, n}));
    // 3. the solution of the held center, and of the varying part
    const Zonotope Pu = priv_interval_map(series.integral(), point_u);
    const Zonotope PU =
        series.input_solution(Zonotope(zero, Vt.generators())).reduce_adaptive(zeta_z);
    // 4. [e^{A dt}] X0 reduced
    const PolyZonotope e_adt_red = priv_reduce_adaptive_poly(start.e_adt, zeta_z);
    // 5. the dependent part of Vs, its dependency on X0 kept
    const PolyZonotope dep(Vs.center(), Vs.generators(), zero.zeros_like({0, n}), Vs.exponents(),
                           Vs.ids(), sets::detail::Verbatim{});
    // 6. its integral
    const PolyZonotope Ps = priv_poly_interval_map(series.integral(), dep);
    // 7. the set at the end of the step
    return priv_poly_plus(priv_poly_plus(priv_poly_exact_plus(e_adt_red, Ps).compact_gens(), Pu),
                          PU);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
