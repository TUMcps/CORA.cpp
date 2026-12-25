// priv_abstrerr_adaptive - the linearization error of the adaptive algorithm (VerrorDyn)
//
// For the set Rmax of a pass (absolute) and the input set U, expanded at (x*, u*): at the tensor
// order 2 the box [-l, l] with l_i = 1/2 dz' |H_i| dz, the Hessian taken over the box of Rmax and
// U joined with the expansion point and dz the largest deviation from it; at the order 3 the
// quadratic form with the Hessian at the point on the set reduced adaptively (a zonotope, no box)
// plus the box of what the Hessian over the box differs from the one at the point by, reduced
// adaptively (see docs/cora-differences.md for the differences to CORA).
//
// Syntax:
//           Zonotope V = priv_abstr_err_adaptive(sys, kappa, A, B, xs, Rmax, U, red_factor);
//
// Inputs:
//           sys - the system
//           kappa - the tensor order, 2 or 3
//           A - the Jacobian of f in x at the expansion point
//           B - the Jacobian of f in u at the expansion point
//           xs - the expansion point
//           Rmax - the set of a pass, absolute
//           U - the input set
//           red_factor - the reduction factor
//
// Outputs:
//           V - the zonotope of the linearization error
//
// See also: priv_lin_reach_adaptive_pass.cpp
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "global/nearest_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point of the inputs: the center of U, none without inputs.
Vec aux_input_point(const std::optional<Zonotope> &U, int64_t m) {
    return m > 0 ? U->center().expand_dims(-1).data() : Vec{};
}

/// The box [u, u] of a point of the inputs, none without inputs.
std::optional<Box> aux_point_box(const Vec &u, int64_t m) {
    return m > 0 ? std::optional<Box>(Box{u, u}) : std::nullopt;
}

/// The boxes of Rmax and of U, each joined with the expansion point.
struct Region {
    Box X;
    std::optional<Box> Ub;
};

Region aux_region(const Zonotope &Rmax, const std::optional<Zonotope> &U, const Vec &xs,
                  const Vec &us, int64_t m) {
    return {priv_hull(priv_zonotope_box(Rmax), xs),
            m > 0 ? std::optional<Box>(priv_hull(priv_zonotope_box(*U), us)) : std::nullopt};
}


// The remainder of the Hessian --------------------------------------------------------------------

/// The largest deviation of X and U from the expansion point, per coordinate of z.
Vec aux_deviation(const Box &X, const std::optional<Box> &U, const Vec &xs, const Vec &us,
                  int64_t n) {
    const int64_t d = n + int64_t(us.size());
    Vec dz(static_cast<std::size_t>(d), 0.0);
    for (int64_t a = 0; a < d; ++a) {
        const Box &B = a < n ? X : *U;
        const auto k = std::size_t(a < n ? a : a - n);
        const double s = a < n ? xs[k] : us[k];
        dz[std::size_t(a)] = priv_max(std::abs(B.lo[k] - s), std::abs(B.hi[k] - s));
    }
    return dz;
}

/// 1/2 dz' |H_i - Hp| dz of the component i, as dz . (|H_i - Hp| dz), each sum from the last term
/// to the first.
double aux_row_remainder(const Hessian &H, const Vec &Hp, const Vec &dz, int64_t i, int64_t d) {
    Vec outer(static_cast<std::size_t>(d));
    for (int64_t a = 0; a < d; ++a) {
        Vec inner(static_cast<std::size_t>(d));
        for (int64_t b = 0; b < d; ++b) {
            const auto k = std::size_t((i * d + a) * d + b);
            const double shift = Hp.empty() ? 0.0 : Hp[k];
            const double mag = priv_max(std::abs(H.lo[k] - shift), std::abs(H.hi[k] - shift));
            inner[std::size_t(b)] = mag * dz[std::size_t(b)];
        }
        outer[std::size_t(a)] = dz[std::size_t(a)] * priv_sum_up(inner);
    }
    return 0.5 * priv_sum_up(outer);
}

/// The absolute generators of the row i, one entry per generator.
Vec aux_generator_row(const Vec &a, int64_t n, int64_t h, int64_t i) {
    Vec row(static_cast<std::size_t>(h));
    for (int64_t j = 0; j < h; ++j) {
        row[std::size_t(j)] = a[std::size_t(j * n + i)];
    }
    return row;
}


// The expansion point -----------------------------------------------------------------------------

/// The expansion point x* = center + dt/2 f(center, u*), u* the center of U.
Vec aux_expansion_point(const NonlinearSys &sys, const Tensor &like, const Vec &center,
                        const Vec &us, double dt) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Box fc = priv_enclosure(sys, like, Box{center, center}, aux_point_box(us, m));
    Vec xs(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        xs[std::size_t(i)] = center[std::size_t(i)] +
                             (0.5 * dt) * (0.5 * (fc.lo[std::size_t(i)] + fc.hi[std::size_t(i)]));
    }
    return xs;
}

/// The input of the linear system without the error: the enclosure of f at the point, plus the
/// input set without its center mapped by the Jacobian.
Zonotope aux_base_input(const NonlinearSys &sys, const Tensor &like, const Vec &xs, const Vec &us,
                        const std::optional<Zonotope> &U, const Jacobians &J) {
    const int64_t m = sys.input_dim();
    Zonotope Vbase =
        priv_box_zonotope(like, priv_enclosure(sys, like, Box{xs, xs}, aux_point_box(us, m)));
    if (m > 0) {
        Vbase = Vbase + (*U - U->center()).linear_map(J.u);
    }
    return Vbase;
}

/// How the error of a pass compares with the admissible one: the largest ratio, whether every error
/// is finite, and whether it is within everywhere (never where it is not finite: inf <= inf).
struct Comparison {
    double current = 0;
    bool finite = true;
    bool within = true;
};

Comparison aux_compare(const Vec &true_error, const Vec &admissible) {
    Comparison c;
    for (std::size_t i = 0; i < admissible.size(); ++i) {
        c.current = std::max(c.current, true_error[i] <= 0 ? 0.0 : true_error[i] / admissible[i]);
        c.finite = c.finite && std::isfinite(true_error[i]);
        c.within = c.within && c.finite && true_error[i] <= admissible[i];
    }
    return c;
}

/// Both bounds set to the midpoint.
void aux_to_midpoints(Hessian &H) {
    for (std::size_t k = 0; k < H.lo.size(); ++k) {
        H.lo[k] = H.hi[k] = (H.lo[k] + H.hi[k]) * 0.5;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The boxes ---------------------------------------------------------------------------------------

/// The box of b joined with the point p.
Box priv_hull(const Box &b, const Vec &p) {
    // 1. the box
    Box out = b;
    // 2. every coordinate reaches the point
    for (std::size_t i = 0; i < p.size(); ++i) {
        out.lo[i] = priv_min(b.lo[i], p[i]);
        out.hi[i] = priv_max(b.hi[i], p[i]);
    }
    // 3. the joined box
    return out;
}

/// The Hessian over the box as bounds (lo, hi) of the entries (i, a, b), 0 where it is.
Hessian priv_hessian(const NonlinearSys &sys, const Tensor &like, const Box &x,
                     const std::optional<Box> &u) {
    // 1. a box as a range of columns
    const auto range = [&](const Box &b) {
        return Range(priv_column(like, b.lo), priv_column(like, b.hi));
    };
    // 2. the Hessian over the boxes
    const Hessians H =
        priv_hessian_enclosure(sys, range(x), u ? std::optional<Range>(range(*u)) : std::nullopt);
    // 3. the bounds of its entries, 0 where there is no entry
    Hessian out{Vec(H.size(), 0.0), Vec(H.size(), 0.0)};
    // 4. the entries that exist
    for (std::size_t k = 0; k < H.size(); ++k) {
        if (H[k]) {
            out.lo[k] = H[k]->lo.item();
            out.hi[k] = H[k]->hi.item();
        }
    }
    // 5. the bounds
    return out;
}

/// The Hessian at the point as matrices: the midpoints of its enclosures.
Hessian priv_point_hessian(const NonlinearSys &sys, const Tensor &like, const Vec &x,
                           const Vec &u) {
    // 1. the enclosure over the point
    Hessian H = priv_hessian(sys, like, Box{x, x}, aux_point_box(u, sys.input_dim()));
    // 2. its midpoints, one matrix per component
    aux_to_midpoints(H);
    // 3. the matrices
    return H;
}

/// The box [-l, l] with l_i = 1/2 dz' max(|H_i - Hp|) dz, dz the largest deviation of X and U
/// from the expansion point (Hp the Hessian to subtract, 0 for none).
Box priv_hessian_remainder(const Hessian &H, const Vec &Hp, const Box &X,
                           const std::optional<Box> &U, const Vec &xs, const Vec &us, int64_t n,
                           const Box &slope) {
    // 1. the number of coordinates of z
    const int64_t d = n + int64_t(us.size());
    // 2. the largest deviation of X and U from the expansion point
    const Vec dz = aux_deviation(X, U, xs, us, n);
    // 3. the box of the remainders
    Box L{Vec(static_cast<std::size_t>(n), 0.0), Vec(static_cast<std::size_t>(n), 0.0)};
    // 4. the remainder of every component
    for (int64_t i = 0; i < n; ++i) {
        const double l = aux_row_remainder(H, Hp, dz, i, d);
        // the term of the slope, where there is one, then the Lagrange remainder
        const bool sloped = !slope.lo.empty();
        L.lo[std::size_t(i)] = sloped ? slope.lo[std::size_t(i)] + -l : -l;
        L.hi[std::size_t(i)] = sloped ? slope.hi[std::size_t(i)] + l : l;
    }
    // 5. the box of the remainders
    return L;
}


/// The column of the entries of v, shaped like `like`.
Tensor priv_column(const Tensor &like, const Vec &v) {
    // 1. the entries as a column (n, 1)
    return Tensor::like(like, v, {int64_t(v.size()), 1});
}

/// The box of a zonotope: the center minus and plus the sum of the absolute generators of each
/// coordinate.
Box priv_zonotope_box(const Zonotope &Z) {
    // 1. the center and the radius of each coordinate
    const Vec c = Z.center().data(), radius = priv_row_sums(Z);
    // 2. the box
    Box b{Vec(c.size()), Vec(c.size())};
    // 3. the center minus and plus the radius
    for (std::size_t i = 0; i < c.size(); ++i) {
        b.lo[i] = c[i] - radius[i];
        b.hi[i] = c[i] + radius[i];
    }
    // 4. the box
    return b;
}

/// The midpoint, and a diagonal generator that reaches both ends.
Zonotope priv_box_zonotope(const Tensor &like, const Box &b) {
    // 1. the midpoint and the radius of each coordinate
    Vec center(b.lo.size()), radius(b.lo.size());
    // 2. each from the ends
    for (std::size_t i = 0; i < b.lo.size(); ++i) {
        center[i] = 0.5 * (b.lo[i] + b.hi[i]);
        radius[i] = priv_max(b.hi[i] - center[i], center[i] - b.lo[i]);
    }
    // 3. the zonotope of the box
    return Zonotope(priv_column(like, center).squeeze(-1), priv_column(like, radius).diag());
}

/// f over the boxes by the natural interval extension of the system.
Box priv_enclosure(const NonlinearSys &sys, const Tensor &like, const Box &x,
                   const std::optional<Box> &u) {
    // 1. the enclosure over the boxes as ranges
    const Range r = priv_field_enclosure(
        sys, Range(priv_column(like, x.lo), priv_column(like, x.hi)),
        u ? std::optional<Range>(Range(priv_column(like, u->lo), priv_column(like, u->hi)))
          : std::nullopt);
    // 2. its bounds
    return {r.lo.data(), r.hi.data()};
}

/// Each row of the generators summed from the last entry to the first.
Vec priv_row_sums(const Zonotope &Z) {
    // 1. the dimensions and the absolute generators, a[j n + i]: entry i of generator j
    const int64_t n = Z.dim(), h = Z.nr_generators();
    const Vec a = Z.generators().abs().data();
    // 2. one sum per row
    Vec out(static_cast<std::size_t>(n));
    // 3. each row on its own
    for (int64_t i = 0; i < n; ++i) {
        out[std::size_t(i)] = priv_sum_up(aux_generator_row(a, n, h, i));
    }
    // 4. the sums
    return out;
}

/// The magnitude max(|lo|, |hi|) of every coordinate.
Vec priv_norm_mag(const Box &b) {
    // 1. the magnitudes
    Vec out(b.lo.size());
    // 2. of every coordinate
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = priv_max(std::abs(b.lo[i]), std::abs(b.hi[i]));
    }
    // 3. the magnitudes
    return out;
}

/// One matrix per component, 1/2 of the Hessian entries (i, a, b) at the point.
std::vector<Tensor> priv_half_hessians(const Tensor &like, const Hessian &Hp, int64_t n,
                                       int64_t d) {
    // 1. the matrices
    std::vector<Tensor> Q;
    // 2. one per component
    for (int64_t i = 0; i < n; ++i) {
        Vec q(static_cast<std::size_t>(d * d));
        for (int64_t k = 0; k < d * d; ++k) {
            q[std::size_t(k)] = 0.5 * Hp.lo[std::size_t(i * d * d + k)];
        }
        Q.push_back(Tensor::like(like, q, {d, d}));
    }
    // 3. the matrices
    return Q;
}


// The error of the order 3 ------------------------------------------------------------------------

/// The quadratic form with the Hessian at the point on the reduced set, plus the rest, reduced.
Zonotope priv_order_three_error(const NonlinearSys &sys, const Tensor &like, const Zonotope &Rmax,
                                const std::optional<Zonotope> &U, const Hessian &H, const Box &X,
                                const std::optional<Box> &Ub, const Vec &xs, const Vec &us,
                                const Reduction &reduce_set, const Reduction &reduce_error) {
    // 1. the sizes and the Hessian at the point
    const int64_t n = sys.dim(), m = sys.input_dim();
    const Hessian Hp = priv_point_hessian(sys, like, xs, us);
    // 2. Z = Rmax - x*, reduced, times U without its center
    const Zonotope Rred = reduce_set(Rmax - priv_column(like, xs).squeeze(-1));
    const Zonotope Z = m > 0 ? Rred.cart_prod(*U - U->center()) : Rred;
    // 3. 1/2 quadMap(Z, H)
    const std::vector<Tensor> Q = priv_half_hessians(like, Hp, n, n + m);
    const Zonotope second = Z.quad_map(Q);
    // 4. 1/2 dz' |H(X x U) - H| dz and the slope terms, as a box
    const Zonotope rest =
        priv_box_zonotope(like, priv_hessian_remainder(H, Hp.lo, X, Ub, xs, us, n,
                                                       priv_slope(sys, like, X, Ub, xs, us)));
    // 5. the sum, reduced
    return reduce_error(second + rest);
}


// The linearization and the error loop ------------------------------------------------------------

AdaptiveLinearization priv_linearize_adaptive(const NonlinearSys &sys,
                                              const std::optional<Zonotope> &U, const Tensor &like,
                                              double dt) {
    // 1. the center, and the point of the inputs: the center of U
    const Vec center = like.data(), us = aux_input_point(U, sys.input_dim());
    // 2. x* = center + dt/2 f(center, u*)
    priv_check_domain(sys, like, Box{center, center}, aux_point_box(us, sys.input_dim()));
    const Vec xs = aux_expansion_point(sys, like, center, us, dt);
    priv_check_domain(sys, like, Box{xs, xs}, aux_point_box(us, sys.input_dim()));
    // 3. the Jacobians there
    Tensor xs_t = priv_column(like, xs);
    Jacobians J = priv_jacobians(sys, xs_t.squeeze(-1),
                                 sys.input_dim() > 0
                                     ? std::optional<Tensor>(priv_column(like, us).squeeze(-1))
                                     : std::nullopt);
    // 4. the input of the linear system without the error
    Zonotope Vbase = aux_base_input(sys, like, xs, us, U, J);
    // 5. the linearization
    return {xs, std::move(xs_t), std::move(J), std::move(Vbase)};
}

// NOLINT(length): the loop of the admissible error, one call per step
std::optional<Vec> priv_error_loop_adaptive(const Vec &error_adm, int fuel,
                                            const std::function<Vec(const Vec &)> &true_error_of) {
    // 1. the admissible error, and the ratio of the pass before
    Vec admissible = error_adm;
    double previous = 0;
    // 2. one pass per try, until the error is within the admissible one
    for (int pass = 0, counter = 1; pass < fuel; ++pass, ++counter) {
        // a. the error of the pass
        const Vec true_error = true_error_of(admissible);
        // b. the largest ratio of the error to the admissible one
        const Comparison cmp = aux_compare(true_error, admissible);
        // c. within everywhere: done
        if (cmp.within) {
            return true_error;
        }
        // d. an error with NaN or infinity: no solution, and no later pass has one
        if (!cmp.finite) {
            return std::nullopt;
        }
        // e. diverging after two passes: no solution
        if (2 < counter && !(cmp.current <= previous)) {
            return std::nullopt;
        }
        // f. the ratio of this pass
        previous = cmp.current;
        // g. the admissible error grows to 1.1 times the error
        for (std::size_t i = 0; i < admissible.size(); ++i) {
            admissible[i] = 1.1 * true_error[i];
        }
    }
    // 3. the fuel is spent
    return std::nullopt;
}


// VerrorDyn ---------------------------------------------------------------------------------------

Zonotope priv_abstr_err_adaptive(const NonlinearSys &sys, int kappa, const Tensor & /*A*/,
                                 const Tensor & /*B*/, const Vec &xs, const Zonotope &Rmax,
                                 const std::optional<Zonotope> &U, double red_factor) {
    // 1. the sizes; the slope terms [J(z*)] - A and [J_u] - B of the remainder are 0 (A, B are J)
    const Tensor &like = Rmax.center().expand_dims(-1);
    const int64_t n = sys.dim(), m = sys.input_dim();
    // 2. the point of the inputs
    const Vec us = aux_input_point(U, m);
    // 3. the box of Rmax and of U, each joined with the expansion point
    const Region region = aux_region(Rmax, U, xs, us, m);
    // 4. the Hessian over the boxes
    const Hessian H = priv_hessian(sys, like, region.X, region.Ub);
    // 5. the order 2: the box of the remainder
    if (kappa != 3) {
        return priv_box_zonotope(
            like, priv_hessian_remainder(H, {}, region.X, region.Ub, xs, us, n,
                                         priv_slope(sys, like, region.X, region.Ub, xs, us)));
    }
    // 6. the order 3: the quadratic form with the Hessian at the point, and the rest
    return priv_order_three_error(
        sys, like, Rmax, U, H, region.X, region.Ub, xs, us,
        [&](const Zonotope &Z) { return Z.reduce_adaptive(std::sqrt(red_factor)); },
        [&](const Zonotope &V) { return V.reduce_adaptive(10 * red_factor); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
