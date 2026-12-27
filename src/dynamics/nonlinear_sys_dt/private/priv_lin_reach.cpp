// priv_lin_reach - one step of a discrete-time nonlinear system by linearization
//
// The step linearizes f at p = (center of R, center of U), x(k+1) = f(p) + A (x - p_x) + B (u -
// p_u) + error, where A, B are the Jacobians at p and the error is the Lagrange remainder over the
// box of the step: tensor order 2 keeps the center of the Hessians as a quadratic map of the set
// and the radius as a box; tensor order 3 maps the Hessian at p and bounds the third derivatives.
// The result is reduced to zonotope_order. The states keep their class (a zonotope or a polynomial
// zonotope); the error is a zonotope, computed on the zonotope enclosure of the states. States with
// NaN or infinite entries are refused (Error::reach_set_explosion).
//
// Syntax:
//           auto [X, error] = priv_lin_reach(sys, R, U, alg);
//           auto [X, error] = priv_lin_reach(sys, R, error, U, alg);
//
// Inputs:
//           sys - the system
//           R - the states at step k: a Zonotope or a PolyZonotope
//           error - the error bound of the step before (n), for the continuous-time system
//           U - the input set (none: the input 0)
//           alg - the options
//
// Outputs:
//           X - the states at step k+1
//           error - the error set that was added
//
// See also: NonlinearSysDT::post, NonlinearSys::hessian_enclosure
//
// References:
//    [1] M. Althoff, B. Krogh. "Reachability analysis of nonlinear differential-algebraic systems",
//        IEEE Transactions on Automatic Control 59(2), 2014 (the Lagrange remainder over an
//        interval Hessian).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       24-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/linReach.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linearize.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linError_mixed_noInt.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linError_thirdOrder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "dynamics/nonlinear_sys_dt/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A box (n) as the column (n, 1) the ranges are written on.
Tensor aux_col(const Tensor &bound) { return bound.expand_dims(-1); }

/// max(|inf|, |sup|) of a box, as the entries (1, 1) of dz in the quadratic forms.
std::vector<Tensor> aux_abs_entries(const Interval &Ix, const std::optional<Interval> &Iu) {
    std::vector<Tensor> dz = priv_column_entries(aux_col(Ix.inf().abs().maximum(Ix.sup().abs())));
    if (Iu) {
        for (Tensor &e : priv_column_entries(aux_col(Iu->inf().abs().maximum(Iu->sup().abs())))) {
            dz.push_back(std::move(e));
        }
    }
    return dz;
}

/// The matrices (d, d) of one component of H: the 0.5 (inf + sup) and 0.5 (sup - inf) of each
/// entry, 0 where the second derivative is identically 0.
std::pair<Tensor, Tensor> aux_mid_rad(const std::vector<std::optional<Range>> &H, int64_t i,
                                      int64_t d, const Tensor &zero) {
    std::vector<Tensor> mid_rows, rad_rows;
    for (int64_t j = 0; j < d; ++j) {
        std::vector<Tensor> mid, rad;
        for (int64_t k = 0; k < d; ++k) {
            const auto &h = H[std::size_t((i * d + j) * d + k)];
            mid.push_back(h ? h->mid() : zero);
            rad.push_back(h ? h->rad() : zero);
        }
        mid_rows.push_back(Tensor::concat(mid, -1));
        rad_rows.push_back(Tensor::concat(rad, -1));
    }
    return {Tensor::concat(mid_rows, -2), Tensor::concat(rad_rows, -2)};
}


/// The inputs of the point p as a column of ranges, none without inputs.
std::optional<Range> aux_at(const Tensor &p_u, const std::optional<Interval> &IHu) {
    return IHu ? std::optional<Range>(Range(aux_col(p_u))) : std::nullopt;
}

/// The box around the point p, as the column of ranges the derivatives are evaluated on.
Range aux_around(const Interval &box, const Tensor &p) {
    const Tensor col = aux_col(p);
    return Range(aux_col(box.inf()) + col, aux_col(box.sup()) + col);
}

/// Whether f is defined and smooth everywhere, without a division: its value and its derivatives at
/// a point are then the point values of their enclosures.
bool aux_is_total(const NonlinearSys &f) {
    return priv_model(f).partial.empty() && !priv_model(f).divides;
}

/// Raises if a partial operation of f leaves its domain on the box of the step.
void aux_check_domain(const NonlinearSys &f, const Interval &IHx,
                      const std::optional<Interval> &IHu, const Tensor &p_x, const Tensor &p_u) {
    if (aux_is_total(f)) {
        return;
    }
    priv_check_domain(f, aux_around(IHx, p_x),
                      IHu ? std::optional<Range>(aux_around(*IHu, p_u)) : std::nullopt);
}

/// The quadratic part for the Hessians H: the matrices the set is mapped by, and the column of the
/// bounds 0.5 |dz|' rad |dz| of what the matrices leave.
struct Quadratic {
    std::vector<Tensor> mid;
    Tensor rest;
};
Quadratic aux_quadratic(const std::vector<std::optional<Range>> &H, const Interval &IHx,
                        const std::optional<Interval> &IHu) {
    const std::vector<Tensor> dz = aux_abs_entries(IHx, IHu);
    const auto d = int64_t(dz.size()), n = int64_t(H.size()) / (d * d);
    const Tensor dz_col = Tensor::concat(dz, -2);
    Quadratic out;
    std::vector<Tensor> rest;
    for (int64_t i = 0; i < n; ++i) {
        auto [mid, rad] = aux_mid_rad(H, i, d, dz[0].zeros_like());
        out.mid.push_back(std::move(mid));
        // the row dz' H_rad first
        rest.push_back(dz_col.matrix_transpose().matmul(rad).matmul(dz_col) * 0.5);
    }
    out.rest = Tensor::concat(rest, -2);
    return out;
}

/// What the midpoints of the Jacobians at p leave, ([J] - A) dx + ([J] - B) du, as a column: only
/// the derivative of a square root at a point is no point, none else.
std::optional<Range> aux_slack(const NonlinearSys &f, const Interval &IHx,
                               const std::optional<Interval> &IHu, const Tensor &p_x,
                               const Tensor &p_u) {
    if (!priv_model(f).slope) {
        return std::nullopt;
    }
    const std::vector<Range> J = Expr::enclose(
        priv_model(f).jacobian, priv_range_variables(Range(aux_col(p_x)), aux_at(p_u, IHu)));
    std::vector<Range> dz = priv_range_variables(
        Range(aux_col(IHx.inf()), aux_col(IHx.sup())),
        IHu ? std::optional<Range>(Range(aux_col(IHu->inf()), aux_col(IHu->sup()))) : std::nullopt);
    const std::size_t d = dz.size(), n = std::size_t(f.dim());
    std::vector<Tensor> lo, hi;
    for (std::size_t i = 0; i < n; ++i) {
        // the states, then the inputs, each sum from the last term on
        Range by_x(dz[0].lo.zeros_like()), by_u = by_x;
        for (std::size_t j = d; j-- > 0;) {
            const Range &e = J[i * d + j];
            const Tensor mid = e.mid();
            Range &sum = j < n ? by_x : by_u;
            sum = sum + Range(e.lo - mid, e.hi - mid) * dz[j];
        }
        const Range row = by_x + by_u;
        lo.push_back(row.lo);
        hi.push_back(row.hi);
    }
    return Range(Tensor::concat(lo, -2), Tensor::concat(hi, -2));
}

/// The error of the tensor order 3: the quadratic map by the Hessians at p, the third-order
/// remainder and what the midpoints of the derivatives leave as a box.
Zonotope aux_third_order(const NonlinearSys &f, const Zonotope &Z, const Interval &IHx,
                         const std::optional<Interval> &IHu, const Tensor &p_x, const Tensor &p_u) {
    std::optional<Interval> box = priv_third_order_box(f, IHx, IHu, p_x, p_u);
    if (aux_is_total(f)) {
        const Zonotope second =
            Z.quad_map(f.hessian(p_x, IHu ? std::optional<Tensor>(p_u) : std::nullopt)) * 0.5;
        return box ? second + box->zonotope() : second;
    }
    const Quadratic q =
        aux_quadratic(priv_hessian_enclosure(f, Range(aux_col(p_x)), aux_at(p_u, IHu)), IHx, IHu);
    const Zonotope second = Z.quad_map(q.mid) * 0.5;
    if (const std::optional<Range> slack = aux_slack(f, IHx, IHu, p_x, p_u)) {
        const Interval rest((slack->lo + -q.rest).squeeze(-1), (slack->hi + q.rest).squeeze(-1));
        box = box ? *box + rest : rest;
    }
    return box ? second + box->zonotope() : second;
}

/// The error of the tensor order 2: the quadratic map by the centers of the Hessians over the box
/// of the step, the rest as a box.
Zonotope aux_second_order(const NonlinearSys &f, const Zonotope &Z, const Interval &IHx,
                          const std::optional<Interval> &IHu, const Tensor &p_x,
                          const Tensor &p_u) {
    const Quadratic q = aux_quadratic(
        priv_hessian_enclosure(f, aux_around(IHx, p_x),
                               IHu ? std::optional<Range>(aux_around(*IHu, p_u)) : std::nullopt),
        IHx, IHu);
    Interval box((-q.rest).squeeze(-1), q.rest.squeeze(-1));
    if (const std::optional<Range> slack = aux_slack(f, IHx, IHu, p_x, p_u)) {
        box = Interval((slack->lo + -q.rest).squeeze(-1), (slack->hi + q.rest).squeeze(-1));
    }
    return Z.quad_map(q.mid) * 0.5 + box.zonotope();
}

/// The linearization point: the center of the inputs (0 for none), and the inputs as a point.
struct Point {
    std::optional<Zonotope> Uset;
    Tensor p_u;
    std::optional<Tensor> u_point;
};

Point aux_point(const NonlinearSysDT &sys, const Tensor &p_x, const std::optional<Zonotope> &U) {
    Point out;
    out.Uset = priv_input_set(sys, p_x, U);
    out.p_u = out.Uset ? out.Uset->center() : p_x.zeros_like({0});
    out.u_point = sys.input_dim() > 0 ? std::optional<Tensor>(out.p_u) : std::nullopt;
    return out;
}

/// f and its Jacobians at the point: a box where f has a square root, whose enclosure at a point is
/// none, and the midpoints of the enclosed Jacobians.
std::pair<Zonotope, Jacobians> aux_at_point(const NonlinearSys &f, const Tensor &p_x,
                                            const Point &pt) {
    if (aux_is_total(f)) {
        return {Zonotope(f.dynamics(p_x, pt.u_point), p_x.zeros_like({0, f.dim()})),
                f.jacobian(p_x, pt.u_point)};
    }
    priv_check_domain_point(f, p_x, pt.p_u);
    const Range F = priv_field_enclosure(
        f, Range(aux_col(p_x)),
        pt.u_point ? std::optional<Range>(Range(aux_col(*pt.u_point))) : std::nullopt);
    return {Interval(F.lo.squeeze(-1), F.hi.squeeze(-1)).zonotope(),
            priv_jacobians(f, p_x, pt.u_point)};
}

/// The input of the affine system: B (U - p_u) around 0 (the centered input set is U0), the
/// constant f0 not included.
std::pair<std::optional<Zonotope>, Zonotope> aux_affine_input(const Point &pt, const Jacobians &J,
                                                              const Tensor &like, int64_t n) {
    std::optional<Zonotope> U0;
    Zonotope Udelta = Zonotope(like.zeros_like({n}), like.zeros_like({0, n}));
    if (pt.Uset) {
        U0 = *pt.Uset - pt.p_u;
        Udelta = U0->linear_map(J.u);
    }
    return {std::move(U0), std::move(Udelta)};
}

/// The error of the step over Rdelta: on Rdelta itself if it is a zonotope, else on its zonotope
/// enclosure.
template <class S>
Zonotope aux_error(const NonlinearSys &f, const S &Rdelta, const std::optional<Zonotope> &U0,
                   const Tensor &p_x, const Tensor &p_u, const alg::DiscreteLinearization &alg) {
    if constexpr (std::is_same_v<S, Zonotope>) {
        return priv_lin_error(f, Rdelta, U0, p_x, p_u, alg);
    } else {
        return priv_lin_error(f, Zonotope(Rdelta), U0, p_x, p_u, alg);
    }
}


// The states --------------------------------------------------------------------------------------

/// The states relative to p; a polynomial zonotope keeps its zero generators.
Zonotope aux_relative(const Zonotope &R, const Tensor &p) { return R - p; }
PolyZonotope aux_relative(const PolyZonotope &R, const Tensor &p) {
    return priv_poly_plus(R, Zonotope(-p, p.zeros_like({0, p.shape()[0]})));
}

/// The image under M; a polynomial zonotope keeps its zero generators.
Zonotope aux_mapped(const Zonotope &Z, const Tensor &M) { return Z.linear_map(M); }
PolyZonotope aux_mapped(const PolyZonotope &Z, const Tensor &M) {
    const auto [c, G] = Tensor::zonotope_linear_map(M, Z.center(), Z.generators());
    return {c,
            G,
            Z.independent_generators().matmul(M.matrix_transpose()),
            Z.exponents(),
            Z.ids(),
            sets::detail::Verbatim{}};
}

/// The states A (R - p) of the affine system with its input W and the error, reduced to the order;
/// the zero generators of a polynomial zonotope count.
Zonotope aux_next(const Zonotope &mapped, const Zonotope &W, const Zonotope &error, int order) {
    return (mapped + W + error).reduce(order);
}
PolyZonotope aux_next(const PolyZonotope &mapped, const Zonotope &W, const Zonotope &error,
                      int order) {
    return priv_poly_reduce_cora(priv_poly_plus(priv_poly_plus(mapped, W), error), order);
}

/// The states X of a step, refused if they have NaN or infinite entries.
template <class S>
S aux_finite(S X) {
    priv_check_finite_discrete(X);
    return X;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The input and the error -------------------------------------------------------------------------

std::optional<Zonotope> priv_input_set(const NonlinearSysDT &sys, const Tensor &like,
                                       const std::optional<Zonotope> &U) {
    // 1. the number of inputs
    const int64_t m = sys.input_dim();
    // 2. none without inputs
    if (m == 0) {
        return std::nullopt;
    }
    // 3. the input set if there is one
    if (U) {
        return U;
    }
    // 4. else the input 0
    return Zonotope(like.zeros_like({m}), like.zeros_like({0, m}));
}

Zonotope priv_lin_error(const NonlinearSys &f, const Zonotope &Rdelta,
                        const std::optional<Zonotope> &U0, const Tensor &p_x, const Tensor &p_u,
                        const alg::DiscreteLinearization &alg) {
    // 1. the box of the step relative to p with p in it: the remainder is on the segments from p
    const Interval IHx = priv_with_origin(Rdelta.interval());
    // 2. and of the inputs
    std::optional<Interval> IHu;
    // 3. if there are any
    if (U0) {
        IHu = priv_with_origin(U0->interval());
    }
    // 4. f is smooth on the box around p
    aux_check_domain(f, IHx, IHu, p_x, p_u);
    // 5. the set the Hessians map: the states reduced to error_order, with the inputs
    const Zonotope Rred = Rdelta.reduce(alg.error_order);
    const Zonotope Z = U0 ? Rred.cart_prod(*U0) : Rred;
    // 6. the error: the third order, or the Hessians over the box
    const Zonotope error = alg.tensor_order == 3 ? aux_third_order(f, Z, IHx, IHu, p_x, p_u)
                                                 : aux_second_order(f, Z, IHx, IHu, p_x, p_u);
    // 7. reduced
    return error.reduce(alg.zonotope_order);
}


// The step ----------------------------------------------------------------------------------------

template <class S>
    requires alg::DiscreteLinearizationOperations::all<S>
std::pair<S, Zonotope> priv_lin_reach(const NonlinearSysDT &sys, const S &R,
                                      const std::optional<Zonotope> &U,
                                      const alg::DiscreteLinearization &alg) {
    // 1. the state equation, and the linearization point: the center of the states and the inputs
    const NonlinearSys &f = sys.state_equation();
    const Tensor &p_x = R.center();
    const Point pt = aux_point(sys, p_x, U);
    // 2. f and its Jacobians at the point
    const auto [f0, J] = aux_at_point(f, p_x, pt);
    // 3. the input of the affine system: B (U - p_u) around 0
    const auto [U0, Udelta] = aux_affine_input(pt, J, p_x, sys.dim());
    // 4. the states of the step relative to p
    const S Rdelta = aux_relative(R, p_x);
    // 5. the error of the step, on the zonotope enclosure of the states (a zonotope is its own)
    const Zonotope error = aux_error(f, Rdelta, U0, p_x, pt.p_u, alg);
    // 6. the states at step k + 1: mapped, with the input, f0 and the error, reduced; and the error
    return {aux_finite(aux_next(aux_mapped(Rdelta, J.x), Udelta + f0, error, alg.zonotope_order)),
            error};
}

template std::pair<Zonotope, Zonotope> priv_lin_reach<Zonotope>(const NonlinearSysDT &,
                                                                const Zonotope &,
                                                                const std::optional<Zonotope> &,
                                                                const alg::DiscreteLinearization &);
template std::pair<PolyZonotope, Zonotope>
priv_lin_reach<PolyZonotope>(const NonlinearSysDT &, const PolyZonotope &,
                             const std::optional<Zonotope> &, const alg::DiscreteLinearization &);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
