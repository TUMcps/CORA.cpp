// priv_abstrerr_poly - the dynamic linearization error of a step with alg "poly"
//
// Rall is the set of the states over the step relative to x*, Rdiff the set of their differences
// to the start of the step, Zdelta the set at the start (priv_precomp_stat_error). The second-order
// error of the points z = Zdelta + Zdiff is 1/2 (quadMap(Zdelta, Zdiff) + quadMap(Zdiff, Zdelta) +
// quadMap(Zdiff)) with the Hessians at x*, where Zdiff is Rdiff reduced to error_order and
// extended by the input set. The third-order remainder is the box of priv_third_order_box. Their
// sum is reduced to intermediate_order; the bound is the largest |x| of its box plus that of the
// static error. The state box is joined with x*, so that the Hessian region holds it.
//
// Syntax:
//           PolyAbstractionError e = priv_abstrerr_poly(sys, Rall, Rdiff, lin, U0, stat, alg);
//
// Inputs:
//           sys - the system
//           Rall - the states over the step, a polynomial zonotope relative to lin.x_star
//           Rdiff - their differences to the start of the step, relative to lin.x_star
//           lin - the linearization
//           U0 - the centered input set
//           stat - the static error
//           alg - error_order and intermediate_order
//
// Outputs:
//           e - the bound (n, 1) and the zonotope of the dynamic error
//
// See also: priv_poly_reach, priv_precomp_stat_error, priv_abstrerr_lin
//
// References:
//    [1] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@contDynamics/private/priv_abstrerr_poly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the states joined with x* = 0, the point of the linearization in relative
/// coordinates.
Interval aux_state_box(const PolyZonotope &Rall) {
    const Tensor origin = Rall.center().zeros_like();
    return Rall.interval().enclose(Interval(origin, origin));
}

/// Raises where the boxes relative to the expansion point leave the domain of the dynamics.
void aux_check_boxes(const NonlinearSys &sys, const Interval &IHx,
                     const std::optional<Interval> &IHu, const Linearized &lin) {
    const auto range = [](const Interval &I, const Tensor &point) {
        const Tensor col = point.expand_dims(-1);
        return tensor::Range(I.inf().expand_dims(-1) + col, I.sup().expand_dims(-1) + col);
    };
    priv_check_domain(sys, range(IHx, lin.x_star),
                      IHu ? std::optional<tensor::Range>(range(*IHu, lin.u_star)) : std::nullopt);
}

/// The differences as a zonotope, reduced, with the inputs.
Zonotope aux_differences(const PolyZonotope &Rdiff, const std::optional<Zonotope> &U0,
                         const alg::Polynomialization &alg) {
    const Zonotope Zred = Rdiff.zonotope().reduce(alg.error_order);
    return U0 ? Zred.cart_prod(*U0) : Zred;
}

/// The second order: the three products of the start and the difference, and the quadratic term.
Zonotope aux_second_order(const PolyStaticError &stat, const Zonotope &Zdiff) {
    return (stat.Zdelta.quad_map(Zdiff, stat.H) + Zdiff.quad_map(stat.Zdelta, stat.H) +
            Zdiff.quad_map(stat.H)) *
           0.5;
}

/// The largest absolute value of the dynamic and the static error together, as a column (n, 1)
/// like the linearization's.
Tensor aux_bound(const Zonotope &V, const PolyStaticError &stat) {
    const Interval dyn = V.interval(), fixed = stat.error.interval();
    const Tensor lo = dyn.inf() + fixed.inf(), hi = dyn.sup() + fixed.sup();
    return lo.abs().maximum(hi.abs()).expand_dims(-1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyAbstractionError priv_abstrerr_poly(const NonlinearSys &sys, const PolyZonotope &Rall,
                                        const PolyZonotope &Rdiff, const Linearized &lin,
                                        const std::optional<Zonotope> &U0,
                                        const PolyStaticError &stat,
                                        const alg::Polynomialization &alg) {
    // 1. the state box joined with x*, and the input box
    const Interval IHx = aux_state_box(Rall);
    std::optional<Interval> IHu;
    // 2. the input box, if there are inputs
    if (U0) {
        IHu = U0->interval();
    }
    // 3. the boxes around the expansion point are regular
    aux_check_boxes(sys, IHx, IHu, lin);
    // 4. the differences as a zonotope with the inputs
    const Zonotope Zdiff = aux_differences(Rdiff, U0, alg);
    // 5. the second order
    const Zonotope second = aux_second_order(stat, Zdiff);
    // 6. the third-order remainder as a box
    const std::optional<Interval> third = priv_third_order_box(sys, IHx, IHu, lin);
    // 7. the dynamic error, reduced
    const Zonotope V = (third ? second + third->zonotope() : second).reduce(alg.intermediate_order);
    // 8. the bound together with the static error, and the dynamic error
    return {aux_bound(V, stat), V};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
