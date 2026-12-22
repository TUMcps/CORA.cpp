// priv_abstrerr_poly_adaptive - the static and the dynamic error of a step with alg "poly-adaptive"
//
// The static error Vstat is the quadratic map of the start set, reduced, with the state block of
// the Hessian at the linearization point, kept as a polynomial zonotope over the factors of the
// start set Rdelta. It holds the start point alone: the products with the input, which vary in
// time, are part of the dynamic error. Zdelta is the zonotope of Rdelta with a zero input. The
// dynamic error VerrorDyn of a region Rmax with the differences Rdiff to the start of the step is
// the three second-order products carrying a difference (Zdelta with Zdiff, Zdiff with Zdelta,
// Zdiff with itself) and the Hessian remainder over the box of Rmax joined with the
// linearization point, less the Hessian at the point [3].
//
// Syntax:
//           PolyStatic S = priv_precomp_stat_error_adaptive(sys, xs, U, zeta_z, Rdelta);
//           Zonotope V = priv_abstr_err_poly_adaptive(sys, xs, Rmax, Zdelta, Rdiff, U, zeta_z);
//
// Inputs:
//           sys - the system
//           xs - the linearization point
//           U - the input set (none: no input)
//           zeta_z - the reduction factor
//           Rdelta - the start set
//           Rmax - the region of the states over the step
//           Zdelta - the start set as a zonotope with a zero input
//           Rdiff - the differences to the start of the step
//
// Outputs:
//           S - the static error with Zdelta
//           V - the dynamic error as a zonotope
//
// See also: priv_poly_quad.cpp, priv_abstrerr_adaptive.cpp, priv_lin_reach_poly_adaptive_pass.cpp
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.
//    [3] CORALean, precompStatErrorAdaptiveFloat and abstrErrPolyAdaptiveFloat.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/private/priv_precompStatError_adaptive.m
// CORA: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m
// CORALean: ContDynamics/NonlinearSys/Operations/PrecompStatErrorAdaptiveFloat.lean
// CORALean: ContDynamics/NonlinearSys/Operations/AbstrErrPolyAdaptiveFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The point of the inputs: the center of U, none without inputs.
Vec aux_input_point(const std::optional<Zonotope> &U, int64_t m) {
    return m > 0 ? U->center().expand_dims(-1).data() : Vec{};
}

/// The zonotope Z with m zero coordinates appended: the zero input.
Zonotope aux_zero_input(const Zonotope &Z, int64_t m) {
    const Tensor &c = Z.center();
    return m > 0 ? Z.cart_prod(Zonotope(c.zeros_like({m}), c.zeros_like({0, m}))) : Z;
}

/// The state block, the leading n x n, of each matrix.
std::vector<Tensor> aux_state_blocks(const std::vector<Tensor> &Q, int64_t n) {
    std::vector<Tensor> out;
    out.reserve(Q.size());
    for (const Tensor &Qi : Q) {
        out.push_back(Qi.slice(-2, 0, n).slice(-1, 0, n));
    }
    return out;
}

/// The largest identifier of the factors of the set, 0 for a set without factors.
int64_t aux_last_id(const PolyZonotope &Z) {
    return Z.ids().empty() ? 0 : *std::max_element(Z.ids().begin(), Z.ids().end());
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

/// The differences, reduced, with the input.
Zonotope aux_difference_set(const PolyZonotope &Rdiff, const std::optional<Zonotope> &U, double rf,
                            int64_t m) {
    const Zonotope Rred = Rdiff.zonotope().reduce_adaptive(rf);
    return m > 0 ? Rred.cart_prod(*U - U->center()) : Rred;
}

/// The Hessian remainder over the region less the Hessian at the point, as a zonotope.
Zonotope aux_hessian_rest(const NonlinearSys &sys, const Tensor &like, const Region &R,
                          const Hessian &Hp, const Vec &xs, const Vec &us, int64_t n) {
    const Hessian H = priv_hessian(sys, like, R.X, R.Ub);
    return priv_box_zonotope(like,
                             priv_hessian_remainder(H, Hp.lo, R.X, R.Ub, xs, us, n,
                                                    priv_slope(sys, like, R.X, R.Ub, xs, us)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyStatic priv_precomp_stat_error_adaptive(const NonlinearSys &sys, const Vec &xs,
                                            const std::optional<Zonotope> &U, double red_factor,
                                            const PolyZonotope &Rdelta) {
    // 1. the sizes, and the factor of the reduction
    const Tensor like = Rdelta.center().expand_dims(-1);
    const int64_t n = sys.dim(), m = sys.input_dim();
    const double rf = std::sqrt(red_factor);
    // 2. the reduced start set as a polynomial zonotope
    const PolyZonotope Rred = priv_reduce_adaptive_poly(Rdelta, rf);
    // 3. and as a zonotope
    const Zonotope Rdz = Rdelta.zonotope().reduce_adaptive(rf);
    // 4. the state blocks of the half Hessians at the expansion point (xs, the center of U)
    const std::vector<Tensor> Qx = aux_state_blocks(
        priv_half_hessians(like, priv_point_hessian(sys, like, xs, aux_input_point(U, m)), n,
                           n + m),
        n);
    // 5. 1/2 quadMap(Rred, H), reduced; its new factors are above every factor of Rdelta
    const PolyZonotope second = priv_poly_quad_map(Rred, Qx, aux_last_id(Rdelta));
    // 6. the static error, with the zonotope of the start set and a zero input
    return {priv_reduce_adaptive_poly(second, rf), aux_zero_input(Rdz, m)};
}

Zonotope priv_abstr_err_poly_adaptive(const NonlinearSys &sys, const Vec &xs, const Zonotope &Rmax,
                                      const Zonotope &Zdelta, const PolyZonotope &Rdiff,
                                      const std::optional<Zonotope> &U, double red_factor) {
    // 1. the sizes, the reduction factor and the point of the inputs
    const Tensor &like = Rmax.center().expand_dims(-1);
    const int64_t n = sys.dim(), m = sys.input_dim();
    const double rf = std::sqrt(red_factor);
    // 2. the point of the inputs
    const Vec us = aux_input_point(U, m);
    // 3. the boxes of Rmax and of U, each joined with the expansion point
    const Region region = aux_region(Rmax, U, xs, us, m);
    // 4. the Hessian at the expansion point
    const Hessian Hp = priv_point_hessian(sys, like, xs, us);
    // 5. the three products with a difference of the start set
    const Zonotope second = priv_second_order_error(Zdelta, aux_difference_set(Rdiff, U, rf, m),
                                                    priv_half_hessians(like, Hp, n, n + m));
    // 6. the Hessian over the region less the one at the point
    const Zonotope rest = aux_hessian_rest(sys, like, region, Hp, xs, us, n);
    // 7. the sum of both, reduced
    return (second + rest).reduce_adaptive(rf);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
