// priv_abstrerr_poly_adaptive - the static and the dynamic error of a step with alg "poly-adaptive"
//
// The static error Vstat is the quadratic map of the start set, reduced and with the Hessian at
// the linearization point, kept as a polynomial zonotope over the factors of the start set Rdelta;
// the independent generators go through the map as dependent ones, as absorbRounding does
// (priv_poly_quad.cpp: its quadMap, pairs (i, j) and (j, i) apart). Zdelta is the zonotope of
// Rdelta with the input. The dynamic error VerrorDyn of a region Rmax with the differences Rdiff
// to the start of the step is the three second-order products carrying a difference (Zdelta with
// Zdiff, Zdiff with Zdelta, Zdiff with itself) and the Hessian remainder over the box of Rmax
// joined with the linearization point, less the Hessian at the point.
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
//           Zdelta - the start set as a zonotope with the input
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/private/priv_precompStatError_adaptive.m
// CORA: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cont_dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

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

/// The Hessian at the expansion point (xs, the center of U).
Hessian aux_point_hessian(const NonlinearSys &sys, const Tensor &like, const Vec &xs, const Vec &us,
                          int64_t m) {
    return priv_hessian(sys, like, Box{xs, xs},
                        m > 0 ? std::optional<Box>(Box{us, us}) : std::nullopt);
}

/// The input set without its center, the zero set without inputs.
Zonotope aux_centered_input(const Tensor &like, const std::optional<Zonotope> &U, int64_t n,
                            int64_t m) {
    return m > 0 ? *U - U->center()
                 : Zonotope(like.zeros_like().squeeze(-1), like.zeros_like({0, n}));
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
    return priv_box_zonotope(like, priv_hessian_remainder(H, Hp.lo, R.X, R.Ub, xs, us, n));
}

/// The generators of the products, then those of the remainder, reduced.
Zonotope aux_reduced_sum(const SecondOrder &second, const Zonotope &rest, double rf) {
    const Zonotope sum(rest.center(), Tensor::concat({second.G, rest.generators()}, -2));
    return sum.reduce_adaptive(rf);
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
    // 4. the half Hessians at the expansion point (xs, the center of U)
    const std::vector<Tensor> Q = priv_half_hessians(
        like, aux_point_hessian(sys, like, xs, aux_input_point(U, m), m), n, n + m);
    // 5. the input set without its center
    const Zonotope Urec = aux_centered_input(like, U, n, m);
    // 6. the start set with the input
    const PolyZonotope Z = m > 0 ? Rred.cart_prod(Urec) : Rred;
    // 7. 1/2 quadMap(cartProd(Rred, U), H), reduced
    const PolyZonotope second = priv_poly_quad_map(Z, Q);
    // 8. the static error, with the zonotope of the start set and the input
    return {priv_reduce_adaptive_poly(second, rf), m > 0 ? Rdz.cart_prod(Urec) : Rdz};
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
    const Hessian Hp = aux_point_hessian(sys, like, xs, us, m);
    // 5. the three products with a difference of the start set
    const SecondOrder second = priv_second_order_error(Zdelta, aux_difference_set(Rdiff, U, rf, m),
                                                       priv_half_hessians(like, Hp, n, n + m));
    // 6. the Hessian over the region less the one at the point
    const Zonotope rest = aux_hessian_rest(sys, like, region, Hp, xs, us, n);
    // 7. the generators of the products, then those of the remainder, reduced
    const Zonotope red = aux_reduced_sum(second, rest, rf);
    // 8. the shift joins the center
    return Zonotope(
        (red.center().expand_dims(-1) + Tensor::like(like, second.shift, {n, 1})).squeeze(-1),
        red.generators());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
