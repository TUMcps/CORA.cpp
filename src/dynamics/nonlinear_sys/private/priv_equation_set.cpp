// priv_equation_set - the values of an equation over sets of states and inputs
//
//           {g(x, u) | x in R, u in U} in g(x*, u*) + Jx (R - x*) + Ju (U - u*) + remainder
//
// x* and u* are the centers. The remainder of order 2 is 1/2 dz' max |H| dz with the Hessians over
// the boxes and the largest distance dz from the centers; that of order 3 the quadratic map of the
// set by the Hessian at the centers, with the third derivatives over the boxes.
//
// Syntax:
//           Zonotope Y = priv_equation_set(g, R, U, tensor_order);
//           Zonotope E = priv_output_error_third_order(g, x_star, u_star, R, U);
//
// Inputs:
//           g - a NonlinearSys of r components, the equation
//           R - the set of the states, a zonotope
//           U - the set of the inputs, a zonotope, or none for an equation without inputs
//           tensor_order - the order of the remainder, 2 or 3
//           x_star - the point of the states
//           u_star - the point of the inputs
//
// Outputs:
//           Y - the set of the values (r)
//           E - the remainder of order 3 (r)
//
// See also: NonlinearSysDT::output_set, NonlinParamSys::output_set, NonlinDASys::output_set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@contDynamics/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds of a box as a range of columns, and the largest distance of each entry from its
/// center appended to dz.
Range aux_range_about_center(const Zonotope &Z, std::vector<Tensor> &dz) {
    const Interval I = Z.interval();
    const Tensor &c = Z.center();
    const Tensor radius = (I.sup() - c).maximum(c - I.inf());
    for (Tensor &e : priv_column_entries(radius.expand_dims(-1))) {
        dz.push_back(std::move(e));
    }
    return {I.inf().expand_dims(-1), I.sup().expand_dims(-1)};
}

/// Half the quadratic map of R x U around the point by the Hessian there.
Zonotope aux_quadratic(const NonlinearSys &g, const Tensor &x_star, const Tensor &u_star,
                       const Zonotope &R, const std::optional<Interval> &U) {
    const Zonotope Z = U ? R.cart_prod(*U) : R;
    const Tensor p = U ? Tensor::concat({x_star, u_star}, -1) : x_star;
    const std::optional<Tensor> u = U ? std::optional(u_star) : std::nullopt;
    return (Z - p).quad_map(g.hessian(x_star, u)) * 0.5;
}

/// The box around the point, none without one.
std::optional<Interval> aux_relative(const std::optional<Interval> &I, const Tensor &point) {
    if (!I) {
        return std::nullopt;
    }
    return Interval(I->inf() - point, I->sup() - point);
}

/// g(x, u) + Jx (R - x) + Ju (U - u) at the centers x and u.
Zonotope aux_linear_part(const NonlinearSys &g, const Zonotope &R, const std::optional<Zonotope> &U,
                         const Tensor &x, const std::optional<Tensor> &u) {
    const Jacobians J = g.jacobian(x, u);
    const Zonotope states = (R - x).linear_map(J.x) + g.dynamics(x, u);
    return U ? states + (*U - *u).linear_map(J.u) : states;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope priv_second_order_error(const NonlinearSys &g, const Zonotope &R,
                                 const std::optional<Zonotope> &U) {
    // 1. the boxes of the states and the inputs, and the distances from their centers
    std::vector<Tensor> dz;
    const Range x_box = aux_range_about_center(R, dz);
    std::optional<Range> u_box;
    // 2. the inputs, if there are any
    if (U) {
        u_box = aux_range_about_center(*U, dz);
    }
    // 3. half the largest quadratic form of the Hessians over the boxes
    const Tensor l =
        priv_second_order_remainder(g.hessian_enclosure(x_box, u_box), dz, g.output_dim());
    return Zonotope(l.squeeze(-1).zeros_like(), l.diag());
}

Zonotope priv_output_error_third_order(const NonlinearSys &g, const Tensor &x_star,
                                       const Tensor &u_star, const Zonotope &R,
                                       const std::optional<Zonotope> &U) {
    // 1. the box of the inputs, if there are any
    const std::optional<Interval> box = U ? std::optional(U->interval()) : std::nullopt;
    // 2. the quadratic map by the Hessian at the point
    const Zonotope quadratic = aux_quadratic(g, x_star, u_star, R, box);
    // 3. the third derivatives over the boxes, in coordinates relative to the point
    const Interval I = R.interval();
    const std::optional<Interval> third = priv_third_order_box(
        g, Interval(I.inf() - x_star, I.sup() - x_star), aux_relative(box, u_star), x_star, u_star);
    // 4. the error; no box where the derivatives are all zero
    return third ? quadratic + *third : quadratic;
}

Zonotope priv_equation_set(const NonlinearSys &g, const Zonotope &R,
                           const std::optional<Zonotope> &U, int tensor_order) {
    // 1. the centers
    const Tensor &x = R.center();
    const std::optional<Tensor> u = U ? std::optional(U->center()) : std::nullopt;
    // 2. the linear part there
    const Zonotope linear = aux_linear_part(g, R, U, x, u);
    // 3. the remainder of the order, none for an affine equation; without zero generators
    const Zonotope Y =
        g.is_affine() ? linear
        : tensor_order == 2
            ? linear + priv_second_order_error(g, R, U)
            : linear + priv_output_error_third_order(g, x, u ? *u : x.zeros_like({0}), R, U);
    return Y.compact("zeros", 0.0);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
