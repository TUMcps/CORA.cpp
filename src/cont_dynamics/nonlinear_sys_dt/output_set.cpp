// output_set - the set of the outputs y = g(x, u), as CORA's outputSet for nonlinearSysDT
//
// The output equation is linearized at the centers of the states R and the inputs U, and the
// remainder of tensor_order_output is added: at order 2 the Hessians over the boxes of R and U
// give the box 1/2 dz' max|H_i| dz; at order 3 the Hessian at the point maps the set, and the
// third derivatives over the boxes bound the rest. A linear output equation has no error.
//
// Syntax:
//           Y = sys.output_set(R, U, alg);
//
// Inputs:
//           R - the states, U - the inputs (none: the input 0), alg - tensor_order_output
//
// Outputs:
//           Y - the set of the outputs and the error set that was added
//
// See also: reach, post

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Laura Luetzow
// CORA: contDynamics/@contDynamics/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The steps ---------------------------------------------------------------------------------------

/// The expansion point of the output: g and its Jacobians there.
struct Expansion {
    const Tensor &p_x;
    std::optional<Zonotope> Uset;
    Tensor p_u;
    std::optional<Tensor> u_point;
    Tensor y0;
    Jacobians J;
};

/// The expansion point (the center of R and of the input set), and g and its Jacobians there.
Expansion aux_point(const NonlinearSysDT &sys, const Zonotope &R,
                    const std::optional<Zonotope> &U) {
    const NonlinearSys &g = sys.output_equation();
    const Tensor &p_x = R.center();
    std::optional<Zonotope> Uset = priv_input_set(sys, p_x, U);
    Tensor p_u = Uset ? Uset->center() : p_x.zeros_like({0});
    std::optional<Tensor> u_point = sys.input_dim() > 0 ? std::optional<Tensor>(p_u) : std::nullopt;
    Tensor y0 = g.dynamics(p_x, u_point);
    Jacobians J = g.jacobian(p_x, u_point);
    return {p_x, std::move(Uset), std::move(p_u), std::move(u_point), std::move(y0), std::move(J)};
}

/// The linear part: the set around the point mapped by the Jacobians.
Zonotope aux_linear_part(const Expansion &P, const Zonotope &R) {
    Zonotope first = (R - P.p_x).linear_map(P.J.A);
    if (P.Uset) first = first + (*P.Uset - P.p_u).linear_map(P.J.B);
    return first;
}

/// The error of order 2: the Hessians over the boxes, the largest |z| of the boxes.
Zonotope aux_error_second_order(const NonlinearSys &g, const Expansion &P, const Interval &Ix,
                                const std::optional<Interval> &Iu, int64_t r) {
    const Tensor x_col = Ix.inf().expand_dims(-1), x_hi = Ix.sup().expand_dims(-1);
    std::optional<Range> u_box;
    if (Iu) u_box = Range(Iu->inf().expand_dims(-1), Iu->sup().expand_dims(-1));
    std::vector<Tensor> dz = priv_column_entries(x_col.abs().maximum(x_hi.abs()));
    if (Iu)
        for (Tensor &e : priv_column_entries(
                 Iu->inf().expand_dims(-1).abs().maximum(Iu->sup().expand_dims(-1).abs())))
            dz.push_back(std::move(e));
    const Tensor l =
        priv_second_order_remainder(g.hessian_enclosure(Range(x_col, x_hi), u_box), dz, r);
    return Zonotope(P.y0.zeros_like({r}), l.diag());
}

/// The error of order 3: the Hessian at the point maps the set around it; the third derivatives
/// over the boxes.
Zonotope aux_error_third_order(const NonlinearSys &g, const Expansion &P, const Zonotope &R,
                               const Interval &Ix, const std::optional<Interval> &Iu) {
    const Zonotope Z = P.Uset ? R.cart_prod(*Iu) : R;
    const Tensor p = P.Uset ? Tensor::concat({P.p_x, P.p_u}, -1) : P.p_x;
    Zonotope error = (Z - p).quad_map(g.hessian(P.p_x, P.u_point)) * 0.5;
    std::optional<Interval> IUr;
    if (Iu) IUr = Interval(Iu->inf() - P.p_u, Iu->sup() - P.p_u);
    const std::optional<Interval> third =
        priv_third_order_box(g, Interval(Ix.inf() - P.p_x, Ix.sup() - P.p_x), IUr, P.p_x, P.p_u);
    if (third) error = error + *third;
    return error;
}

/// The error: none for a linear output equation.
Zonotope aux_error(const NonlinearSys &g, const Expansion &P, const Zonotope &R,
                   const alg::DiscreteLinearization &alg, int64_t r) {
    if (g.is_affine()) return Zonotope(P.y0.zeros_like({r}), P.y0.zeros_like({0, r}));
    const Interval Ix = R.interval();
    std::optional<Interval> Iu;
    if (P.Uset) Iu = P.Uset->interval();
    return alg.tensor_order_output == 2 ? aux_error_second_order(g, P, Ix, Iu, r)
                                        : aux_error_third_order(g, P, R, Ix, Iu);
}

} // namespace


// ===========================================  MAIN  =========================================== //

DiscreteStep NonlinearSysDT::output_set(const Zonotope &R, const std::optional<Zonotope> &U,
                                        const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_sets("output_set", R, U);
        alg.validate();
    }

    // 1. the expansion point, and the output equation and its Jacobians there
    const Expansion P = aux_point(*this, R, U);

    // 2. the linear part, and the error of the expansion
    const Zonotope first = aux_linear_part(P, R);
    const Zonotope error = aux_error(output_, P, R, alg, output_dim());

    // 3. the output set: the linear part around the value at the point, plus the error
    return {(first + P.y0) + error, error};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
