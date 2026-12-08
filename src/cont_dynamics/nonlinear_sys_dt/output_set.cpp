// output_set - the set of the outputs y = g(x, u) of a discrete-time nonlinear system
//
// The output equation is linearized at the centers of the states R and the inputs U, and the
// remainder of tensor_order_output is added: at order 2 the Hessians over the boxes of R and U give
// the box 1/2 dz' max|H_i| dz; at order 3 the Hessian at the point maps the set, and the third
// derivatives over the boxes bound the rest. A linear output equation has no error. For the
// reachable sets of the states, the outputs and their errors come at every time point.
//
// Raises Error::wrong_value if R has no time points; Error::not_supported or
// Error::dimension_mismatch if X or U is no single zonotope of the right dimension.
//
// Syntax:
//           Y = sys.output_set(R, problem, alg);
//           [Y, error] = sys.output_set(X, U, alg);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states, m inputs and r outputs
//           R - the reachable sets of the states, with at least one time point
//           problem - the reach problem that R was computed for; its input_set is used
//           X - one zonotope of the states, of dimension n
//           U - one zonotope of the inputs, of dimension m; none: the input 0
//           alg - alg::DiscreteLinearization: tensor_order_output (2 or 3) and compute_output_set
//
// Outputs:
//           Y - the output sets time_point[k] and their errors error[k] at every time point of R;
//             with compute_output_set off, the states themselves and no error; for one set, the
//             zonotope of the outputs
//           error - the linearization error that was added to the outputs
//
// See also: reach, post

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Laura Luetzow
// CORA: contDynamics/@contDynamics/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cont_dynamics/nonlinear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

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
    Zonotope first = (R - P.p_x).linear_map(P.J.x);
    if (P.Uset) {
        first = first + (*P.Uset - P.p_u).linear_map(P.J.u);
    }
    return first;
}

/// The error of order 2: the Hessians over the boxes, the largest |z| of the boxes.
Zonotope aux_error_second_order(const NonlinearSys &g, const Expansion &P, const Interval &Ix,
                                const std::optional<Interval> &Iu, int64_t r) {
    const Tensor x_col = Ix.inf().expand_dims(-1), x_hi = Ix.sup().expand_dims(-1);
    std::optional<Range> u_box;
    if (Iu) {
        u_box = Range(Iu->inf().expand_dims(-1), Iu->sup().expand_dims(-1));
    }
    std::vector<Tensor> dz = priv_column_entries(x_col.abs().maximum(x_hi.abs()));
    if (Iu) {
        for (Tensor &e : priv_column_entries(
                 Iu->inf().expand_dims(-1).abs().maximum(Iu->sup().expand_dims(-1).abs()))) {
            dz.push_back(std::move(e));
        }
    }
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
    if (Iu) {
        IUr = Interval(Iu->inf() - P.p_u, Iu->sup() - P.p_u);
    }
    const std::optional<Interval> third =
        priv_third_order_box(g, Interval(Ix.inf() - P.p_x, Ix.sup() - P.p_x), IUr, P.p_x, P.p_u);
    if (third) {
        error = error + *third;
    }
    return error;
}

/// The error: none for a linear output equation.
Zonotope aux_error(const NonlinearSys &g, const Expansion &P, const Zonotope &R,
                   const alg::DiscreteLinearization &alg, int64_t r) {
    if (g.is_affine()) {
        return Zonotope(P.y0.zeros_like({r}), P.y0.zeros_like({0, r}));
    }
    const Interval Ix = R.interval();
    std::optional<Interval> Iu;
    if (P.Uset) {
        Iu = P.Uset->interval();
    }
    return alg.tensor_order_output == 2 ? aux_error_second_order(g, P, Ix, Iu, r)
                                        : aux_error_third_order(g, P, R, Ix, Iu);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::output_set of the reachable sets are wrong.
void aux_check_inputs(const ReachSet<> &R) {
    if (!(!R.time_point.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("output_set: the reachable set has no time points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinearSysDT::output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                                      const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(R);
    }

    // 1.a a tensor of the type of the sets
    const Tensor &like = R.time_point[0].center();

    // 1.b the input set
    const std::optional<Zonotope> U = priv_input_set(*this, like, problem.input_set);

    // 2.a the output sets, on the time grid of the states
    ReachSet<> Y;

    // 2.b the time step of the states
    Y.time_step = R.time_step;

    // 3. the outputs of every time point and their errors: of the states, or the states themselves
    for (const Zonotope &X : R.time_point) {
        auto [y, error] = alg.compute_output_set
                              ? output_set(X, U, alg)
                              : std::make_pair(X, Zonotope(like.zeros_like({dim()}),
                                                           like.zeros_like({0, dim()})));
        Y.time_point.push_back(std::move(y));
        Y.error.push_back(std::move(error));
    }

    // 4. the output sets
    return Y;
}

std::pair<Zonotope, Zonotope>
NonlinearSysDT::output_set(const Zonotope &R, const std::optional<Zonotope> &U,
                           const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_sets("output_set", R, U);
        validate_options(alg);
    }

    // 1. the expansion point, and the output equation and its Jacobians there
    const Expansion P = aux_point(*this, R, U);

    // 2.a the linear part of the expansion
    const Zonotope first = aux_linear_part(P, R);
    // 2.b the error of the expansion
    const Zonotope error = aux_error(output_, P, R, alg, output_dim());

    // 3. the output set: the linear part around the value at the point, plus the error
    return {(first + P.y0) + error, error};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
