// reach - the reachable states and outputs of x(k+1) = A x + B u + c + E w, as CORA's reach
//
// The algorithm "standard": R(k+1) = A R(k) + B (U + u(k)) + c + E W, reduced to zonotope_order
// times n generators by Girard's method, and the outputs of every R(k) by output_set. Here the
// initial set is the set of the initial states and U the deviation of the input from the nominal
// input problem.input (CORA's U and uTransVec).
//
// Syntax:
//           R = sys.reach(problem, alg::DiscreteStandard{});
//
// Inputs:
//           problem - initial_set, input_set, disturbance_set, noise_set, input, t_final
//           alg - alg::DiscreteStandard (zonotope_order)
//
// Outputs:
//           R - the states and outputs at the times k*dt, k = 0..t_final/dt
//
// See also: output_set, simulate
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Reach set computation and control synthesis for
//        discrete-time dynamical systems with disturbances", Automatica 47(7), 2011, pp. 1414-1426.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"

#include <variant>

namespace cora {


// ===========================================  MAIN  =========================================== //

ReachSetDT LinearSysDT::reach(const DiscreteProblem &problem,
                              const alg::LinearDiscreteReach &alg) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(problem.initial_set && problem.initial_set->dim() == dim(),
               Error::dimension_mismatch,
               [] { return std::string("reach: the initial set of the states is required"); });
    CORA_CHECK(!problem.input_set || (B_ && problem.input_set->dim() == input_dim()),
               Error::dimension_mismatch,
               [] { return std::string("reach: U needs B and the input dimension"); });
    CORA_CHECK(!problem.disturbance_set ||
                   (E_ && problem.disturbance_set->dim() == disturbance_dim()),
               Error::dimension_mismatch,
               [] { return std::string("reach: W needs E and its dimension"); });
    // the horizon and the options of the algorithm
    CORA_CHECK(problem.t_final > 0, Error::wrong_value,
               [] { return std::string("reach: t_final must be positive"); });
    if (checks.on()) std::visit([](const auto &a) { a.validate(); }, alg);
    const int order = std::get<alg::DiscreteStandard>(alg).zonotope_order;
    const int64_t steps = priv_steps(*this, problem.t_final, "reach");
    const int64_t m = input_dim();
    CORA_CHECK(!problem.input ||
                   (problem.input->shape().back() == m &&
                    (problem.input->ndim() == 1 || problem.input->shape()[0] >= steps)),
               Error::dimension_mismatch,
               [] { return std::string("reach: input must be (m) or one row per step"); });
    // end of input checks ---

    // the uncertain input of step k mapped by B, with the constant offset
    const auto input_of = [&](int64_t k) -> std::optional<Zonotope> {
        if (!B_) return std::nullopt;
        const Tensor u = problem.input ? (problem.input->ndim() == 1
                                              ? *problem.input
                                              : problem.input->slice(0, k, k + 1).squeeze(0))
                                       : B_->zeros_like(Shape{m});
        if (problem.input_set) return (*problem.input_set + u).linear_map(*B_);
        return std::nullopt;
    };
    ReachSetDT R;
    R.time_step = time_step_;
    Zonotope X = *problem.initial_set;
    for (int64_t k = 0; k < steps; ++k) {
        R.states.push_back(X);
        R.outputs.push_back(output_set(X, problem, k));
        X = X.linear_map(A_);
        if (const std::optional<Zonotope> U = input_of(k))
            X = X + *U;
        else if (B_ && problem.input) {
            // a nominal input without uncertainty is a translation
            const Tensor u = problem.input->ndim() == 1
                                 ? *problem.input
                                 : problem.input->slice(0, k, k + 1).squeeze(0);
            X = X + B_->matmul(u.reshape(Shape{m, 1})).reshape(Shape{dim()});
        }
        if (c_) X = X + *c_;
        if (problem.disturbance_set) X = X + problem.disturbance_set->linear_map(*E_);
        X = X.reduce(order);
    }
    R.states.push_back(X);
    R.outputs.push_back(output_set(X, problem, steps));
    return R;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
