// reach - the reachable sets of x' = A x + B u + c with A in a matrix zonotope, for every u(t) in U
//
// The center of the input set becomes the constant input u_trans and the set loses it; without an
// input set both are the origin. init_reach computes the first step and post every further one; the
// steps cover [0, t_final] in floor(t_final / time_step) steps (up to the step-count tolerance).
// Sets that explode are not detected. Raises Error::wrong_value if there is no initial set, t_final
// is not finite or below one time_step, or an option is invalid; Error::dimension_mismatch if the
// input set does not fit the m columns of B; Error::not_supported if the problem sets a field that
// this system does not use.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, custom);
//
// Inputs:
//           sys - a linear parametric system
//           problem - the reach problem:
//             initial_set - the set X0, a zonotope of dimension n (required)
//             input_set - the set U of u(t), a zonotope of dimension m (needs B), or none
//             t_final - the time horizon, finite and at least one time_step
//           alg - alg::LinParamStandard with time_step (required), taylor_terms, zonotope_order,
//             intermediate_terms and comp_time_point
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R.time_interval - the set of each step over [k dt, (k+1) dt]
//           R.time_point - with comp_time_point, X0 and the set at the end of each step; else empty
//           R.time_step - the step size dt
//
// See also: init_reach, post, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/lin_param_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/lin_param_reach.h"
#include "cora/cont_dynamics/algorithms/lin_param_standard.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The input set without its center, which is the constant input u_trans; the zero set if
/// there is no input set.
std::pair<Zonotope, Tensor> aux_input_split(const Zonotope &R0,
                                            const std::optional<Zonotope> &input, int64_t m) {
    Zonotope U = Zonotope(R0.center().zeros_like({m}), R0.center().zeros_like({0, m}));
    Tensor u_trans = U.center();
    if (input) {
        U = *input;
        bool shifted = false;
        for (double v : U.center().data()) {
            shifted = shifted || v != 0;
        }
        if (shifted) {
            u_trans = U.center();
            U = U - u_trans;
        }
    }
    return {U, u_trans};
}

/// The reach set with the initial set as its first time point, if the time points are computed.
ReachSet<> aux_initial_sets(const Zonotope &R0, const alg::LinParamStandard &a) {
    ReachSet<> out;
    out.time_step = a.time_step;
    if (a.comp_time_point) {
        out.time_point.push_back(R0);
    }
    return out;
}

/// The sets of a step appended to the reach set.
void aux_append_step(ReachSet<> &out, const LinParamStep &R) {
    out.time_interval.push_back(R.time_interval);
    if (R.time_point) {
        out.time_point.push_back(*R.time_point);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the problem of LinParamSys::reach is wrong, for a horizon of at least `least_horizon`.
void aux_check_problem(const LinParamSys &self, const ReachProblem<> &problem, double least_horizon,
                       const std::optional<Tensor> &B) {
    // the fields the system uses
    reject_unused("reach", problem, Uses::nothing);
    // an initial set, a positive horizon of at least one step, an input set of B's columns
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    }
    if (!(std::isfinite(problem.t_final) && problem.t_final >= least_horizon)) {
        CORA_FAIL(Error::wrong_value,
                  "reach: t_final must be finite and at least one time_step, got " +
                      std::to_string(problem.t_final));
    }
    if (!(!problem.input_set || (B && problem.input_set->dim() == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the input set needs B and its " + std::to_string(self.input_dim()) +
                      " columns, got the dimension " + std::to_string(problem.input_set->dim()));
    }
}

/// Raises if the inputs of LinParamSys::reach are wrong.
void aux_check_inputs(const LinParamSys &self, const ReachProblem<> &problem,
                      const alg::LinParamReach &alg, const std::optional<Tensor> &B) {
    const auto &a = std::get<alg::LinParamStandard>(alg);
    validate_options(a);
    aux_check_problem(self, problem, a.time_step, B);
}

/// Raises if the inputs of LinParamSys::reach with an algorithm of one's own are wrong.
void aux_check_inputs(const LinParamSys &self, const ReachProblem<> &problem,
                      const alg::CustomOf<ReachSet<>, LinParamSys, ReachProblem<>> &alg,
                      const std::optional<Tensor> &B) {
    validate_options(alg);
    aux_check_problem(self, problem, 0.0, B);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinParamSys::reach(const ReachProblem<> &problem, const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, B_);
    }

    // 1. the algorithm of the standard form
    const auto &a = std::get<alg::LinParamStandard>(alg);
    // 2. the input set without its center, which is the constant input
    const auto [U, u_trans] =
        aux_input_split(*problem.initial_set, problem.input_set, B_ ? input_dim() : 1);
    // 3. the reach set, starting with the initial set
    ReachSet<> out = aux_initial_sets(*problem.initial_set, a);
    // 4. the first step
    LinParamStep R = init_reach(*problem.initial_set, U, u_trans, a);
    // 5. the steps of 0:dt:t_final: the sets of each, then the next step
    for (int k = 0;
         k < static_cast<int>(std::floor(problem.t_final / a.time_step + numerics::kStepCount));
         ++k) {
        if (k > 0) {
            R = priv_next_step(R, a);
        }
        aux_append_step(out, R);
    }
    // 6. the reach set
    return out;
}


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<>
LinParamSys::reach(const ReachProblem<> &problem,
                   const alg::CustomOf<ReachSet<>, LinParamSys, ReachProblem<>> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg, B_);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
