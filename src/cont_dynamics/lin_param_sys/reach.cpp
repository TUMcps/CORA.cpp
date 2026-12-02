// reach - the reachable sets of a linear parametric system, as CORA's reach of a linParamSys
//
// As CORA's validateOptions, the input set loses its center, which becomes the constant input
// u_trans (no input set: the origin). The steps cover [0, t_final] as MATLAB's 0:dt:t_final:
// init_reach gives the first, post every further one. CORA's check of a set explosion is not
// ported.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg::LinParamStandard{.time_step = 0.01});
//
// Inputs:
//           problem - initial_set (n), input_set (m, needs B; optional), t_final > 0
//           alg - alg::LinParamStandard
//
// Outputs:
//           R - time_interval[k] over [k dt, (k+1) dt], time_point[k] at k dt (or none)
//
// See also: init_reach, post, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/lin_param_sys/private/priv.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::reach are wrong.
void aux_check_inputs(const LinParamSys &self, const ReachProblem<> &problem,
                      const alg::LinParamStandard &a, const std::optional<Tensor> &B) {
    // the fields the system uses
    reject_unused("reach", problem, Uses::nothing);
    // an initial set, a positive horizon of at least one step, an input set of B's columns
    if (!(problem.initial_set.has_value()))
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    if (!(std::isfinite(problem.t_final) && problem.t_final >= a.time_step))
        CORA_FAIL(Error::wrong_value,
                  "reach: t_final must be finite and at least one time_step, got " +
                      std::to_string(problem.t_final));
    if (!(!problem.input_set || (B && problem.input_set->dim() == self.input_dim())))
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the input set needs B and its " + std::to_string(self.input_dim()) +
                      " columns, got the dimension " + std::to_string(problem.input_set->dim()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinParamSys::reach(const ReachProblem<> &problem, const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;

    const auto &a = std::get<alg::LinParamStandard>(alg);
    if (checks.on()) a.validate();

    if (checks.on()) aux_check_inputs(*this, problem, a, B_);

    const Zonotope &R0 = *problem.initial_set;
    // the input set without its center, which is the constant input (CORA's uTrans)
    const int64_t m = B_ ? input_dim() : 1;
    Zonotope U = Zonotope(R0.center().zeros_like({m}), R0.center().zeros_like({0, m}));
    Tensor u_trans = U.center();
    if (problem.input_set) {
        U = *problem.input_set;
        bool shifted = false;
        for (double v : U.center().data()) shifted = shifted || v != 0;
        if (shifted) {
            u_trans = U.center();
            U = U - u_trans;
        }
    }
    // the steps of 0:dt:t_final
    const auto steps =
        static_cast<int>(std::floor(problem.t_final / a.time_step + numerics::kStepCount));
    ReachSet<> out;
    out.time_step = a.time_step;
    if (a.comp_time_point) out.time_point.push_back(R0);
    LinParamStep R = init_reach(R0, U, u_trans, a);
    for (int k = 0; k < steps; ++k) {
        // the sets of step k, then the next step
        if (k > 0) R = priv_next_step(R, a);
        out.time_interval.push_back(R.time_interval);
        if (R.time_point) out.time_point.push_back(*R.time_point);
    }
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
