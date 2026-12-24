// lin_param_standard - the algorithm "standard" of LinParamSys::reach
//
// The center of the input set becomes the constant input u_trans and the set loses it; without an
// input set both are the origin. The first step starts from the initial set, every further one
// from the step before; the steps cover [0, t_final] in ceil(t_final / time_step - 1e-9) steps of
// horizon_step, as those of the other systems. Sets that explode are not detected.
// With comp_time_point false the sets at the end of the steps are not computed, which the steps of
// the library do not allow: the algorithm computes its result with run. With invariant_box,
// time_interval has invariant_steps further sets, which hold every later state
// (private/priv_all_times.cpp).
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a linear parametric system
//           problem - initial_set, input_set (needs B) and t_final
//
// Outputs:
//           R.time_interval - the set of each step over [k dt, (k+1) dt]
//           R.time_point - with comp_time_point, X0 and the set at the end of each step; else empty
//           R.time_step - the step size dt
//
// See also: lin_param_standard.h, LinParamSys::reach, LinParamSys::init_reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linParamSys/initReach.m
// CORA: contDynamics/@linParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/lin_param_sys/private/priv_one_param.h"
#include "dynamics/linear_sys/private/priv.h"
#include "global/horizon_step.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
ReachSet<> aux_initial_sets(const Zonotope &R0, const LinParamStandard &options) {
    ReachSet<> out;
    out.time_step = options.time_step;
    if (options.comp_time_point) {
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

/// The steps that cover [0, t_final]: the sets of each, the first from the initial step, then the
/// next.
void aux_steps(ReachSet<> &out, LinParamStep R, const LinParamStandard &options, double t_final) {
    const int steps = priv_num_steps(t_final, options.time_step);
    for (int k = 0; k < steps; ++k) {
        if (k > 0) {
            R = R.mappings.one_param ? priv_one_param_next(R, options) : priv_next_step(R, options);
        }
        aux_append_step(out, R);
    }
}

/// Raises if the horizon is below one step.
void aux_check_horizon(const ReachProblem<> &problem, const LinParamStandard &options) {
    if (!(problem.t_final >= options.time_step)) {
        CORA_FAIL(Error::wrong_value, "t_final must be finite and at least one time_step, got " +
                                          std::to_string(problem.t_final));
    }
}

/// Raises if invariant_box and invariant_steps do not fit each other or the system.
void aux_check_box(const LinParamSys &sys, const LinParamStandard &options) {
    if (!options.invariant_box) {
        if (options.invariant_steps != 0) {
            CORA_FAIL(Error::wrong_value,
                      std::string("invariant_steps goes with an invariant_box"));
        }
        return;
    }
    if (sys.type() != ParamType::varying) {
        CORA_FAIL(Error::not_supported,
                  std::string("invariant_box supports parameters that vary in time"));
    }
    const Tensor &box = *options.invariant_box;
    if (!(box.ndim() == 2 && box.size(0) == 2 && box.size(1) == sys.dim() &&
          box.abs().max().item() < std::numeric_limits<double>::infinity() &&
          (box.slice(0, 1, 2) - box.slice(0, 0, 1)).min().item() >= 0)) {
        CORA_FAIL(Error::wrong_value, "invariant_box must be finite, of shape (2, " +
                                          std::to_string(sys.dim()) +
                                          "), no lower bound above its upper one");
    }
    if (options.invariant_steps < 1) {
        CORA_FAIL(Error::wrong_value, "invariant_steps must be at least 1, got " +
                                          std::to_string(options.invariant_steps));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void LinParamStandard::check(const LinParamSys &sys, const ReachProblem<> &problem) const {
    // 1. the horizon holds a step
    aux_check_horizon(problem, *this);
    // 2. a box for all times fits the system
    aux_check_box(sys, *this);
}

ReachSet<> LinParamStandard::run(const LinParamSys &sys, const ReachProblem<> &problem) const {
    // 1. the input set without its center, which is the constant input
    const auto [U, u_trans] =
        aux_input_split(*problem.initial_set, problem.input_set, sys.B() ? sys.input_dim() : 1);
    // 2. the reach set, starting with the initial set; the steps reach t_final
    const LinParamStandard alg = on_horizon(*this, problem.t_final);
    ReachSet<> out = aux_initial_sets(*problem.initial_set, alg);
    // 3. the first step
    LinParamStep R = sys.init_reach(*problem.initial_set, U, u_trans, alg);
    // 4. the sets of each step
    aux_steps(out, R, alg, problem.t_final);
    // 5. with a box, the sets of all later times
    if (alg.invariant_box) {
        priv_all_times(sys, *problem.initial_set, U, u_trans, problem.t_final, alg, out);
    }
    // 6. the reach set
    return out;
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
