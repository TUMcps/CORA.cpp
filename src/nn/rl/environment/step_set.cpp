// step_set - one set-valued control step
//
// The plant extended by the action as constant states, from the zonotope of the states and the
// action (over the same generators, zero-padded), over dt by the reach of the nonlinear system with
// the algorithm of the options; a step whose reachability analysis raises an error has the reward
// -1e8 and is done. Otherwise the reward is that of the reachable set, the next state set its last
// time point without the action's dimensions, and the episode is done at the last step or on a
// collision of the sets. Raises Error::wrong_value if the functions of the set-valued steps are not
// set (set_set_functions).
//
// Syntax:
//           s = env.step_set(state, action, step_number);
//
// Inputs:
//           state - the zonotope of the states
//           action - the zonotope of the actions
//           step_number - the number of the control step, 1 for the first
//
// Outputs:
//           s - the next state set, the reward, whether the episode is done, the reachable set, and
//             whether the reachability analysis failed
//
// See also: step, initial_set, cora/nn/rl/environment.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linearization.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/environment/private/priv_backend.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <algorithm>
#include <cstdint>

using namespace cora::sets;
using namespace cora::dynamics;

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first n dimensions of the zonotope.
Zonotope aux_project(const Zonotope &Z, int64_t n) {
    const torch::Tensor c = to_torch(Z.center()), G = to_torch(Z.generators());
    return Zonotope(from_torch(c.narrow(-1, 0, n)), from_torch(G.narrow(-1, 0, n)));
}

/// Raises if the functions of the set-valued steps are not set. benchmark calls the step too, whose
/// entry has the checks: it raises either way.
void aux_check_set_functions(const SetRewardFn &reward, const SetCollisionFn &collision) {
    if (!(reward && collision)) {
        CORA_FAIL(Error::wrong_value, "CtrlEnvironment::step_set: set the functions of the "
                                      "set-valued steps (set_set_functions)");
    }
}

/// The state's generators zero-padded to the action's, then the action's beside them: the set of
/// the pairs of the state and the action.
Zonotope aux_joint_set(const Zonotope &state, const Zonotope &action) {
    const torch::Tensor Gx = to_torch(state.generators()), Gu = to_torch(action.generators());
    const int64_t q = std::max(Gx.size(0), Gu.size(0));
    const auto rows = [&](const torch::Tensor &G) {
        return torch::cat({G, torch::zeros({q - G.size(0), G.size(1)}, G.options())}, 0);
    };
    const torch::Tensor c = torch::cat({to_torch(state.center()), to_torch(action.center())}, 0);
    return Zonotope(from_torch(c), from_torch(torch::cat({rows(Gx), rows(Gu)}, 1)));
}

/// The reachable sets of the closed loop over one step from R0; where they cannot be computed,
/// the reward -1e8 and the end of the episode.
SetStep aux_reach_step(const NonlinearSys &closed_loop, const Zonotope &state, const Zonotope &R0,
                       const EnvOptions &options) {
    ReachProblem problem;
    problem.initial_set = R0;
    problem.t_final = options.dt;
    alg::Linearization alg = options.reach;
    alg.time_step = options.time_step;
    SetStep out{state, 0.0, false, {}, false};
    try {
        out.reach = closed_loop.reach(problem, alg);
    } catch (const Error &) {
        out.reward = -1e8;
        out.done = true;
        out.failed = true;
    }
    return out;
}

/// Whether the episode is done: at the last step, or on a collision of the sets without the
/// action's dimensions.
bool aux_done(const SetCollisionFn &collision, const ReachSet<> &reach, int64_t n,
              const EnvOptions &options, int64_t step_number) {
    ReachSet<> projected = reach;
    for (Zonotope &Z : projected.time_point) {
        Z = aux_project(Z, n);
    }
    return step_number == options.max_steps || (collision(projected) && options.collision_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

SetStep CtrlEnvironment::step_set(const Zonotope &state, const Zonotope &action,
                                  int64_t step_number) const {
    // check inputs
    InputChecks checks;

    // 1. fail without the functions of the set-valued steps
    aux_check_set_functions(set_reward_, set_collision_);
    // 2. the backend of the environment's device
    const BackendScope scope(priv_backend(tensor_options_.device()));
    // 3. the set of the states and actions
    const Zonotope R0 = aux_joint_set(state, action);
    // 4. the reachable sets of the closed loop over the step
    SetStep out = aux_reach_step(closed_loop_, state, R0, options_);
    // 5. no sets: the end of the episode
    if (out.failed) {
        return out;
    }
    // 6. the reward of the sets
    out.reward = set_reward_(out.reach);
    // 7. the next state: the last time point without the action's dimensions
    out.state = aux_project(out.reach.time_point.back(), plant_.dim());
    // 8. done at the last step or on a collision
    out.done = aux_done(set_collision_, out.reach, plant_.dim(), options_, step_number);
    // 9. the result of the step
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
