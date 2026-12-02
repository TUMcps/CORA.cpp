// step_set - one set-valued control step
//
// The plant extended by the action as constant states, from the zonotope of the states and the
// action (over the same generators, zero-padded as CORA's aux_appendAction), over dt by the
// reach of the nonlinear system; a step that cannot be computed is CORA's reward -1e8 and done.
//
// Syntax:
//           SetStep s = env.step_set(state, action, step_number);
//
// Inputs:
//           state - a zonotope of the states
//           action - a zonotope of the actions
//           step_number - the number of the control step
//
// Outputs:
//           s - the next state set, the reward, the end of the episode and the reachable set
//
// See also: step, initial_set, cora/nn/rl/environment.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"
#include "nn/rl/environment/private/priv_backend.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first n dimensions of the zonotope.
Zonotope aux_project(const Zonotope &Z, int64_t n) {
    const torch::Tensor c = to_torch(Z.center()), G = to_torch(Z.generators());
    return Zonotope(from_torch(c.narrow(-1, 0, n)), from_torch(G.narrow(-1, 0, n)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

SetStep CtrlEnvironment::step_set(const Zonotope &state, const Zonotope &action,
                                  int64_t step_number) const {
    // check inputs
    InputChecks checks;

    // called from benchmark too, whose entry has the checks: raise either way
    if (!(set_reward_ && set_collision_))
        CORA_FAIL(Error::wrong_value, "CtrlEnvironment::step_set: set the functions of the "
                                      "set-valued steps (set_set_functions)");
    const int64_t n = plant_.dim();
    const BackendScope scope(priv_backend(tensor_options_.device()));
    // the states' generators zero-padded to the action's, then the action's beside them
    const torch::Tensor Gx = to_torch(state.generators()), Gu = to_torch(action.generators());
    const int64_t q = std::max(Gx.size(0), Gu.size(0));
    const auto rows = [&](const torch::Tensor &G) {
        return torch::cat({G, torch::zeros({q - G.size(0), G.size(1)}, G.options())}, 0);
    };
    const torch::Tensor c = torch::cat({to_torch(state.center()), to_torch(action.center())}, 0);
    const Zonotope R0(from_torch(c), from_torch(torch::cat({rows(Gx), rows(Gu)}, 1)));
    ReachProblem problem;
    problem.initial_set = R0;
    problem.t_final = options_.dt;
    alg::Linearization alg = options_.reach;
    alg.time_step = options_.time_step;
    SetStep out{state, 0.0, false, {}, false};
    try {
        out.reach = closed_loop_.reach(problem, alg);
    } catch (const Error &) {
        // the sets of the step cannot be computed: CORA's reward -1e8 and the end of the episode
        out.reward = -1e8;
        out.done = true;
        out.failed = true;
        return out;
    }
    out.reward = set_reward_(out.reach);
    // the next states: the last time point without the action's dimensions
    out.state = aux_project(out.reach.time_point.back(), n);
    ReachSet<> projected = out.reach;
    for (Zonotope &Z : projected.time_point) Z = aux_project(Z, n);
    out.done = step_number == options_.max_steps ||
               (set_collision_(projected) && options_.collision_check);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
