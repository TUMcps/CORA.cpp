// environment - the constructor of CtrlEnvironment, checked
//
// The plant, the closed loop of the set-valued steps (the plant extended by the action as m
// constant states, a system without inputs on n + m states), the reward and the collision check,
// the seeded generator of the initial states and the device of the tensors. Raises
// Error::wrong_value if the plant has no inputs or the reward or the collision function is empty,
// and the errors of EnvOptions::validate for the options.
//
// Syntax:
//           CtrlEnvironment env(plant, reward, collision, options);
//
// Inputs:
//           plant - the nonlinear system x' = f(x, u), with at least one input (the action)
//           reward - a function of the trajectories (N, T, n) and the times (T) to the rewards (N)
//           collision - a function of the trajectories (N, T, n) to a flag per environment (N)
//           options - the EnvOptions; the default is EnvOptions()
//
// Outputs:
//           env - the environment, before its first reset
//
// See also: cora/nn/rl/environment.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::dynamics;
using namespace cora::tensor;

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The plant x' = f(x, u) with the action as m more states that stay constant: the system without
/// inputs on n + m states.
NonlinearSys aux_closed_loop(const NonlinearSys &plant) {
    const int64_t n = plant.dim(), m = plant.input_dim();
    std::vector<Expr> components = plant.expressions();
    for (int64_t i = 0; i < m; ++i) {
        components.emplace_back(0.0);
    }
    return NonlinearSys([components](const std::vector<Expr> &) { return components; }, n + m);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// the environment
CtrlEnvironment::CtrlEnvironment(const NonlinearSys &plant, RewardFn reward, CollisionFn collision,
                                 const EnvOptions &options)
    : plant_(plant), closed_loop_(aux_closed_loop(plant)), reward_(std::move(reward)),
      collision_(std::move(collision)), options_(options),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(options.seed)),
      tensor_options_(
          torch::TensorOptions().dtype(torch::kFloat64).device(torch_device(options.device))) {
    // 1. fail without inputs or reward and collision
    if (!(plant.input_dim() > 0 && reward_ && collision_)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("CtrlEnvironment: the plant needs inputs (the action), and a reward "
                              "and a collision function"));
    }
    // 2. validate the options
    options_.validate(plant.dim());
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
