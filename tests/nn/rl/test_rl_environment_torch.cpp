// test_rl_environment_torch - CORA's control environment: reset, point steps, set-valued steps
//
// (a double integrator under a constant action: the state after dt is the closed form); the
// initial states of every mode of CORA's initialOps lie where it says (the interval, its center, a
// corner, the lower and upper bound), reproducibly by the seed of the environment and without
// torch's global generator; an episode ends at max_steps (terminated as CORA's, or truncated) and
// on a collision, which the flag collision_check can switch off; N environments run side by side;
// the reachable set of a set-valued step contains the points of the step started from the points of
// the set of states and the set of actions.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: the Runge-Kutta step of the plant is exact for a flow that is a polynomial of degree 4
// PROPERTY: nn/rl/@ctrlEnvironment/step.m
// CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
// CORA: nn/rl/@ctrlEnvironment/reset.m
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "rl_testing.h"
#include "testing.h"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::nn::rl;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The double integrator x1' = x2, x2' = u: the action is a constant acceleration.
NonlinearSys aux_plant() {
    return NonlinearSys([](const std::vector<Expr> &x,
                           const std::vector<Expr> &u) { return std::vector<Expr>{x[1], u[0]}; },
                        2, 1);
}

/// The reward -|x1| - 0.01 |x2| at the end of the trajectory, the collision |x| < 0.05 at any time.
RewardFn aux_reward() {
    return [](const torch::Tensor &x, const torch::Tensor &) {
        return -(x.select(1, x.size(1) - 1).abs() * torch::tensor({1.0, 0.01}, x.options())).sum(1);
    };
}

CollisionFn aux_collision() {
    return [](const torch::Tensor &x) { return (x.abs() < 0.05).all(2).all(1); };
}

EnvOptions aux_options(const std::string &device) {
    EnvOptions o;
    o.x0_inf = {-1.0, -2.0};
    o.x0_sup = {3.0, 2.0};
    o.dt = 0.1, o.time_step = 0.025, o.max_step = 0.025, o.max_steps = 3;
    o.device = device;
    return o;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : rl_test::devices()) {
        // the step is the closed form of the flow
        {
            EnvOptions o = aux_options(device);
            o.initial = EnvOptions::Initial::sup;
            CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
            check(env.observation_dim() == 2 && env.action_dim() == 1 && env.num_envs() == 1,
                  "the dimensions");
            const torch::Tensor x0 = env.reset();
            const StepResult r = env.step(torch::tensor(
                {{2.0}}, torch::TensorOptions().dtype(torch::kDouble).device(device)));
            // a step is the closed form of the flow
            const double x1 = 3.0 + 2.0 * 0.1 + 2.0 * 0.01 / 2, x2 = 2.0 + 2.0 * 0.1;
            check(std::abs(r.observation[0][0].item<double>() - x1) < 1e-12 &&
                      std::abs(r.observation[0][1].item<double>() - x2) < 1e-12,
                  "a step is the closed form of the flow");
            check(std::abs(r.reward[0].item<double>() + (std::abs(x1) + 0.01 * std::abs(x2))) <
                          1e-12 &&
                      x0.size(1) == 2,
                  "the reward is that of the trajectory");
            check(!r.terminated[0].item<bool>() && !r.truncated[0].item<bool>() &&
                      env.step_number() == 2,
                  "the first step goes on");
        }
        // the initial states of the modes
        {
            const std::pair<EnvOptions::Initial, std::vector<double>> fixed[] = {
                {EnvOptions::Initial::center, {1.0, 0.0}},
                {EnvOptions::Initial::inf, {-1.0, -2.0}},
                {EnvOptions::Initial::sup, {3.0, 2.0}}};
            for (const auto &[mode, want] : fixed) {
                EnvOptions o = aux_options(device);
                o.initial = mode;
                CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
                // a fixed initial state is the interval's center, lower or upper bound
                const torch::Tensor x = env.reset().cpu();
                check(std::abs(x[0][0].item<double>() - want[0]) < 1e-14 &&
                          std::abs(x[0][1].item<double>() - want[1]) < 1e-14,
                      "a fixed initial state is the interval's center, lower or upper bound");
            }
            EnvOptions o = aux_options(device);
            o.num_envs = 64;
            torch::manual_seed(3);
            const torch::Tensor before = torch::rand({2});
            // the draws are seeded and leave torch's generator alone
            o.initial = EnvOptions::Initial::uniform;
            CtrlEnvironment u1(aux_plant(), aux_reward(), aux_collision(), o),
                u2(aux_plant(), aux_reward(), aux_collision(), o);
            torch::manual_seed(3);
            const torch::Tensor a = u1.reset().cpu(), b = u2.reset().cpu();
            check(torch::equal(a, b) && torch::equal(torch::rand({2}), before),
                  "the draws are seeded and leave torch's generator alone");
            check((a.select(1, 0) >= -1).all().item<bool>() &&
                      (a.select(1, 0) <= 3).all().item<bool>() &&
                      (a.select(1, 1) >= -2).all().item<bool>() &&
                      (a.select(1, 1) <= 2).all().item<bool>() && a.std().item<double>() > 0.1,
                  "uniform initial states fill the interval");
            o.initial = EnvOptions::Initial::symmetric;
            CtrlEnvironment sym(aux_plant(), aux_reward(), aux_collision(), o);
            const torch::Tensor c = sym.reset().cpu();
            const torch::Tensor corner = ((c.select(1, 0) == -1) | (c.select(1, 0) == 3)) &
                                         ((c.select(1, 1) == -2) | (c.select(1, 1) == 2));
            check(corner.all().item<bool>() && c.size(0) == 64,
                  "symmetric initial states are corners of the interval");
            // N environments side by side, each by its own action
            o.initial = EnvOptions::Initial::center;
            o.num_envs = 3;
            CtrlEnvironment three(aux_plant(), aux_reward(), aux_collision(), o);
            three.reset();
            const StepResult r = three.step(
                torch::tensor({{-1.0}, {0.0}, {1.0}},
                              torch::TensorOptions().dtype(torch::kDouble).device(device)));
            check(r.observation.size(0) == 3 && r.reward.size(0) == 3 &&
                      r.observation[2][1].item<double>() > r.observation[0][1].item<double>(),
                  "three environments step by their own actions");
        }
        // the end of an episode
        {
            const auto zero =
                torch::zeros({1, 1}, torch::TensorOptions().dtype(torch::kDouble).device(device));
            for (const bool terminal : {true, false}) {
                EnvOptions o = aux_options(device);
                o.initial = EnvOptions::Initial::sup;
                o.time_limit_terminal = terminal;
                CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
                env.reset();
                StepResult r = env.step(zero);
                r = env.step(zero);
                const StepResult last = env.step(zero);
                check(last.terminated[0].item<bool>() == terminal &&
                          last.truncated[0].item<bool>() == !terminal &&
                          !r.terminated[0].item<bool>(),
                      "the time limit is terminal (CORA's) or truncated");
            }
            // a collision ends the episode, unless it is switched off
            for (const bool check_collision : {true, false}) {
                EnvOptions o = aux_options(device);
                o.initial = EnvOptions::Initial::center;
                o.x0_inf = {0.0, 0.0};
                o.x0_sup = {0.0, 0.0};
                o.collision_check = check_collision;
                CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
                env.reset();
                const StepResult r = env.step(zero);
                // a collision ends the episode
                check(r.terminated[0].item<bool>() == check_collision &&
                          !r.truncated[0].item<bool>(),
                      "a collision ends the episode");
                // the flags are where the states are (a CPU flag broke the steps on CUDA)
                check(r.terminated.device() == r.observation.device() &&
                          r.truncated.device() == r.observation.device(),
                      "the flags are on the environment's device (" + device + ")");
            }
            EnvOptions o = aux_options(device);
            CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
            check(test::raises([&] { env.step(zero); }, Error::wrong_value),
                  "a step needs a reset first");
            env.reset();
            check(test::raises([&] { env.step(torch::zeros({2, 1}, torch::kDouble)); },
                               Error::dimension_mismatch),
                  "the action has a row per environment");
            o.dt = -1;
            check(test::raises(
                      [&] { CtrlEnvironment bad(aux_plant(), aux_reward(), aux_collision(), o); },
                      Error::out_of_domain),
                  "dt must be positive");
        }
        // the set-valued step contains the points' steps
        {
            EnvOptions o = aux_options(device);
            o.time_step = 0.05;
            o.max_steps = 2;
            CtrlEnvironment env(aux_plant(), aux_reward(), aux_collision(), o);
            const auto sets = torch::TensorOptions().dtype(torch::kDouble).device(device);
            check(test::raises(
                      [&] {
                          env.step_set(env.initial_set(EnvOptions::Initial::center),
                                       env.initial_set(EnvOptions::Initial::center), 1);
                      },
                      Error::wrong_value),
                  "a set-valued step needs the functions of the sets");
            // the functions of the sets
            env.set_set_functions(
                [](const ReachSet<> &R) {
                    // the direction on the device of the sets (the environment's)
                    const Zonotope &last = R.time_point.back();
                    return -last
                                .support_function(from_torch(torch::tensor(
                                    {1.0, 0.0, 0.0}, to_torch(last.center()).options())))
                                .item();
                },
                [](const ReachSet<> &) { return false; });
            // states 0.5 +- 0.1, 0 +- 0.2 and an action 1 +- 0.5 sharing the first generator
            const Zonotope X(from_torch(torch::tensor({0.5, 0.0}, sets)),
                             from_torch(torch::tensor({{0.1, 0.0}, {0.0, 0.2}}, sets)));
            const Zonotope U(from_torch(torch::tensor({1.0}, sets)),
                             from_torch(torch::tensor({{0.5}, {0.25}}, sets)));
            const SetStep s = env.step_set(X, U, 1);
            check(!s.done && s.reward < 0,
                  "the set-valued step goes on, with the reward of the set function");
            const Zonotope end = s.reach.time_point.back();
            bool inside = true;
            // the corners of X and of U: x1(dt) = x1 + x2 dt + u dt^2 / 2, x2(dt) = x2 + u dt
            for (const double a : {-1.0, 1.0}) {
                for (const double b : {-1.0, 1.0}) {
                    // the factors a and b of the generators move the states and the action together
                    const double x1 = 0.5 + 0.1 * a, x2 = 0.2 * b, u = 1.0 + 0.5 * a + 0.25 * b;
                    const double e1 = x1 + x2 * 0.1 + u * 0.005, e2 = x2 + u * 0.1;
                    // the directions on the device of the set
                    const torch::TensorOptions on = to_torch(end.center()).options();
                    for (const double sign : {-1.0, 1.0}) {
                        const double hi1 =
                            end.support_function(from_torch(torch::tensor({sign, 0.0, 0.0}, on)))
                                .item();
                        const double hi2 =
                            end.support_function(from_torch(torch::tensor({0.0, sign, 0.0}, on)))
                                .item();
                        inside = inside && sign * e1 <= hi1 + 1e-9 && sign * e2 <= hi2 + 1e-9;
                    }
                }
            }
            check(inside, "the reachable set contains the end points of the corners");
            check(s.state.dim() == 2, "the next states are the states' dimensions");
        }
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
