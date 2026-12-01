// priv_environment - CORA's control environment on the device
//
// See cora/nn/rl/environment.h. A control step integrates the plant with the action held over
// dt by NonlinearSys::simulate (Runge-Kutta 4 on all environments at once, on the device) and
// samples the trajectory every time_step; the reward and the collision check read it. The
// set-valued step is CORA's: the plant extended by the action as constant states, from the zonotope
// of the states and the action, over dt by the reach of the nonlinear system.
//
// Syntax:
//           CtrlEnvironment env(plant, reward, collision, options);   obs = env.reset();
//
// See also: cora/nn/rl/environment.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
// CORA: nn/rl/@ctrlEnvironment/reset.m
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The plant x' = f(x, u) with the action as m more states that stay constant (CORA's
/// aux_computeProperties): the system without inputs on n + m states.
NonlinearSys aux_closed_loop(const NonlinearSys &plant) {
    const int64_t n = plant.dim(), m = plant.input_dim();
    std::vector<Expr> components = plant.expressions();
    for (int64_t i = 0; i < m; ++i) components.emplace_back(0.0);
    return NonlinearSys([components](const std::vector<Expr> &) { return components; }, n + m);
}

/// The name of the backend of tensors on the device ("torch:cpu", "torch:cuda:0").
std::string aux_backend(const torch::Device &device) { return "torch:" + device.str(); }

/// The states (N, n) of a trajectory at each time as (N, T, n).
torch::Tensor aux_stack(const std::vector<Tensor> &trajectory) {
    std::vector<torch::Tensor> rows;
    for (const Tensor &x : trajectory) rows.push_back(to_torch(x));
    return torch::stack(rows, 1);
}

/// The first n dimensions of the zonotope.
Zonotope aux_project(const Zonotope &Z, int64_t n) {
    const torch::Tensor c = to_torch(Z.center()), G = to_torch(Z.generators());
    return Zonotope(from_torch(c.narrow(-1, 0, n)), from_torch(G.narrow(-1, 0, n)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The options -------------------------------------------------------------------------------------

alg::Linearization EnvOptions::defaults() {
    alg::Linearization alg;
    alg.time_step = 0.01;
    alg.taylor_terms = 4;
    alg.zonotope_order = 200;
    alg.tensor_order = 3;
    alg.error_order = 10;
    alg.intermediate_order = 50;
    return alg;
}

// the checks of the options
void EnvOptions::validate(int64_t n) const {
    if (int64_t(x0_inf.size()) != n || int64_t(x0_sup.size()) != n)
        CORA_FAIL(Error::dimension_mismatch,
                  "EnvOptions: x0_inf and x0_sup have " + std::to_string(n) + " entries");
    for (int64_t i = 0; i < n; ++i)
        if (!(x0_inf[size_t(i)] <= x0_sup[size_t(i)]))
            CORA_FAIL(Error::wrong_value, "EnvOptions: x0_inf must not exceed x0_sup");
    if (!(dt > 0 && time_step > 0 && time_step <= dt && max_step > 0 && max_steps >= 1 &&
          num_envs >= 1))
        CORA_FAIL(Error::out_of_domain, "EnvOptions: dt > 0, 0 < time_step <= dt, max_step > 0, "
                                        "max_steps >= 1 and num_envs >= 1");
}

// the environment
CtrlEnvironment::CtrlEnvironment(NonlinearSys plant, RewardFn reward, CollisionFn collision,
                                 const EnvOptions &options)
    : plant_(plant), closed_loop_(aux_closed_loop(plant)), reward_(std::move(reward)),
      collision_(std::move(collision)), options_(options),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(options.seed)),
      tensor_options_(
          torch::TensorOptions().dtype(torch::kFloat64).device(torch_device(options.device))) {
    if (!(plant.input_dim() > 0 && reward_ && collision_))
        CORA_FAIL(Error::wrong_value,
                  std::string("CtrlEnvironment: the plant needs inputs (the action), and a reward "
                              "and a collision function"));
    options_.validate(plant.dim());
}

void CtrlEnvironment::set_set_functions(SetRewardFn reward, SetCollisionFn collision) {
    set_reward_ = std::move(reward);
    set_collision_ = std::move(collision);
}

// The point steps ---------------------------------------------------------------------------------

torch::Tensor CtrlEnvironment::reset() {
    const int64_t N = options_.num_envs, n = plant_.dim();
    const torch::Tensor inf = torch::tensor(options_.x0_inf, tensor_options_),
                        sup = torch::tensor(options_.x0_sup, tensor_options_);
    // the draws come from the seeded CPU generator
    const auto draw = [&] {
        return torch::rand({N, n}, generator_, tensor_options_.device(torch::kCPU))
            .to(tensor_options_.device());
    };
    switch (options_.initial) {
    case EnvOptions::Initial::uniform:
        state_ = inf + (sup - inf) * draw();
        break;
    case EnvOptions::Initial::symmetric:
        // a corner of the box, each coordinate by a fair coin (CORA's binornd)
        state_ = torch::where(draw() < 0.5, inf.expand({N, n}), sup.expand({N, n}));
        break;
    case EnvOptions::Initial::center:
        state_ = (0.5 * (inf + sup)).expand({N, n}).clone();
        break;
    case EnvOptions::Initial::inf:
        state_ = inf.expand({N, n}).clone();
        break;
    case EnvOptions::Initial::sup:
        // every environment starts at the upper corner
        state_ = sup.expand({N, n}).clone();
        break;
    }
    step_number_ = 1;
    return state_.clone();
}

StepResult CtrlEnvironment::step(const torch::Tensor &action) {
    if (!(state_.defined()))
        CORA_FAIL(Error::wrong_value, std::string("CtrlEnvironment::step: call reset first"));
    if (!(action.dim() == 2 && action.size(0) == options_.num_envs &&
          action.size(1) == plant_.input_dim()))
        CORA_FAIL(Error::dimension_mismatch, "CtrlEnvironment::step: the action is (" +
                                                 std::to_string(options_.num_envs) + ", " +
                                                 std::to_string(plant_.input_dim()) + ")");
    const BackendScope scope(aux_backend(tensor_options_.device()));
    // the action is held over dt: the plant is integrated, sampled every time_step
    const int64_t samples = int64_t(std::llround(options_.dt / options_.time_step));
    SimulationProblem problem;
    problem.initial_state = from_torch(state_);
    problem.input = from_torch(action.to(tensor_options_));
    problem.t_final = options_.dt;
    alg::RungeKutta4 rk;
    rk.time_step = options_.dt / double(samples);
    rk.max_step = options_.max_step;
    const torch::Tensor x = aux_stack(plant_.simulate(problem, rk));
    const double t0 = double(step_number_ - 1) * options_.dt;
    const torch::Tensor t =
        t0 + options_.dt / double(samples) * torch::arange(samples + 1, tensor_options_);
    StepResult out;
    out.reward = reward_(x, t);
    state_ = x.select(1, samples).clone();
    out.observation = state_.clone();
    // CORA: done at the last step or on a collision; the flags on the environment's device
    const torch::TensorOptions flags =
        torch::TensorOptions().dtype(torch::kBool).device(tensor_options_.device());
    const torch::Tensor collided = options_.collision_check
                                       ? collision_(x).to(flags)
                                       : torch::zeros({options_.num_envs}, flags);
    const bool last = step_number_ == options_.max_steps;
    const torch::Tensor limit = torch::full({options_.num_envs}, last, flags);
    out.terminated = options_.time_limit_terminal ? (collided | limit) : collided;
    out.truncated = options_.time_limit_terminal ? torch::zeros_like(limit) : (limit & ~collided);
    ++step_number_;
    return out;
}

// The set steps -----------------------------------------------------------------------------------

Zonotope CtrlEnvironment::initial_set(EnvOptions::Initial initial) const {
    const int64_t n = plant_.dim();
    const torch::Tensor inf = torch::tensor(options_.x0_inf, tensor_options_),
                        sup = torch::tensor(options_.x0_sup, tensor_options_);
    const BackendScope scope(aux_backend(tensor_options_.device()));
    if (initial == EnvOptions::Initial::uniform || initial == EnvOptions::Initial::symmetric)
        return Zonotope(from_torch(0.5 * (inf + sup)), from_torch(torch::diag(0.5 * (sup - inf))));
    // a point: a zonotope without generators
    const torch::Tensor c = initial == EnvOptions::Initial::inf   ? inf
                            : initial == EnvOptions::Initial::sup ? sup
                                                                  : 0.5 * (inf + sup);
    return Zonotope(from_torch(c), from_torch(torch::zeros({0, n}, tensor_options_)));
}

SetStep CtrlEnvironment::step_set(const Zonotope &state, const Zonotope &action,
                                  int64_t step_number) const {
    // called from benchmark too, whose entry has the checks: raise either way
    if (!(set_reward_ && set_collision_))
        CORA_FAIL(Error::wrong_value, "CtrlEnvironment::step_set: set the functions of the "
                                      "set-valued steps (set_set_functions)");
    const int64_t n = plant_.dim();
    const BackendScope scope(aux_backend(tensor_options_.device()));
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
    ReachSet projected = out.reach;
    for (Zonotope &Z : projected.time_point) Z = aux_project(Z, n);
    out.done = step_number == options_.max_steps ||
               (set_collision_(projected) && options_.collision_check);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
