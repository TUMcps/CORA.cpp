// bind_rl - the Python binding of set-based reinforcement learning (nn/rl)
//
// The agents (DdpgAgent, Td3Agent), the control environment, the environment base class that a
// Gymnasium adapter or a learned model implements in Python (cora.Environment: reset, step,
// observation_dim, action_dim, num_envs), the replay buffer, and the pieces of an update (the
// losses, the targets) for a loop of one's own. Options are keywords, as in NeuralNetwork.train;
// every keyword is read by one option or refused. Arrays are torch tensors on the device of the
// agent; the file is part of the module only in a package built with torch.
//
// Syntax:
//           agent = cora.DdpgAgent(actor, critic, actor_method="set", critic_method="set",
//                                  noise=0.1)
//           history = agent.train(env, episodes=300)
//
// See also: bindings/bindings.h, bindings.cpp, cora/nn/rl/agent.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

#ifdef CORACPP_PYTHON_TORCH // NOLINT(backend): reinforcement learning is written on torch tensors

#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/losses.h"

#include <set>
#include <sstream>

// NOLINTBEGIN(backend,clones): torch arrays cross here; the keyword readers repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A Python result (tensor, array, number) as a torch tensor.
torch::Tensor aux_tensor(const py::object &o) {
    return py::cast<torch::Tensor>(py::module_::import("torch").attr("as_tensor")(o));
}

/// The environment of Python: reset, step, the dimensions and the number of environments are
/// methods of the subclass (cora.Environment), called back by the C++ loop.
class PyEnvironment : public Environment {
  public:
    using Environment::Environment;
    int64_t num_envs() const override {
        const py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const Environment *>(this), "num_envs");
        return f ? f().cast<int64_t>() : 1;
    }
    int64_t observation_dim() const override {
        // the call goes to the Python subclass
        PYBIND11_OVERRIDE_PURE(int64_t, Environment, observation_dim);
    }
    int64_t action_dim() const override {
        PYBIND11_OVERRIDE_PURE(int64_t, Environment, action_dim);
    }
    torch::Tensor reset() override {
        const py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const Environment *>(this), "reset");
        if (!f) CORA_FAIL(Error::not_supported, "Environment: reset is not implemented");
        // the result of the Python reset
        return aux_tensor(f());
    }
    StepResult step(const torch::Tensor &action) override {
        const py::gil_scoped_acquire gil;
        const py::function f = py::get_override(static_cast<const Environment *>(this), "step");
        if (!f) CORA_FAIL(Error::not_supported, "Environment: step is not implemented");
        const py::tuple r = f(action);
        if (r.size() != 4)
            CORA_FAIL(Error::wrong_value,
                      "Environment.step returns (observation, reward, terminated, truncated)");
        return {aux_tensor(r[0]), aux_tensor(r[1]), aux_tensor(r[2]).to(torch::kBool),
                aux_tensor(r[3]).to(torch::kBool)};
    }
};

/// The keywords of an options struct: each is taken once, the rest are refused.
class Keywords {
  public:
    Keywords(const py::kwargs &kwargs, const std::string &who) : kwargs_(kwargs), who_(who) {}
    template <class T>
    void number(const char *name, T &field) {
        if (auto v = take(name)) field = v->cast<T>();
    }
    std::optional<py::object> take(const char *name) {
        for (const auto &item : kwargs_)
            if (item.first.cast<std::string>() == name) {
                used_.insert(name);
                return py::reinterpret_borrow<py::object>(item.second);
            }
        return std::nullopt;
    }
    /// Every keyword given was read.
    void finish() const {
        for (const auto &item : kwargs_) {
            const std::string name = item.first.cast<std::string>();
            if (!used_.count(name))
                CORA_FAIL(Error::wrong_field_value, who_ + " has no option '" + name + "'");
        }
    }

  private:
    const py::kwargs &kwargs_;
    std::string who_;
    std::set<std::string> used_;
};

/// The optimizer of a keyword: OptimizerOptions, or "adam" / "sgd" with the learning rate `lr`.
OptimizerOptions aux_optimizer(const py::object &v) {
    if (py::isinstance<py::str>(v))
        return v.cast<std::string>() == "sgd" ? OptimizerOptions::sgd() : OptimizerOptions::adam();
    return v.cast<OptimizerOptions>();
}

/// The options of an agent from keywords (CORA's names, snake_case): the algorithm's, the
/// actor's and the critic's methods and weights, the set propagation, TD3's smoothing.
template <class Options>
Options aux_agent_options(const py::kwargs &kwargs, const std::string &who) {
    Options o;
    Keywords k(kwargs, who);
    k.number("gamma", o.gamma);
    k.number("tau", o.tau);
    k.number("batch_size", o.batch_size);
    k.number("buffer_size", o.buffer_size);
    k.number("seed", o.seed);
    k.number("device", o.device);
    k.number("threads", o.threads);
    k.number("ramp_episodes", o.ramp_episodes);
    if (auto v = k.take("noise")) {
        if (py::isinstance<py::float_>(*v) || py::isinstance<py::int_>(*v)) {
            o.noise.radius = v->cast<double>();
        } else {
            o.noise.generators = point_of(*v, "noise");
            o.noise.radius = o.noise.scale();
        }
    }
    // the exploration
    if (auto v = k.take("exploration"))
        o.exploration.type = v->cast<std::string>() == "gaussian" ? Exploration::Type::gaussian
                                                                  : Exploration::Type::ou;
    k.number("exploration_scale", o.exploration.scale);
    k.number("exploration_decay", o.exploration.decay);
    if (auto v = k.take("actor_optim")) o.actor.optim = aux_optimizer(*v);
    if (auto v = k.take("critic_optim")) o.critic.optim = aux_optimizer(*v);
    // the set propagation of the set-based parts
    SetPropagation propagation;
    k.number("poly_method", propagation.poly_method);
    k.number("num_approx_err", propagation.num_approx_err);
    k.number("approx_error_order", propagation.approx_error_order);
    k.number("custom_backward", propagation.custom_backward);
    k.number("exact_backprop", propagation.exact_backprop);
    // the actor's method
    std::string method = "point";
    k.number("actor_method", method);
    AttackActor attack;
    k.number("actor_samples", attack.samples);
    k.number("actor_alpha", attack.alpha);
    k.number("actor_beta", attack.beta);
    SetActor set_actor;
    set_actor.propagation = propagation;
    k.number("actor_eta", set_actor.eta);
    k.number("actor_omega", set_actor.omega);
    if (method == "point") {
        o.actor.method = PointActor{};
    } else if (method == "set") {
        o.actor.method = set_actor;
    } else {
        // the adversarial baselines
        const std::map<std::string, AttackActor::Kind> kinds{
            {"rand", AttackActor::Kind::rand},
            {"extreme", AttackActor::Kind::extreme},
            {"naive", AttackActor::Kind::naive},
            {"grad", AttackActor::Kind::grad}};
        const auto it = kinds.find(method);
        if (it == kinds.end())
            CORA_FAIL(Error::wrong_field_value,
                      "actor_method is 'point', 'set', 'rand', 'extreme', 'naive' or 'grad'");
        attack.kind = it->second;
        o.actor.method = attack;
    }
    // the critic's method
    std::string critic_method = "point";
    k.number("critic_method", critic_method);
    SetCritic set_critic;
    set_critic.propagation = propagation;
    k.number("critic_eta", set_critic.eta);
    if (critic_method == "set")
        o.critic.method = set_critic;
    else if (critic_method != "point")
        CORA_FAIL(Error::wrong_field_value, "critic_method is 'point' or 'set'");
    if constexpr (std::is_same_v<Options, Td3Options>) {
        k.number("target_noise", o.target_noise);
        k.number("target_clip", o.target_clip);
        k.number("policy_delay", o.policy_delay);
        if (auto v = k.take("target_noise_on"))
            o.target_noise_on =
                v->cast<std::string>() == "action" ? TargetNoise::action : TargetNoise::observation;
    }
    k.finish();
    return o;
}

/// The history as a dict of lists.
py::dict aux_history(const RlHistory &h) {
    py::dict d;
    d["actor_center"] = h.actor_center;
    d["actor_vol"] = h.actor_vol;
    d["critic_center"] = h.critic_center;
    d["critic_vol"] = h.critic_vol;
    d["reward"] = h.reward;
    d["q0"] = h.q0;
    d["train_time"] = h.train_time;
    d["stopped_early"] = h.stopped_early;
    return d;
}

/// A Python function of two tensors as a reward function, with the GIL taken for the call.
RewardFn aux_reward(const py::function &f) {
    return [f](const torch::Tensor &x, const torch::Tensor &t) {
        const py::gil_scoped_acquire gil;
        return aux_tensor(f(x, t));
    };
}

CollisionFn aux_collision(const py::function &f) {
    return [f](const torch::Tensor &x) {
        // the Python function needs the GIL
        const py::gil_scoped_acquire gil;
        return aux_tensor(f(x)).to(torch::kBool);
    };
}

EnvOptions::Initial aux_initial(const std::string &name) {
    static const std::map<std::string, EnvOptions::Initial> all{
        {"uniform", EnvOptions::Initial::uniform}, {"symmetric", EnvOptions::Initial::symmetric},
        {"center", EnvOptions::Initial::center},   {"None", EnvOptions::Initial::center},
        {"inf", EnvOptions::Initial::inf},         {"sup", EnvOptions::Initial::sup}};
    // an unknown name is refused
    const auto it = all.find(name);
    if (it == all.end())
        CORA_FAIL(Error::wrong_field_value,
                  "initial is 'uniform', 'symmetric', 'center' (CORA's 'None'), 'inf' or 'sup'");
    return it->second;
}

py::dict aux_benchmark(const BenchmarkResult &r) {
    py::dict d;
    d["reach"] = r.reach;
    d["reward"] = r.reward;
    d["failed"] = r.failed;
    d["reward_adv_naive"] = r.reward_adv_naive;
    d["reward_adv_grad"] = r.reward_adv_grad;
    return d;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_rl(py::module_ &m) {
    py::class_<Environment, PyEnvironment, std::shared_ptr<Environment>>(
        m, "Environment",
        "What an agent acts in: subclass it and define reset() -> observations (N, n), step(action "
        "(N, m)) -> (observations, rewards (N), terminated (N), truncated (N)), observation_dim(), "
        "action_dim() and optionally num_envs()")
        .def(py::init<>())
        .def("num_envs", &Environment::num_envs, "The number of environments run side by side")
        .def("observation_dim", &Environment::observation_dim, "The dimension of an observation")
        .def("action_dim", &Environment::action_dim, "The dimension of an action")
        .def("reset", &Environment::reset, "Resets the environments: the observations (N, n)")
        .def(
            "step",
            [](Environment &env, const torch::Tensor &action) {
                // the step as a tuple, as Gymnasium returns it
                const StepResult r = env.step(action);
                return py::make_tuple(r.observation, r.reward, r.terminated, r.truncated);
            },
            py::arg("action"),
            "One step with the actions (N, m): (observations, rewards, terminated, truncated)");

    py::class_<CtrlEnvironment, Environment, std::shared_ptr<CtrlEnvironment>>(
        m, "CtrlEnvironment",
        "CORA's control environment: a NonlinearSys plant, a reward, a collision check")
        .def(
            py::init([](const NonlinearSys &plant, const py::function &reward,
                        const py::function &collision, const std::vector<double> &x0_inf,
                        const std::vector<double> &x0_sup, const py::kwargs &kwargs) {
                // the box and the keywords become the options
                EnvOptions o;
                o.x0_inf = x0_inf;
                o.x0_sup = x0_sup;
                Keywords k(kwargs, "CtrlEnvironment");
                if (auto v = k.take("initial")) o.initial = aux_initial(v->cast<std::string>());
                k.number("dt", o.dt);
                k.number("time_step", o.time_step);
                k.number("max_step", o.max_step);
                k.number("max_steps", o.max_steps);
                k.number("collision_check", o.collision_check);
                k.number("time_limit_terminal", o.time_limit_terminal);
                k.number("num_envs", o.num_envs);
                k.number("seed", o.seed);
                k.number("device", o.device);
                // the set-valued reach of CORA's lin algorithm
                k.number("taylor_terms", o.reach.taylor_terms);
                k.number("zonotope_order", o.reach.zonotope_order);
                k.number("tensor_order", o.reach.tensor_order);
                k.number("error_order", o.reach.error_order);
                k.number("intermediate_order", o.reach.intermediate_order);
                std::optional<py::function> set_reward, set_collision;
                if (auto v = k.take("set_reward")) set_reward = v->cast<py::function>();
                if (auto v = k.take("set_collision")) set_collision = v->cast<py::function>();
                k.finish();
                // the functions of Python become the reward and the collision
                auto env = std::make_shared<CtrlEnvironment>(plant, aux_reward(reward),
                                                             aux_collision(collision), o);
                if (set_reward && set_collision)
                    env->set_set_functions(
                        [f = *set_reward](const ReachSet<> &R) {
                            const py::gil_scoped_acquire gil;
                            return f(R).cast<double>();
                        },
                        [f = *set_collision](const ReachSet<> &R) {
                            // the Python function needs the GIL
                            const py::gil_scoped_acquire gil;
                            return f(R).cast<bool>();
                        });
                return env;
            }),
            py::arg("plant"), py::arg("reward"), py::arg("collision"), py::arg("x0_inf"),
            py::arg("x0_sup"),
            "plant x' = f(x, u); reward(x (N, T, n), t (T)) -> (N); collision(x) -> (N, bool); the "
            "box of the initial states; keywords: initial ('uniform', 'symmetric', 'center', "
            "'inf', 'sup'), dt, time_step, max_step, max_steps, collision_check, "
            "time_limit_terminal, num_envs, seed, device, the reach's taylor_terms, "
            "zonotope_order, tensor_order, error_order, intermediate_order, and set_reward(R) -> "
            "float, set_collision(R) -> bool of a ReachSet (for step_set and benchmark)")
        .def(
            "step_set",
            [](const CtrlEnvironment &env, const Zonotope &state, const Zonotope &action,
               int64_t step_number) {
                // the set step, with its reach as a result
                const SetStep s = env.step_set(state, action, step_number);
                return py::make_tuple(s.state, s.reward, s.done, s.reach, s.failed);
            },
            py::arg("state"), py::arg("action"), py::arg("step_number") = 1,
            "The reachable set of a control step from the set of states with the set of actions: "
            "(next states, reward, done, ReachSet, failed: the reachability analysis failed)")
        .def(
            "initial_set",
            [](const CtrlEnvironment &env, const std::string &initial) {
                return env.initial_set(aux_initial(initial));
            },
            py::arg("initial") = "inf",
            "The set of the initial states: the box of x0 as a zonotope, or its center, inf or sup "
            "point")
        .def_property_readonly("step_number", &CtrlEnvironment::step_number,
                               "The number of steps since the last reset")
        .def_property_readonly("state", &CtrlEnvironment::state,
                               "The current states of the environments (N, n)");

    // the replay buffer, for programs with their own loop
    py::class_<ReplayBuffer, std::shared_ptr<ReplayBuffer>>(
        m, "ReplayBuffer", "The transitions an agent learns from, on the device")
        .def(
            py::init([](int64_t capacity, int64_t observation_dim, int64_t action_dim, int64_t gens,
                        const std::string &dtype, const std::string &device, uint64_t seed) {
                torch::TensorOptions options;
                options = options.dtype(dtype == "float64" ? torch::kFloat64 : torch::kFloat32)
                              .device(torch_device(device));
                return std::make_shared<ReplayBuffer>(capacity, observation_dim, action_dim, gens,
                                                      options, seed);
            }),
            py::arg("capacity"), py::arg("observation_dim"), py::arg("action_dim"),
            py::arg("gens") = 0, py::arg("dtype") = "float32", py::arg("device") = "cpu",
            py::arg("seed") = 1)
        .def(
            "add",
            [](ReplayBuffer &b, const torch::Tensor &state, const torch::Tensor &action,
               const torch::Tensor &reward, const torch::Tensor &next_state,
               const torch::Tensor &terminated, const std::optional<torch::Tensor> &action_gens) {
                // one transition per row of the arrays
                ReplayTransition t{state, action, reward, next_state, terminated};
                // the generators of the action set are stored with it
                if (action_gens) t.action_gens = *action_gens;
                b.add(t);
            },
            py::arg("state"), py::arg("action"), py::arg("reward"), py::arg("next_state"),
            py::arg("terminated"), py::arg("action_gens") = py::none(),
            "Stores the transitions, one per row (the oldest are overwritten when full); the "
            "generators of the action sets with action_gens")
        .def(
            "sample",
            [](ReplayBuffer &b, int64_t batch) {
                // the batch as a dict of tensors
                const Batch s = b.sample(batch);
                py::dict d;
                d["state"] = s.state;
                d["action"] = s.action;
                d["reward"] = s.reward;
                d["next_state"] = s.next_state;
                d["terminated"] = s.terminated;
                if (s.action_gens.defined()) d["action_gens"] = s.action_gens;
                return d;
            },
            py::arg("batch"), "A batch of stored transitions drawn at random, as a dict of tensors")
        // the visual data of the episodes
        .def("reset", &ReplayBuffer::reset, "Empties the buffer")
        .def("store_visual", &ReplayBuffer::store_visual, py::arg("trajectory"), py::arg("episode"),
             "Stores the trajectory of an episode for the visualization")
        .def_property_readonly("visual_episodes", &ReplayBuffer::visual_episodes,
                               "The episodes of the stored trajectories")
        .def_property_readonly("visual_data", &ReplayBuffer::visual_data, "The stored trajectories")
        .def("__len__", &ReplayBuffer::size)
        // the size and the write position of the ring
        .def_property_readonly("capacity", &ReplayBuffer::capacity,
                               "The largest number of stored transitions")
        .def_property_readonly("position", &ReplayBuffer::position,
                               "The row the next transition is written to");

    py::class_<Agent, std::shared_ptr<Agent>>(m, "Agent",
                                              "DdpgAgent and Td3Agent: actor, critics, buffer")
        .def("act", &Agent::act, py::arg("observation"),
             "The actor's actions (N, m), without noise")
        .def(
            "act_set",
            [](const Agent &a, const torch::Tensor &observation) {
                const SetValue s = a.act_set(observation);
                return py::make_tuple(s.c, s.G);
            },
            py::arg("observation"),
            "The action sets (center (N, m), generators (N, q, m)) over the noise ball")
        // the steps of the loop, one method each
        .def("explore", &Agent::explore, py::arg("observation"), py::arg("noise"),
             py::arg("factor") = 1.0,
             "The action executed while training: the actor's (at an attacked observation for the "
             "adversarial actors) plus factor times the exploration noise, clamped to [-1, 1] if "
             "bounded")
        .def("next_exploration", &Agent::next_exploration, py::arg("previous"),
             "The exploration noise of the next step (Gaussian, or Ornstein-Uhlenbeck from the "
             "previous)")
        .def("observe", &Agent::observe, py::arg("state"), py::arg("action"), py::arg("reward"),
             py::arg("next_state"), py::arg("terminated"),
             "Stores transitions in the replay buffer")
        .def(
            "attack",
            [](Agent &a, const torch::Tensor &observation, const std::string &kind, double epsilon,
               int64_t samples) {
                // CORA's computeAdversarialAttack within the ball of radius epsilon
                AttackActor attack;
                attack.samples = samples;
                attack.kind = kind == "rand"      ? AttackActor::Kind::rand
                              : kind == "extreme" ? AttackActor::Kind::extreme
                              : kind == "grad"    ? AttackActor::Kind::grad
                                                  : AttackActor::Kind::naive;
                Noise ball;
                ball.radius = epsilon;
                return attack_observation(attack, ball, observation.to(a.tensor_options()),
                                          a.actor().network(), a.critic(0).target_network(),
                                          a.generator());
            },
            py::arg("observation"), py::arg("kind") = "naive", py::arg("epsilon") = 0.1,
            py::arg("samples") = 200,
            "The observations attacked within the ball of radius epsilon: 'rand', 'extreme', "
            "'naive' or 'grad' (the worst of `samples` by the first target critic)")
        .def("ready", &Agent::ready, "Whether the buffer holds a batch")
        .def(
            "update",
            [](Agent &a) {
                // autograd runs without the GIL
                UpdateResult u;
                {
                    // autograd's engine runs without the GIL
                    const py::gil_scoped_release release;
                    u = a.update();
                }
                py::dict d;
                d["critic_center"] = u.critic_center.item<double>();
                d["critic_vol"] = u.critic_vol.item<double>();
                d["actor_center"] = u.actor_center.item<double>();
                d["actor_vol"] = u.actor_vol.item<double>();
                d["actor_updated"] = u.actor_updated;
                // the scalars of the update as a dict
                return d;
            },
            "One update on a batch of the buffer: the critics, the actor, the targets; the losses")
        .def(
            "target_values",
            [](Agent &a, const py::dict &batch) {
                // the batch as sample returns it
                const auto get = [&](const char *key) { return batch[key].cast<torch::Tensor>(); };
                ReplayTransition t{get("state"), get("action"), get("reward"), get("next_state"),
                                   get("terminated")};
                if (batch.contains("action_gens")) t.action_gens = get("action_gens");
                return a.target_values(t);
            },
            py::arg("batch"),
            "The targets of the critics on a batch (a dict as ReplayBuffer.sample returns it)")
        .def(
            "train",
            [](Agent &a, Environment &env, int64_t episodes, int64_t print_freq, int64_t vis_rate,
               double early_stop, bool verbose) {
                RlTrainOptions o;
                o.episodes = episodes;
                o.print_freq = print_freq;
                o.vis_rate = vis_rate;
                o.early_stop = early_stop;
                std::ostringstream log;
                RlHistory h;
                {
                    // the loop runs without the GIL; the callbacks of the environment take it back
                    const py::gil_scoped_release release;
                    h = a.train(env, o, verbose ? &log : nullptr);
                }
                if (verbose) py::print(log.str(), py::arg("end") = "");
                return aux_history(h);
            },
            py::arg("env"), py::arg("episodes") = 2000, py::arg("print_freq") = 50,
            py::arg("vis_rate") = 0,
            py::arg("early_stop") = std::numeric_limits<double>::infinity(),
            py::arg("verbose") = false,
            "CORA's train: the loop over episodes; the history as a dict")
        // the networks of the agent, as copies
        .def_property_readonly("actor_network", &Agent::actor_network,
                               "The actor as a NeuralNetwork (a copy, detached)")
        .def(
            "critic_network",
            [](const Agent &a, std::size_t i) { return a.critic(i).module()->trained(); },
            py::arg("i") = 0, "The i-th critic as a NeuralNetwork (a copy, detached)")
        .def(
            "target_actor_network", [](const Agent &a) { return a.actor().target_network(); },
            "The target actor as a NeuralNetwork (a copy)")
        .def_property_readonly("num_critics", &Agent::num_critics,
                               "The number of critics: 1 (DDPG) or 2 (TD3)")
        .def_property_readonly(
            "buffer", [](Agent &a) { return &a.buffer(); },
            py::return_value_policy::reference_internal, "The replay buffer of the agent")
        .def(
            "benchmark",
            [](const Agent &a, CtrlEnvironment &env, double perturbation,
               const std::string &initial) {
                // the evaluation runs without the GIL
                BenchmarkResult r;
                {
                    // the callbacks of the environment take the GIL back
                    const py::gil_scoped_release release;
                    // the evaluation runs without the GIL
                    r = benchmark(a, env, perturbation, aux_initial(initial));
                }
                // the three returns as a dict
                return aux_benchmark(r);
            },
            py::arg("env"), py::arg("perturbation"), py::arg("initial") = "inf",
            "CORA's benchmark: the set-based lower bound of the return, and the returns under the "
            "naive and the gradient attack")
        .def_property_readonly(
            "label", [](const Agent &a) { return agent_label(a); },
            "The training of the agent in short: SA-SC, SA-PC, PA-PC, ...")
        // saving and loading (CORA's saveobj)
        .def(
            "save",
            [](const Agent &a, const py::object &path, bool buffer) {
                a.save(py::str(py::module_::import("os").attr("fspath")(path)), buffer);
            },
            py::arg("path"), py::arg("buffer") = false,
            "Saves the agent to a file (torch's archive): networks, targets, optimizers, options, "
            "generators; the replay buffer's rows only with buffer=True")
        .def_static(
            "load",
            [](const py::object &path, const std::string &device) {
                return std::shared_ptr<Agent>(
                    Agent::load(py::str(py::module_::import("os").attr("fspath")(path)), device));
            },
            py::arg("path"), py::arg("device") = "",
            "The DdpgAgent or Td3Agent of a file of save, on `device` (empty: the saved one)");

    // the two agents: DDPG, then TD3
    py::class_<DdpgAgent, Agent, std::shared_ptr<DdpgAgent>>(m, "DdpgAgent", "CORA's agentDDPG")
        .def(
            py::init([](const NeuralNetwork &actor, const NeuralNetwork &critic,
                        const py::kwargs &kwargs) {
                // the options come from the keywords
                return std::make_shared<DdpgAgent>(
                    actor, critic, aux_agent_options<DdpgOptions>(kwargs, "DdpgAgent"));
            }),
            py::arg("actor"), py::arg("critic"),
            "keywords: gamma, tau, batch_size, buffer_size, noise (a radius or generators (n, q)), "
            "exploration ('ou'|'gaussian'), exploration_scale, exploration_decay, actor_optim, "
            "critic_optim, actor_method ('point'|'set'|'rand'|'extreme'|'naive'|'grad'), "
            "actor_eta, actor_omega, actor_samples, actor_alpha, actor_beta, critic_method "
            "('point'|'set'), critic_eta, poly_method, num_approx_err, approx_error_order, "
            "custom_backward, exact_backprop, seed, device, threads, ramp_episodes");

    // TD3 has a second critic and the smoothing of the target
    py::class_<Td3Agent, Agent, std::shared_ptr<Td3Agent>>(m, "Td3Agent", "CORA's agentTD3")
        .def(
            py::init([](const NeuralNetwork &actor, const NeuralNetwork &critic1,
                        const NeuralNetwork &critic2, const py::kwargs &kwargs) {
                // TD3 gets the options of DDPG and its own
                return std::make_shared<Td3Agent>(
                    actor, critic1, critic2, aux_agent_options<Td3Options>(kwargs, "Td3Agent"));
            }),
            py::arg("actor"), py::arg("critic1"), py::arg("critic2"),
            "the keywords of DdpgAgent and target_noise, target_noise_on ('observation'|'action'), "
            "target_clip, policy_delay");

    // the pieces of an update, for a loop of one's own
    m.def("td_target", &td_target, py::arg("reward"), py::arg("terminated"), py::arg("q"),
          py::arg("gamma"), "r + (1 - terminated) gamma q");
    // the pieces of an update as functions
    m.def("volume_loss", &volume_loss, py::arg("G"),
          "CORA's volume loss of generators (B, q, k): the mean over the batch of sum log(2 r)");
    m.def(
        "compare_agents",
        [](const std::vector<std::shared_ptr<Agent>> &agents, CtrlEnvironment &env,
           const std::vector<double> &perturbation, const std::string &initial) {
            std::vector<const Agent *> list;
            // the agents as pointers for the C++ function
            for (const auto &a : agents) list.push_back(a.get());
            Comparison c;
            {
                const py::gil_scoped_release release;
                c = compare_agents(list, env, perturbation, aux_initial(initial));
            }
            py::dict d;
            d["labels"] = c.labels;
            d["perturbation"] = c.perturbation;
            d["reward"] = c.reward;
            d["failed"] = c.failed;
            d["reward_adv_naive"] = c.reward_adv_naive;
            d["reward_adv_grad"] = c.reward_adv_grad;
            return d;
        },
        py::arg("agents"), py::arg("env"), py::arg("perturbation"), py::arg("initial") = "inf",
        "CORA's compareAgents: the three evaluations per agent and perturbation");
}

// NOLINTEND(backend,clones)

#endif // CORACPP_PYTHON_TORCH


// ---------------------------------------  END OF CODE  ---------------------------------------- //
