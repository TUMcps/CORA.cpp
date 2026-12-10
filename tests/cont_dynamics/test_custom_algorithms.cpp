// test_custom_algorithms - an algorithm of one's own runs through every operation that takes one
//
// A struct with a name, fields() and a run function is passed where a built-in algorithm goes:
// sys.reach(problem, MyAlgorithm{...}), simulate, simulate_random, verify, identify, conform. The
// problem and the options are checked as for a built-in algorithm: an unset or wrong option, an
// option of its own out of its range and a wrong problem raise the errors of the built-in ones,
// and the checks switch off. An algorithm that is not a C++ struct (a Python one) is an Algorithm
// made from its own Concept; the last case does so.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's algorithms are the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/linear_reset/linear_reset.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/transition/transition.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A name that user code often has at file scope: it must not clash with a name of the library.
double options() { return 0.1; }

/// The options of every algorithm below: the common step size, and a damping of its own that the
/// algorithms ignore, so that a wrong one is only refused by its check.
struct Options {
    double time_step = 0;
    double damping = 0.5;

    static constexpr const char *name = "mine";

    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &Options::time_step, alg::options::time_step),
                               field("damping", &Options::damping, option::range(0.0, 1.0)));
    }
};

/// An algorithm of the given kind with the two options set.
template <class A>
A user(double time_step, double damping) {
    A a;
    a.time_step = time_step;
    a.damping = damping;
    return a;
}


// Systems and problems ----------------------------------------------------------------------------

LinearSys aux_linear() {
    return LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}), Tensor({{1.0}, {0.0}}));
}

Zonotope aux_start() { return Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})); }

NonlinearSys aux_nonlinear() {
    return NonlinearSys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{-1 * x[0] * x[0] - x[0]}; }, 1);
}

Zonotope aux_start_1d() { return Zonotope(Tensor({0.5}), Tensor({{0.05}})); }

/// Measured data of a stable system with an input: 4 runs of 30 sampled states.
Trajectory aux_run() {
    const LinearSysDT sampled =
        LinearSys(Tensor({{-0.5, 1.0}, {-1.0, -0.3}}), Tensor({{0.0}, {1.0}})).linear_sys_dt(0.1);
    Rng rng(6);
    const int64_t M = 4, K = 30;
    const Tensor x0 = Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(M, rng);
    const Tensor u =
        Zonotope(Tensor::zeros({1}), Tensor::eye(1)).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Trajectory run = sampled.simulate(x0, double(K - 1) * 0.1, u);
    return Trajectory(u, run.x(), std::nullopt, run.t());
}

/// Data that no identification takes: one point.
Trajectory aux_one_point() { return Trajectory(std::nullopt, Tensor({{0.0, 1.0}}), std::nullopt); }

HybridAutomaton aux_ball() {
    const Polytope floor(Tensor({{-1.0, 0.0}}), test::vec({0.0}));
    const Polytope guard(Tensor({{0.0, 1.0}}), test::vec({0.0}), Tensor({{1.0, 0.0}}),
                         test::vec({0.0}));
    const std::vector<Transition> trans{
        Transition(guard, LinearReset(Tensor({{1.0, 0.0}, {0.0, -0.75}})), 0)};
    const Location fall("fall", floor, trans,
                        LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor::zeros({2, 1})),
                        test::vec({0.0, -9.81}));
    return HybridAutomaton("ball", {fall});
}

NonlinDASys aux_dae() {
    using Vars = std::vector<Expr>;
    return NonlinDASys(
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{-1 * x[0] + y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{y[0] - 0.5 * x[0] - u[0]}; },
        1, 1, 1);
}


// The messages ------------------------------------------------------------------------------------

/// The identifier of the error that f raises, "" if it raises none.
template <class F>
std::string aux_error(F f) {
    try {
        f();
    } catch (const Error &e) {
        return Error::identifier(e.id());
    }
    return "";
}

/// The message of the error that f raises, "" if it raises none.
template <class F>
std::string aux_message(F f) {
    try {
        f();
    } catch (const Error &e) {
        return e.what();
    }
    return "";
}

/// Whether `message` names the algorithm "mine" (alone or in the call of the operation) and says
/// `what`.
bool aux_names(const std::string &message, const std::string &what) {
    return (message.find("mine: " + what) != std::string::npos ||
            message.find("(\"mine\"): " + what) != std::string::npos);
}

/// The checks of one operation, for the algorithm of one's own and for a built-in one:
/// `call(time_step, damping, good)` runs the operation with the user's algorithm and either a good
/// or a wrong problem; `builtin(good)` runs it with the built-in algorithm.
template <class Call, class Builtin>
void aux_checks(const std::string &what, Call call, Builtin builtin) {
    // 1. a valid call runs
    check(!test::throws([&] { call(0.1, 0.5, true); }), what + ": a valid call runs");
    // 2. the option that every algorithm needs, unset, is refused as for a built-in algorithm
    check(test::raises([&] { call(0, 0.5, true); }, Error::wrong_value),
          what + ": an unset time_step");
    check(aux_names(aux_message([&] { call(0, 0.5, true); }),
                    "time_step must be positive and finite, got 0"),
          what + ": the message names the algorithm and the option");
    // 3. an option of its own out of its range is refused
    check(
        aux_names(aux_message([&] { call(0.1, 2.0, true); }), "damping must lie in [0, 1], got 2"),
        what + ": a damping of 2");
    // 4. a wrong problem raises the error of a built-in algorithm
    const std::string wrong = aux_error([&] { builtin(false); });
    check(!wrong.empty() && aux_error([&] { call(0.1, 0.5, false); }) == wrong,
          what + ": a wrong problem raises " + wrong + " as for a built-in algorithm");
    // 5. the checks switch off
    ChecksScope off(false);
    check(!test::throws([&] { call(0.1, 2.0, true); }), what + ": the checks off");
}


// The algorithms ----------------------------------------------------------------------------------

// the algorithm of one's own for the operations of LinearReach
struct LinearReach : Options {
    ReachSet<> run(const LinearSys &sys, const ReachProblem<> &problem) const {
        return sys.reach(problem, alg::Standard{.time_step = time_step});
    }
};

// A step of one's own: the members that collect reads, and one that it does not know.
struct Shrunk {
    Zonotope time_point, time_interval;
    double length;
    int count;
};

// the algorithm of one's own that goes step by step, and ends by itself after three steps
struct Shrinking : Options {
    double factor = 0.5;

    static constexpr auto fields() {
        return std::tuple_cat(Options::fields(), std::make_tuple(field("factor", &Shrinking::factor,
                                                                       option::range(0.0, 1.0))));
    }

    // what the algorithm keeps between its steps
    class Steps {
      public:
        Steps(const Zonotope &first, double scale, double length)
            : start_(first), set_(first), factor_(scale), dt_(length) {}
        Zonotope initial() const { return start_; }
        std::optional<Shrunk> next() {
            if (count_ == 3) {
                return std::nullopt;
            }
            const Zonotope before = set_;
            set_ = set_.linear_map(Tensor::eye(set_.dim()) * factor_);
            return Shrunk{set_, before.enclose(set_), dt_, ++count_};
        }
        alg::Ending ending() const { return alg::Ending::exploded; }

      private:
        Zonotope start_, set_;
        double factor_, dt_;
        int count_ = 0;
    };

    Steps start(const LinearSys &, const ReachProblem<> &problem) const {
        return Steps(*problem.initial_set, factor, time_step);
    }
};

/// A struct with both run and start is no algorithm: there is one way only.
struct Both {
    static constexpr const char *name = "both";
    static constexpr auto fields() { return std::make_tuple(); }
    ReachSet<> run(const LinearSys &, const ReachProblem<> &) const { return {}; }
    Shrinking::Steps start(const LinearSys &, const ReachProblem<> &) const;
};
static_assert(!alg::IsAlgorithm<Both, ReachSet<>, const LinearSys &, const ReachProblem<> &>);
static_assert(alg::IsAlgorithm<Shrinking, ReachSet<>, const LinearSys &, const ReachProblem<> &>);

// the algorithm of one's own for the operations of LinearSimulate
struct LinearSimulate : Options {
    Trajectory run(const LinearSys &sys, const SimulationProblem &problem) const {
        return sys.simulate(problem, alg::Exact{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of LinearVerify
struct LinearVerify : Options {
    VerifyResult run(const LinearSys &sys, const ReachProblem<> &problem,
                     const std::vector<Specification> &specs) const {
        return sys.verify(problem, specs, alg::ReachAvoidSupportFunction{});
    }
};

// the algorithm of one's own for the operations of LinearIdentify
struct LinearIdentify : Options {
    LinearFit run(const Trajectory &trajectories) const {
        return LinearSys::identify(trajectories, alg::Dmd{});
    }
};

// the algorithm of one's own for the operations of NonlinearReach
struct NonlinearReach : Options {
    ReachSet<> run(const NonlinearSys &sys, const ReachProblem<> &problem) const {
        return sys.reach(problem, alg::Linearization{.time_step = time_step});
    }
    ReachSet<PolyZonotope> run(const NonlinearSys &sys,
                               const ReachProblem<PolyZonotope> &problem) const {
        return sys.reach(problem, alg::Polynomialization{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of NonlinearSimulate
struct NonlinearSimulate : Options {
    Trajectory run(const NonlinearSys &sys, const SimulationProblem &problem) const {
        return sys.simulate(problem, alg::RungeKutta4{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of NonlinearIdentify
struct NonlinearIdentify : Options {
    NonlinearSys run(const Trajectory &trajectories, const IdentifyBasis &basis) const {
        return NonlinearSys::identify(trajectories, alg::Dmd{}, basis);
    }
};

// the algorithm of one's own for the operations of ParamReach
struct ParamReach : Options {
    ReachSet<> run(const LinParamSys &sys, const ReachProblem<> &problem) const {
        return sys.reach(problem, alg::LinParamStandard{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of DiscreteReach
struct DiscreteReach : Options {
    ReachSet<> run(const LinearSysDT &sys, const ReachProblem<> &problem) const {
        return sys.reach(problem, alg::DiscreteStandard{});
    }
    ReachSet<> run(const NonlinearSysDT &sys, const ReachProblem<> &problem) const {
        return sys.reach(problem, alg::DiscreteLinearization{});
    }
    ReachSet<> run(const NonlinearARX &, const ReachProblem<> &) const { return {}; }
    ReachSet<> run(const NonlinDASys &sys, const ReachProblem<> &problem,
                   const DaeDecomposition *) const {
        return sys.reach(problem, alg::DaeLinearization{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of Conform
struct Conform : Options {
    ConformResult run(const LinearSysDT &, const Trajectory &, const ReachProblem<> &) const {
        return {};
    }
    ConformResult run(const NonlinearSysDT &, const Trajectory &, const ReachProblem<> &) const {
        return {};
    }
    ConformResult run(const LinearARX &, const Trajectory &, const ReachProblem<> &) const {
        return {};
    }
    ConformResult run(const NonlinearARX &, const Trajectory &, const ReachProblem<> &) const {
        return {};
    }
};

// the algorithm of one's own for the operations of DiscreteIdentify
struct DiscreteIdentify : Options {
    LinearSysDT run(const Trajectory &trajectories, std::optional<double> dt) const {
        return LinearSysDT::identify(trajectories, alg::Dmd{}, dt);
    }
    NonlinearSysDT run(const Trajectory &trajectories, const IdentifyBasis &basis,
                       std::optional<double> dt) const {
        return NonlinearSysDT::identify(trajectories, alg::Dmd{}, basis, dt);
    }
    LinearARX run(const Trajectory &trajectories, int64_t order, std::optional<double> dt) const {
        return LinearARX::identify(trajectories, alg::Dmd{}, order, dt);
    }
    NonlinearARX run(const Trajectory &trajectories, int64_t order, const IdentifyBasis &basis,
                     std::optional<double> dt) const {
        return NonlinearARX::identify(trajectories, alg::Dmd{}, order, basis, dt);
    }
};

// the algorithm of one's own for the operations of DaeSimulate
struct DaeSimulate : Options {
    Trajectory run(const NonlinDASys &sys, const Tensor &x0, const Tensor &y_guess, const Tensor &u,
                   double t_final) const {
        return sys.simulate(x0, y_guess, u, t_final, alg::RungeKutta4{.time_step = time_step});
    }
};

// the algorithm of one's own for the operations of HybridReach
struct HybridReach : Options {
    HybridReachSet run(const HybridAutomaton &sys, const HybridReachProblem &problem,
                       const std::vector<HybridSpecification> &specs) const {
        return sys.reach(problem, alg::HybridStandard{.time_step = {time_step}}, specs);
    }
};

// the algorithm of one's own for the operations of HybridIdentify
struct HybridIdentify : Options {
    HybridAutomaton run(const Trajectory &) const { return aux_ball(); }
};


// The operations ----------------------------------------------------------------------------------

/// An algorithm with start and next goes through the same entry and the same checks as one with
/// run; its step is a type of its own, and it ends by itself.
void steps_of_one_own_algorithm() {
    const LinearSys sys = aux_linear();
    const ReachProblem<> good{.initial_set = aux_start(), .t_final = 1.0};
    ReachProblem<> wrong = good;
    wrong.initial_set.reset();
    // 1. the same checks as for an algorithm with run: the option, the problem
    aux_checks(
        "LinearSys::reach with steps",
        [&](double dt, double d, bool ok) { sys.reach(ok ? good : wrong, user<Shrinking>(dt, d)); },
        [&](bool ok) { sys.reach(ok ? good : wrong, alg::Standard{.time_step = 0.1}); });
    // 2. the sets: one per step, the algorithm's own end, and what it says about it
    const ReachSet<> R = sys.reach(good, user<Shrinking>(0.1, 0.5));
    check(R.time_point.size() == 4 && R.time_interval.size() == 3, "steps: three steps");
    check(R.exploded && !R.completed, "steps: the algorithm ended by itself and said why");
    check(R.time.size() == 4 && test::close(R.time.back(), 0.3, 1e-12),
          "steps: the times are the sums of the lengths");
    check(test::close(R.time_point[3].center(), aux_start().center() * 0.125, 1e-12),
          "steps: the set of the last step");
    // 3. the steps of a built-in algorithm collected are its reach
    const alg::Standard standard{.time_step = 0.1};
    const ReachSet<> collected = alg::collect(standard.start(sys, good));
    const ReachSet<> direct = sys.reach(good, standard);
    check(collected.time_point.size() == direct.time_point.size() &&
              test::close(collected.time_point.back().center(), direct.time_point.back().center()),
          "steps: collect gives the reach of a built-in algorithm");
    // 4. a caller that stores nothing takes the steps one at a time
    int seen = 0;
    alg::for_each_step(standard.start(sys, good), [&](const alg::Step<> &) { ++seen; });
    check(seen == 10, "steps: for_each_step visits every step");
}

/// reach, simulate, simulate_random, verify and identify of a linear system.
void linear_sys() {
    const LinearSys sys = aux_linear();
    const ReachProblem<> good{.initial_set = aux_start(),
                              .input_set = Zonotope(Tensor({0.0}), Tensor({{0.1}})),
                              .t_final = 1.0};
    ReachProblem<> wrong = good;
    wrong.initial_set.reset();
    // LinearSys::reach
    aux_checks(
        "LinearSys::reach",
        [&](double dt, double d, bool ok) {
            sys.reach(ok ? good : wrong, user<LinearReach>(dt, d));
        },
        [&](bool ok) { sys.reach(ok ? good : wrong, alg::Standard{.time_step = 0.1}); });
    const ReachSet<> own = sys.reach(good, user<LinearReach>(options(), 0.5));
    const ReachSet<> built_in = sys.reach(good, alg::Standard{.time_step = 0.1});
    check(own.time_point.size() == built_in.time_point.size() &&
              test::close(own.time_point.back().center(), built_in.time_point.back().center()),
          "LinearSys::reach: the sets of the algorithm of the user");

    const SimulationProblem sim{.initial_state = Tensor({{1.0, 1.0}}), .t_final = 0.5};
    SimulationProblem sim_wrong = sim;
    sim_wrong.t_final = -1;
    // LinearSys::simulate
    aux_checks(
        "LinearSys::simulate",
        [&](double dt, double d, bool ok) {
            sys.simulate(ok ? sim : sim_wrong, user<LinearSimulate>(dt, d));
        },
        [&](bool ok) { sys.simulate(ok ? sim : sim_wrong, alg::Exact{.time_step = 0.1}); });
    check(sys.simulate(sim, user<LinearSimulate>(0.1, 0.5)).points().size() == 6,
          "LinearSys::simulate: the points of the algorithm of the user");

    const ReachProblem<sets::Set> rnd{.initial_set = Set(aux_start()), .t_final = 0.5};
    ReachProblem<sets::Set> rnd_wrong = rnd;
    rnd_wrong.initial_set.reset();
    // LinearSys::simulate_random
    aux_checks(
        "LinearSys::simulate_random",
        [&](double dt, double d, bool ok) {
            Rng rng(1);
            sys.simulate_random(ok ? rnd : rnd_wrong, user<LinearSimulate>(dt, d), 3, rng);
        },
        [&](bool ok) {
            Rng rng(1);
            sys.simulate_random(ok ? rnd : rnd_wrong, alg::Exact{.time_step = 0.1}, 3, rng);
        });
    // without a generator: the runs of a fresh Rng(kSeed)
    Rng fresh(kSeed);
    check(test::close(
              sys.simulate_random(rnd, user<LinearSimulate>(0.1, 0.5), 3, fresh).points().back(),
              sys.simulate_random(rnd, user<LinearSimulate>(0.1, 0.5), 3).points().back(), 0.0),
          "LinearSys::simulate_random: the algorithm of the user without a generator");

    const std::vector<Specification> specs{
        Specification::safe_set(test::halfspace(test::column({1.0, 0.0}), 3.0))};
    // LinearSys::verify
    aux_checks(
        "LinearSys::verify",
        [&](double dt, double d, bool ok) {
            sys.verify(ok ? good : wrong, specs, user<LinearVerify>(dt, d));
        },
        [&](bool ok) { sys.verify(ok ? good : wrong, specs, alg::ReachAvoidSupportFunction{}); });
    check(sys.verify(good, specs, user<LinearVerify>(0.1, 0.5)).verified ==
              sys.verify(good, specs, alg::ReachAvoidSupportFunction{}).verified,
          "LinearSys::verify: the verdict of the algorithm of the user");

    const Trajectory run = aux_run();
    const Trajectory empty = aux_one_point();
    // LinearSys::identify
    aux_checks(
        "LinearSys::identify",
        [&](double dt, double d, bool ok) {
            LinearSys::identify(ok ? run : empty, user<LinearIdentify>(dt, d));
        },
        [&](bool ok) { LinearSys::identify(ok ? run : empty, alg::Dmd{}); });
}

/// reach (on zonotopes and on polynomial zonotopes), simulate, simulate_random and identify of a
/// nonlinear system.
void nonlinear_sys() {
    const NonlinearSys sys = aux_nonlinear();
    const ReachProblem<> good{.initial_set = aux_start_1d(), .t_final = 0.5};
    ReachProblem<> wrong = good;
    wrong.initial_set.reset();
    // NonlinearSys::reach
    aux_checks(
        "NonlinearSys::reach",
        [&](double dt, double d, bool ok) {
            sys.reach(ok ? good : wrong, user<NonlinearReach>(dt, d));
        },
        [&](bool ok) { sys.reach(ok ? good : wrong, alg::Linearization{.time_step = 0.1}); });

    const ReachProblem<PolyZonotope> poly{.initial_set = PolyZonotope(aux_start_1d()),
                                          .t_final = 0.3};
    ReachProblem<PolyZonotope> poly_wrong = poly;
    poly_wrong.initial_set.reset();
    // NonlinearSys::reach on polynomial zonotopes
    aux_checks(
        "NonlinearSys::reach on polynomial zonotopes",
        [&](double dt, double d, bool ok) {
            sys.reach(ok ? poly : poly_wrong, user<NonlinearReach>(dt, d));
        },
        [&](bool ok) {
            sys.reach(ok ? poly : poly_wrong, alg::Polynomialization{.time_step = 0.1});
        });

    const SimulationProblem sim{.initial_state = Tensor({{0.5}}), .t_final = 0.5};
    SimulationProblem sim_wrong = sim;
    sim_wrong.t_final = -1;
    // NonlinearSys::simulate
    aux_checks(
        "NonlinearSys::simulate",
        [&](double dt, double d, bool ok) {
            sys.simulate(ok ? sim : sim_wrong, user<NonlinearSimulate>(dt, d));
        },
        [&](bool ok) { sys.simulate(ok ? sim : sim_wrong, alg::RungeKutta4{.time_step = 0.1}); });

    const ReachProblem<sets::Set> rnd{.initial_set = Set(aux_start_1d()), .t_final = 0.5};
    ReachProblem<sets::Set> rnd_wrong = rnd;
    rnd_wrong.initial_set.reset();
    // NonlinearSys::simulate_random
    aux_checks(
        "NonlinearSys::simulate_random",
        [&](double dt, double d, bool ok) {
            Rng rng(1);
            sys.simulate_random(ok ? rnd : rnd_wrong, user<NonlinearSimulate>(dt, d), 3, rng);
        },
        [&](bool ok) {
            Rng rng(1);
            sys.simulate_random(ok ? rnd : rnd_wrong, alg::RungeKutta4{.time_step = 0.1}, 3, rng);
        });
    // without a generator: the runs of a fresh Rng(kSeed)
    Rng fresh(kSeed);
    check(test::close(
              sys.simulate_random(rnd, user<NonlinearSimulate>(0.1, 0.5), 3, fresh).points().back(),
              sys.simulate_random(rnd, user<NonlinearSimulate>(0.1, 0.5), 3).points().back(), 0.0),
          "NonlinearSys::simulate_random: the algorithm of the user without a generator");

    const Trajectory run = aux_run();
    const Trajectory empty = aux_one_point();
    // NonlinearSys::identify
    aux_checks(
        "NonlinearSys::identify",
        [&](double dt, double d, bool ok) {
            NonlinearSys::identify(ok ? run : empty, user<NonlinearIdentify>(dt, d));
        },
        [&](bool ok) { NonlinearSys::identify(ok ? run : empty, alg::Dmd{}); });
}

/// reach of the linear parametric system, the discrete-time systems and the differential-
/// algebraic system, and simulate of the latter.
void other_systems() {
    const Zonotope matrices = Zonotope::matrix(Tensor({{-1.0, 0.0}, {0.0, -2.0}}),
                                               Tensor({{0.0, 0.01}, {0.0, 0.0}}).expand_dims(0));
    const LinParamSys param(matrices);
    const ReachProblem<> good{.initial_set = aux_start(), .t_final = 0.5};
    ReachProblem<> wrong = good;
    wrong.initial_set.reset();
    // LinParamSys::reach
    aux_checks(
        "LinParamSys::reach",
        [&](double dt, double d, bool ok) {
            param.reach(ok ? good : wrong, user<ParamReach>(dt, d));
        },
        [&](bool ok) { param.reach(ok ? good : wrong, alg::LinParamStandard{.time_step = 0.1}); });

    const LinearSysDT dt_sys = aux_linear().linear_sys_dt(0.1);
    const ReachProblem<> dt_good{.initial_set = aux_start(), .t_final = 1.0};
    ReachProblem<> dt_wrong = dt_good;
    dt_wrong.t_final = -1;
    // LinearSysDT::reach
    aux_checks(
        "LinearSysDT::reach",
        [&](double dt, double d, bool ok) {
            dt_sys.reach(ok ? dt_good : dt_wrong, user<DiscreteReach>(dt, d));
        },
        [&](bool ok) { dt_sys.reach(ok ? dt_good : dt_wrong, alg::DiscreteStandard{}); });

    const NonlinearSysDT nl_dt(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.9 * x[0] + 0.1 * u[0]};
        },
        1, 1, 0.1);
    const ReachProblem<> nl_good{.initial_set = aux_start_1d(), .t_final = 0.5};
    ReachProblem<> nl_wrong = nl_good;
    nl_wrong.initial_set.reset();
    // NonlinearSysDT::reach
    aux_checks(
        "NonlinearSysDT::reach",
        [&](double dt, double d, bool ok) {
            nl_dt.reach(ok ? nl_good : nl_wrong, user<DiscreteReach>(dt, d));
        },
        [&](bool ok) { nl_dt.reach(ok ? nl_good : nl_wrong, alg::DiscreteLinearization{}); });

    const NonlinDASys dae = aux_dae();
    const ReachProblem<> dae_good{
        .initial_set = aux_start_1d(), .t_final = 0.3, .y0_guess = Tensor({0.5})};
    ReachProblem<> dae_wrong = dae_good;
    dae_wrong.initial_set.reset();
    // NonlinDASys::reach
    aux_checks(
        "NonlinDASys::reach",
        [&](double dt, double d, bool ok) {
            dae.reach(ok ? dae_good : dae_wrong, user<DiscreteReach>(dt, d));
        },
        [&](bool ok) {
            dae.reach(ok ? dae_good : dae_wrong, alg::DaeLinearization{.time_step = 0.1});
        });
    // NonlinDASys::simulate
    aux_checks(
        "NonlinDASys::simulate",
        [&](double dt, double d, bool ok) {
            dae.simulate(Tensor({0.5}), Tensor({0.25}), Tensor({0.0}), ok ? 0.3 : -1.0,
                         user<DaeSimulate>(dt, d));
        },
        [&](bool ok) {
            dae.simulate(Tensor({0.5}), Tensor({0.25}), Tensor({0.0}), ok ? 0.3 : -1.0,
                         alg::RungeKutta4{.time_step = 0.1});
        });
}

/// conform and identify of the discrete-time systems and the ARX models.
void data_driven_systems() {
    const Trajectory run = aux_run();
    const Trajectory empty = aux_one_point();
    const ReachProblem<> good{.initial_set = aux_start(), .t_final = 0.0};
    ReachProblem<> wrong = good;
    wrong.t_final = -1;
    const LinearSysDT linear = LinearSysDT::identify(run, alg::Dmd{});
    // LinearSysDT::identify
    aux_checks(
        "LinearSysDT::identify",
        [&](double dt, double d, bool ok) {
            LinearSysDT::identify(ok ? run : empty, user<DiscreteIdentify>(dt, d));
        },
        [&](bool ok) { LinearSysDT::identify(ok ? run : empty, alg::Dmd{}); });
    // LinearSysDT::conform
    aux_checks(
        "LinearSysDT::conform",
        [&](double dt, double d, bool ok) {
            linear.conform(run, ok ? good : wrong, user<Conform>(dt, d));
        },
        [&](bool ok) { linear.conform(run, ok ? good : wrong, alg::ConformWhite{}); });

    const NonlinearSysDT nonlinear = NonlinearSysDT::identify(run, alg::Dmd{});
    // NonlinearSysDT::identify
    aux_checks(
        "NonlinearSysDT::identify",
        [&](double dt, double d, bool ok) {
            NonlinearSysDT::identify(ok ? run : empty, user<DiscreteIdentify>(dt, d));
        },
        [&](bool ok) { NonlinearSysDT::identify(ok ? run : empty, alg::Dmd{}); });
    // NonlinearSysDT::conform
    aux_checks(
        "NonlinearSysDT::conform",
        [&](double dt, double d, bool ok) {
            nonlinear.conform(run, ok ? good : wrong, user<Conform>(dt, d));
        },
        [&](bool ok) { nonlinear.conform(run, ok ? good : wrong, alg::ConformWhite{}); });

    const LinearARX arx = LinearARX::identify(run, alg::Dmd{});
    // LinearARX::identify
    aux_checks(
        "LinearARX::identify",
        [&](double dt, double d, bool ok) {
            LinearARX::identify(ok ? run : empty, user<DiscreteIdentify>(dt, d));
        },
        [&](bool ok) { LinearARX::identify(ok ? run : empty, alg::Dmd{}); });
    // LinearARX::conform
    aux_checks(
        "LinearARX::conform",
        [&](double dt, double d, bool ok) {
            arx.conform(run, ok ? good : wrong, user<Conform>(dt, d));
        },
        [&](bool ok) { arx.conform(run, ok ? good : wrong, alg::ConformWhite{}); });

    const NonlinearARX narx = NonlinearARX::identify(run, alg::Dmd{});
    // NonlinearARX::identify
    aux_checks(
        "NonlinearARX::identify",
        [&](double dt, double d, bool ok) {
            NonlinearARX::identify(ok ? run : empty, user<DiscreteIdentify>(dt, d));
        },
        [&](bool ok) { NonlinearARX::identify(ok ? run : empty, alg::Dmd{}); });
    // NonlinearARX::conform
    aux_checks(
        "NonlinearARX::conform",
        [&](double dt, double d, bool ok) {
            narx.conform(run, ok ? good : wrong, user<Conform>(dt, d));
        },
        [&](bool ok) { narx.conform(run, ok ? good : wrong, alg::ConformWhite{}); });
    const ReachProblem<> window{.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4)),
                                .t_final = 0.5};
    ReachProblem<> window_wrong = window;
    window_wrong.initial_set.reset();
    // NonlinearARX::reach
    aux_checks(
        "NonlinearARX::reach",
        [&](double dt, double d, bool ok) {
            narx.reach(ok ? window : window_wrong, user<DiscreteReach>(dt, d));
        },
        [&](bool ok) { narx.reach(ok ? window : window_wrong, alg::DiscreteLinearization{}); });
}

/// reach and identify of a hybrid automaton.
void hybrid_automaton() {
    const HybridAutomaton ball = aux_ball();
    HybridReachProblem good;
    good.initial_set = Interval(test::vec({1.0, 0.0}), test::vec({1.2, 0.0})).zonotope();
    good.t_final = 0.5;
    HybridReachProblem wrong = good;
    wrong.initial_set.reset();
    // HybridAutomaton::reach
    aux_checks(
        "HybridAutomaton::reach",
        [&](double dt, double d, bool ok) {
            ball.reach(ok ? good : wrong, user<HybridReach>(dt, d));
        },
        [&](bool ok) { ball.reach(ok ? good : wrong, alg::HybridStandard{.time_step = {0.1}}); });

    const Trajectory run = aux_run();
    const Trajectory empty = aux_one_point();
    // HybridAutomaton::identify
    aux_checks(
        "HybridAutomaton::identify",
        [&](double dt, double d, bool ok) {
            HybridAutomaton::identify(ok ? run : empty, user<HybridIdentify>(dt, d));
        },
        [&](bool ok) { HybridAutomaton::identify(ok ? run : empty, alg::HybridIdentify{}); });
}

/// An algorithm that is not a C++ struct (one registered from Python) is an Algorithm of its own
/// model: it is listed with its options, checked and run through the same entry.
void algorithm_of_a_model() {
    using Model = alg::AlgorithmOf<ReachSet<>, LinearSys, ReachProblem<>>;
    struct Dynamic final : Model::Concept {
        std::string name() const override { return "dynamic"; }
        void validate() const override {
            CORA_FAIL(Error::wrong_value, "dynamic: nothing is valid");
        }
        std::vector<OptionInfo> options() const override { return {}; }
        ReachSet<> run(const LinearSys &, const ReachProblem<> &) const override { return {}; }
    };
    const Model model(std::make_shared<const Dynamic>());
    const LinearSys sys = aux_linear();
    const ReachProblem<> problem{.initial_set = aux_start(), .t_final = 1.0};
    check(model.name() == "dynamic", "a model: its name");
    check(test::raises([&] { sys.reach(problem, model); }, Error::wrong_value),
          "a model: its options are checked through the same entry");
    ChecksScope off(false);
    check(!test::throws([&] { sys.reach(problem, model); }), "a model: the checks off");
}

/// The options of an algorithm of one's own are read from its fields, as for a built-in one.
void options_are_listed() {
    const alg::AlgorithmOf<ReachSet<>, LinearSys, ReachProblem<>> own = user<LinearReach>(0.1, 0.5);
    const std::vector<OptionInfo> infos = own.options();
    check(own.name() == "mine" && infos.size() == 2, "the name and the options");
    check(infos[0].name == "time_step" && infos[0].requirement == "positive and finite" &&
              infos[0].type == "float" && !infos[0].doc.empty(),
          "time_step: the common option, with its description");
    check(infos[1].name == "damping" && infos[1].requirement == "in [0, 1]" &&
              infos[1].default_value == "0.5",
          "damping: an option of its own, with its default");
}

/// Whether LinearSys::reach takes an algorithm of the type A.
template <class A>
concept ReachesLinearSys = requires(const LinearSys &sys, const ReachProblem<> &problem,
                                    const A &alg) { sys.reach(problem, alg); };

/// A struct with both run and start: no algorithm, whatever else it has.
struct RunAndStart {
    static constexpr const char *name = "both";
    static constexpr auto fields() { return std::make_tuple(); }
    ReachSet<> run(const LinearSys &, const ReachProblem<> &) const { return {}; }
    alg::Steps<> start(const LinearSys &, const ReachProblem<> &) const;
};

/// Built-in algorithms are Algorithms like those of one's own: one entry takes both, an
/// algorithm that does not fit the system does not compile, one with both run and start is no
/// algorithm, and the steps of any algorithm with steps go to a callback.
void one_type_for_all_algorithms() {
    const LinearSys sys = aux_linear();
    const ReachProblem<> good{.initial_set = aux_start(), .t_final = 1.0};
    // 1. a built-in algorithm held as an Algorithm is the same algorithm
    const alg::ReachOf<LinearSys> held = alg::Standard{.time_step = 0.1};
    const ReachSet<> direct = sys.reach(good, alg::Standard{.time_step = 0.1});
    const ReachSet<> through = sys.reach(good, held);
    check(held.name() == "standard" && through.time_point.size() == direct.time_point.size() &&
              test::close(through.time_point.back().center(), direct.time_point.back().center()),
          "built-in: held as an Algorithm, it gives the same sets");
    // 2. the steps of a held algorithm, and the refusal for one that has none
    int seen = 0;
    alg::for_each_step(held.start(sys, good), [&](const alg::Step<> &) { ++seen; });
    check(seen == 10, "built-in: the steps of a held algorithm");
    check(
        test::raises([&] { alg::ReachOf<LinearSys>(user<LinearReach>(0.1, 0.5)).start(sys, good); },
                     Error::not_supported),
        "an algorithm with run only has no steps");
    // 3. the callback overload takes every algorithm with steps
    int sets_seen = 0;
    const ReachSet<> none = sys.reach(good, held, [&](const Zonotope &) { ++sets_seen; });
    check(sets_seen == 10 && none.time_point.empty(), "callback: one set per step, none stored");
    // 4. what does not fit does not compile
    static_assert(!ReachesLinearSys<alg::Linearization>,
                  "a nonlinear algorithm is no algorithm of a linear system");
    static_assert(
        ReachesLinearSys<alg::Krylov> && ReachesLinearSys<alg::LinearReach>,
        "Krylov and the variant of the linear algorithms are algorithms of a linear system");
    static_assert(!std::convertible_to<RunAndStart, alg::ReachOf<LinearSys>>,
                  "run and start together: no algorithm");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    linear_sys();
    steps_of_one_own_algorithm();
    nonlinear_sys();
    other_systems();
    data_driven_systems();
    hybrid_automaton();
    algorithm_of_a_model();
    options_are_listed();
    one_type_for_all_algorithms();
    return test::finish("custom algorithms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
