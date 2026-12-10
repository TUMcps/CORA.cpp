// test_algorithm_by_name - every built-in algorithm of every operation, chosen by its name
//
// For every operation that takes an algorithm (register_algorithm.h's Operations) and every
// built-in name of its class and method: the name makes the algorithm with its default options
// through the registry, exactly the registered combinations do (a name of another operation is
// refused), an unknown option is refused with the closest one. The overload that takes the name
// gives the result of the struct bit for bit: LinearSys.reach (every algorithm of the variant and
// krylov), NonlinearSys.reach and LinearSys.simulate; an own algorithm is found by its name too.

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options_by_name.h"
#include "cora/global/registry.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names that the operation Op made with their default options, added to `made` per owner.
template <class Op>
void aux_make_all(std::map<std::string, std::set<std::string>> &made) {
    const Owner owner = owner_of<Op>();
    for (const Choice &c : algorithm_registry().list(owner)) {
        const AlgorithmEntry entry = algorithm_registry().find(owner, c.name);
        if (c.built_in && entry.template factory<typename Op::Alg>() != nullptr) {
            (void)algorithm_by_name<Op>(c.name);
            made[owner.name()].insert(c.name);
        }
    }
}

/// Every operation of the list, by index.
template <std::size_t... I>
void aux_make_every(std::map<std::string, std::set<std::string>> &made, std::index_sequence<I...>) {
    (aux_make_all<std::tuple_element_t<I, Operations>>(made), ...);
}

/// Whether two lists of zonotopes are equal bit for bit.
bool aux_same(const std::vector<sets::Zonotope> &a, const std::vector<sets::Zonotope> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (!a[k].isequal(b[k], 0.0)) {
            return false;
        }
    }
    return true;
}

/// Whether two reachable sets are equal bit for bit.
bool aux_same(const ReachSet<> &a, const ReachSet<> &b) {
    return aux_same(a.time_interval, b.time_interval) && aux_same(a.time_point, b.time_point);
}

/// The stable system x' = A x + u of the test, and its problem.
LinearSys aux_system() {
    return LinearSys(Tensor({{-1.0, -4.0}, {4.0, -1.0}}), Tensor({{1.0}, {0.0}}));
}

/// The problem of the test: a box of initial states, a box of inputs, a short horizon.
ReachProblem<> aux_problem() {
    ReachProblem<> p;
    p.initial_set = sets::Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    p.input_set = sets::Zonotope(Tensor({0.0}), Tensor({{0.05}}));
    p.t_final = 0.4;
    return p;
}

} // namespace


void every_built_in_name_of_every_operation() {
    // each name of each owner is made by an operation of the owner
    std::map<std::string, std::set<std::string>> made;
    aux_make_every(made, std::make_index_sequence<std::tuple_size_v<Operations>>());
    std::size_t names = 0;
    for (const Owner &owner : algorithm_registry().owners()) {
        for (const Choice &c : algorithm_registry().list(owner)) {
            if (c.built_in) {
                ++names;
                check(made[owner.name()].count(c.name) == 1,
                      owner.name() + ": '" + c.name + "' is made by its name");
            }
        }
    }
    check(names >= 40, "every built-in algorithm is checked");
    // a name of another operation is refused, with the names there are
    check(raises([] { (void)algorithm_by_name<op::NonlinearSysReach>("krylov"); },
                 Error::wrong_value),
          "krylov is no algorithm of NonlinearSys.reach");
    check(raises([] { (void)algorithm_by_name<op::LinearSysReach>("linearization"); },
                 Error::wrong_value),
          "linearization is no algorithm of LinearSys.reach");
}

void the_overload_by_name_gives_the_same_sets() {
    const LinearSys sys = aux_system();
    const ReachProblem<> p = aux_problem();
    // each struct of the variant, and krylov, against its name
    check(aux_same(sys.reach(p, alg::Standard{.time_step = 0.05}),
                   sys.reach(p, "standard", {{"time_step", 0.05}})),
          "standard by name");
    check(aux_same(sys.reach(p, alg::WrappingFree{.time_step = 0.05}),
                   sys.reach(p, "wrapping_free", {{"time_step", 0.05}})),
          "wrapping_free by name");
    check(aux_same(sys.reach(p, alg::FromStart{.time_step = 0.05}),
                   sys.reach(p, "from_start", {{"time_step", 0.05}})),
          "from_start by name");
    check(aux_same(sys.reach(p, alg::Krylov{.time_step = 0.05}),
                   sys.reach(p, "krylov", {{"time_step", 0.05}})),
          "krylov by name");
    // the options by name are checked: an unknown one, a value out of range
    check(raises([&] { (void)sys.reach(p, "standard", {{"time_stp", 0.05}}); },
                 Error::redundant_name_value_pair),
          "an unknown option is refused");
    check(
        raises([&] { (void)sys.reach(p, "standard", {{"time_step", -1.0}}); }, Error::wrong_value),
        "a value out of range is refused");
    check(raises([&] { (void)sys.reach(p, "standrd", {{"time_step", 0.05}}); }, Error::wrong_value),
          "an unknown name is refused");
}

void simulate_and_nonlinear_reach_by_name() {
    // LinearSys.simulate: the built-in variant by name, bit for bit
    const LinearSys sys = aux_system();
    SimulationProblem s;
    s.initial_state = Tensor({{1.0, 0.0}});
    s.t_final = 0.5;
    const Trajectory a = sys.simulate(s, alg::Exact{.time_step = 0.1});
    const Trajectory b = sys.simulate(s, "exact", {{"time_step", 0.1}});
    check(test::close(*a.x(), *b.x(), 0.0), "simulate by name");
    // NonlinearSys.reach: linearization by name
    const NonlinearSys pendulum(
        [](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u) {
            return std::vector<tensor::Expr>{x[1], -x[0] + u[0]};
        },
        2, 1);
    ReachProblem<> p = aux_problem();
    p.t_final = 0.1;
    check(aux_same(pendulum.reach(p, alg::Linearization{.time_step = 0.05}),
                   pendulum.reach(p, "linearization", {{"time_step", 0.05}})),
          "linearization by name");
}

void discrete_systems_and_random_runs_by_name() {
    // LinearSysDT.reach and LinearSysDT.identify: the name gives the struct's result
    const LinearSysDT dt(Tensor({{0.9, 0.2}, {-0.2, 0.9}}), Tensor({{0.1}, {0.2}}), std::nullopt,
                         std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.1);
    ReachProblem<> p = aux_problem();
    p.t_final = 0.5;
    check(aux_same(dt.reach(p, alg::DiscreteStandard{}), dt.reach(p, "standard")),
          "LinearSysDT.reach by name");
    check(raises([&] { (void)dt.reach(p, "krylov"); }, Error::wrong_value),
          "an algorithm of another operation is refused");
    Rng runs(3);
    const Tensor x0 = sets::Zonotope(Tensor::zeros({2}), Tensor::eye(2)).rand_point(5, runs);
    const Tensor u = sets::Zonotope(Tensor::zeros({1}), Tensor::eye(1))
                         .rand_point(5 * 12, runs)
                         .reshape(Shape{5, 12, 1});
    const Trajectory T = dt.simulate(x0, 1.1, u);
    const Trajectory data(u.slice(1, 0, 11), T.x(), std::nullopt, {}, 0.1);
    const LinearSysDT fit = LinearSysDT::identify(data, alg::Dmd{});
    const LinearSysDT byname = LinearSysDT::identify(data, "dmd", std::nullopt);
    check(test::close(fit.A(), byname.A(), 0.0) && test::close(*fit.B(), *byname.B(), 0.0),
          "LinearSysDT.identify by name");
    check(test::close(byname.A(), dt.A(), 1e-8), "the fit recovers the system");
    // simulate_random by name: the same seed gives the same runs
    const LinearSys sys = aux_system();
    const RandomSimulationProblem rp{.initial_set = sets::Set(*aux_problem().initial_set),
                                     .t_final = 0.4};
    Rng r1(5), r2(5);
    const Trajectory a = sys.simulate_random(rp, alg::Exact{.time_step = 0.1}, 3, r1);
    const Trajectory b = sys.simulate_random(rp, "exact", 3, r2, {{"time_step", 0.1}});
    check(test::close(*a.x(), *b.x(), 0.0), "simulate_random by name");
}

void nonlinear_systems_by_name() {
    const auto f = [](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u) {
        return std::vector<tensor::Expr>{x[1], -x[0] + u[0]};
    };
    // NonlinearSys.simulate and simulate_random: Runge-Kutta by name, bit for bit
    const NonlinearSys sys(f, 2, 1);
    SimulationProblem s;
    s.initial_state = Tensor({{1.0, 0.0}});
    s.input = Tensor({0.2});
    s.t_final = 0.3;
    const Trajectory a = sys.simulate(s, alg::RungeKutta4{.time_step = 0.05});
    const Trajectory b = sys.simulate(s, "runge_kutta4", {{"time_step", 0.05}});
    check(test::close(*a.x(), *b.x(), 0.0), "NonlinearSys.simulate by name");
    const RandomSimulationProblem rp{.initial_set = sets::Set(*aux_problem().initial_set),
                                     .input_set = sets::Set(*aux_problem().input_set),
                                     .t_final = 0.3};
    Rng r1(7), r2(7);
    const Trajectory c = sys.simulate_random(rp, alg::RungeKutta4{.time_step = 0.05}, 2, r1);
    const Trajectory d = sys.simulate_random(rp, "runge_kutta4", 2, r2, {{"time_step", 0.05}});
    check(test::close(*c.x(), *d.x(), 0.0), "NonlinearSys.simulate_random by name");
    // NonlinearSysDT.reach: linearization by name
    const NonlinearSysDT dt(
        [](const std::vector<tensor::Expr> &x, const std::vector<tensor::Expr> &u) {
            return std::vector<tensor::Expr>{x[0] + 0.1 * x[1] + u[0], x[1] - 0.1 * x[0]};
        },
        2, 1, 0.1);
    ReachProblem<> p = aux_problem();
    p.t_final = 0.3;
    check(aux_same(dt.reach(p, alg::DiscreteLinearization{}), dt.reach(p, "linearization")),
          "NonlinearSysDT.reach by name");
}


// ===========================================  MAIN  =========================================== //

int main() {
    every_built_in_name_of_every_operation();
    the_overload_by_name_gives_the_same_sets();
    simulate_and_nonlinear_reach_by_name();
    discrete_systems_and_random_runs_by_name();
    nonlinear_systems_by_name();
    return test::finish("algorithm by name");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
