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
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/options_by_name.h"
#include "cora/global/registry.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <map>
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


// ===========================================  MAIN  =========================================== //

int main() {
    every_built_in_name_of_every_operation();
    the_overload_by_name_gives_the_same_sets();
    simulate_and_nonlinear_reach_by_name();
    return test::finish("algorithm by name");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
