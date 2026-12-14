// test_nonlinear_sys_dt_reach_poly - nonlinearSysDT reach, post and outputSet from a polynomial
//
// zonotope: the sets stay polynomial zonotopes with the factors of the initial set, the errors are
// zonotopes, and sampled trajectories lie in the states and the outputs of every tensor order

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/linReach.m
// CORA: contDynamics/@contDynamics/outputSet.m
// PROPERTY: contDynamics/@nonlinearSysDT/reach.m
// PROPERTY: contDynamics/@nonlinearSysDT/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = (x0 + 0.1 x1 + u, x1 - 0.1 sin x0), the output y = x0 x1 + x0.
NonlinearSysDT aux_pendulum() {
    return NonlinearSysDT(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + 0.1 * x[1] + u[0], x[1] - 0.1 * sin(x[0])};
        },
        2, 1, 0.1,
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0] * x[1] + x[0]};
        },
        1);
}

/// The initial set: the box of radius 0.05 around (1, 0.5) as a polynomial zonotope.
PolyZonotope aux_start() {
    return PolyZonotope(Zonotope(test::vec({1.0, 0.5}), Tensor({{0.05, 0.0}, {0.0, 0.05}})));
}

/// Whether every point (rows) lies in the zonotope enclosure of the polynomial zonotope.
bool aux_inside(const PolyZonotope &S, const Tensor &points) {
    return Zonotope(S).contains(points, "exact", 1e-9).all();
}

/// Whether the identifiers of the factors of `from` are among those of `to`.
bool aux_keeps_factors(const PolyZonotope &from, const PolyZonotope &to) {
    return std::all_of(from.ids().begin(), from.ids().end(), [&](int64_t id) {
        return std::find(to.ids().begin(), to.ids().end(), id) != to.ids().end();
    });
}

/// The class survives: polynomial zonotopes with the factors of X0, zonotope errors; sampled
/// trajectories lie in the states and the outputs, for each tensor order.
void the_class_survives_and_encloses(const std::string &b) {
    const NonlinearSysDT sys = aux_pendulum();
    const PolyZonotope X0 = aux_start();
    const Zonotope U(test::vec({0.0}), Tensor({{0.01}}));
    for (int order : {2, 3}) {
        const ReachProblem<PolyZonotope> problem{.initial_set = X0, .input_set = U, .t_final = 0.5};
        const alg::DiscreteLinearization alg{.tensor_order = order, .tensor_order_output = order};
        const ReachSet<PolyZonotope> R = sys.reach(problem, alg);
        const ReachSet<PolyZonotope> Y = sys.output_set(R, problem, alg);
        static_assert(std::is_same_v<decltype(R.time_point[0]), const PolyZonotope &>);
        const std::string o = b + ", order " + std::to_string(order);
        check(R.time_point.size() == 6 && R.error.size() == 6 && Y.time_point.size() == 6,
              o + ": six time points, six errors");
        check(aux_keeps_factors(X0, R.time_point.back()) && R.time_point.back().num_dependent() > 0,
              o + ": the last set keeps the factors of X0");
        // trajectories from points of X0 under constant inputs of U
        Rng rng(3);
        Tensor x = X0.rand_point(40, rng);
        const Tensor u = U.rand_point(40, rng);
        bool inside = true;
        for (std::size_t k = 0; k < R.time_point.size(); ++k) {
            inside = inside && aux_inside(R.time_point[k], x) &&
                     aux_inside(Y.time_point[k], sys.output(x, u));
            x = sys.next_state(x, u);
        }
        check(inside, o + ": the trajectories lie in the states and the outputs");
    }
}

/// post is the step of reach, and a zonotope through post gives the set of the zonotope enclosure
/// on the error.
void post_is_the_step_of_reach(const std::string &b) {
    const NonlinearSysDT sys = aux_pendulum();
    const PolyZonotope X0 = aux_start();
    const Zonotope U(test::vec({0.0}), Tensor({{0.01}}));
    const alg::DiscreteLinearization alg{};
    const ReachSet<PolyZonotope> R = sys.reach(
        ReachProblem<PolyZonotope>{.initial_set = X0, .input_set = U, .t_final = 0.1}, alg);
    const auto [next, error] = sys.post(X0, U, alg);
    check(test::close(next.center(), R.time_point[1].center(), 0) &&
              test::close(next.generators(), R.time_point[1].generators(), 0) &&
              test::close(error.generators(), R.error[1].generators(), 0),
          b + ": post is the first step of reach");
    // the error of the polynomial step is that of the zonotope enclosure of X0
    const auto [znext, zerror] = sys.post(Zonotope(X0), U, alg);
    check(test::close(error.center(), zerror.center(), 0) &&
              test::close(error.generators(), zerror.generators(), 0),
          b + ": the error is computed on the zonotope enclosure");
    // by name: the same sets
    const ReachSet<PolyZonotope> N =
        sys.reach(ReachProblem<PolyZonotope>{.initial_set = X0, .input_set = U, .t_final = 0.1},
                  "linearization");
    check(test::close(N.time_point[1].generators(), R.time_point[1].generators(), 0),
          b + ": the algorithm by name");
}

/// A set of the wrong dimension is refused; with the checks off the sets are the same.
void refusals_and_the_switch() {
    const NonlinearSysDT sys = aux_pendulum();
    const PolyZonotope X1(Zonotope(test::vec({1.0}), Tensor({{0.1}})));
    test::refuses_all({
        {"a set of the wrong dimension",
         [&] {
             sys.reach(ReachProblem<PolyZonotope>{.initial_set = X1, .t_final = 0.2},
                       alg::DiscreteLinearization{});
         },
         Error::not_supported, "NonlinearSysDT.reach"},
        {"post of the wrong dimension", [&] { sys.post(X1, std::nullopt, {}); },
         Error::not_supported, "NonlinearSysDT.post"},
        {"output_set of no time points",
         [&] { sys.output_set(ReachSet<PolyZonotope>{}, {.initial_set = X1, .t_final = 0.2}, {}); },
         Error::wrong_value, "NonlinearSysDT.output_set"},
    });
    const ReachProblem<PolyZonotope> problem{.initial_set = aux_start(), .t_final = 0.2};
    const ReachSet<PolyZonotope> on = sys.reach(problem, alg::DiscreteLinearization{});
    ChecksScope off(false);
    const ReachSet<PolyZonotope> no = sys.reach(problem, alg::DiscreteLinearization{});
    check(test::close(no.time_point.back().center(), on.time_point.back().center(), 0),
          "reach: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_class_survives_and_encloses(b);
        post_is_the_step_of_reach(b);
    });
    refusals_and_the_switch();
    return test::finish("nonlinearSysDT reach from a polynomial zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
