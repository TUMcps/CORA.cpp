// test_linear_sys_reach_poly - linearSys reach from a polynomial zonotope: the sets of "standard"
//
// and "wrapping-free" stay polynomial zonotopes with the factors of the initial set, with and
// without an input set, and hold the trajectories of simulate_random from the same problem

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_standard.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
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
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = [-1 -4; 4 -1] x + [1; 0.5] u.
LinearSys aux_system() {
    return LinearSys(Tensor({{-1.0, -4.0}, {4.0, -1.0}}), Tensor({{1.0}, {0.5}}));
}

/// A polynomial zonotope with a quadratic term, so that it is no zonotope.
PolyZonotope aux_start() {
    const Tensor c = test::vec({1.0, 0.5});
    const Tensor G = Tensor({{0.1, 0.0}, {0.0, 0.1}, {0.02, 0.02}});
    return PolyZonotope(c, G, c.zeros_like({0, 2}), Exponents{{1, 0}, {0, 1}, {1, 1}}, {1, 2});
}

/// Whether the identifiers of the factors of `from` are among those of `to`.
bool aux_keeps_factors(const PolyZonotope &from, const PolyZonotope &to) {
    return std::all_of(from.ids().begin(), from.ids().end(), [&](int64_t id) {
        return std::find(to.ids().begin(), to.ids().end(), id) != to.ids().end();
    });
}

/// For each algorithm, with and without an input set: polynomial zonotopes that keep the factors of
/// X0 and hold the sampled trajectories at the step times.
void the_class_survives_and_encloses(const std::string &b) {
    const LinearSys sys = aux_system();
    const PolyZonotope X0 = aux_start();
    const Zonotope U(test::vec({0.1}), Tensor({{0.2}}));
    const double dt = 0.05;
    for (const bool with_input : {false, true}) {
        const ReachProblem<PolyZonotope> problem{
            .initial_set = X0,
            .input_set = with_input ? std::optional<Zonotope>(U) : std::nullopt,
            .t_final = 0.5};
        // the sampled trajectories of the same problem, at the step times
        Rng rng(4);
        const Trajectory runs = sys.simulate_random(problem, alg::Exact{.time_step = dt}, 30, rng);
        for (const alg::PolyLinearReach &a :
             {alg::PolyLinearReach(alg::Standard{.time_step = dt}),
              alg::PolyLinearReach(alg::WrappingFree{.time_step = dt})}) {
            const ReachSet<PolyZonotope> R = sys.reach(problem, a);
            const std::string o = b + ", " + R.algorithm + (with_input ? ", input" : "");
            check(R.time_point.size() == 11 && R.time_interval.size() == 10,
                  o + ": eleven time points, ten steps");
            check(aux_keeps_factors(X0, R.time_point.back()) &&
                      aux_keeps_factors(X0, R.time_interval.back()),
                  o + ": the sets keep the factors of X0");
            // every sampled state at t_k lies in the set of t_k
            bool inside = true;
            for (std::size_t k = 0; k < R.time_point.size(); ++k) {
                inside = inside && Zonotope(R.time_point[k])
                                       .contains(runs.points_at(int64_t(k)), "exact", 1e-9)
                                       .all();
            }
            check(inside, o + ": the trajectories lie in the sets");
        }
    }
}

/// The algorithm by name gives the same sets; the verified float steps take zonotopes only.
void by_name_and_refusals(const std::string &b) {
    const LinearSys sys = aux_system();
    const ReachProblem<PolyZonotope> problem{.initial_set = aux_start(), .t_final = 0.2};
    const ReachSet<PolyZonotope> R = sys.reach(problem, alg::WrappingFree{.time_step = 0.05});
    const ReachSet<PolyZonotope> N = sys.reach(problem, "wrapping_free", {{"time_step", 0.05}});
    check(test::close(N.time_point.back().generators(), R.time_point.back().generators(), 0),
          b + ": the algorithm by name");
    // the refusals, each naming the call
    const PolyZonotope X1(Zonotope(test::vec({1.0}), Tensor({{0.1}})));
    test::refuses_all({
        {"linear_step = coralean",
         [&] {
             sys.reach(problem,
                       alg::Standard{.time_step = 0.05, .linear_step = alg::LinearStep::coralean});
         },
         Error::not_supported, "LinearSys.reach"},
        {"an algorithm of zonotopes only by name",
         [&] { sys.reach(problem, "from_start", {{"time_step", 0.05}}); }, Error::wrong_value,
         "LinearSys.reach"},
        {"a set of the wrong dimension",
         [&] {
             sys.reach(ReachProblem<PolyZonotope>{.initial_set = X1, .t_final = 0.2},
                       alg::Standard{.time_step = 0.05});
         },
         Error::dimension_mismatch, "LinearSys.reach"},
    });
}

/// With the checks off the sets are the same.
void checks_and_their_switch() {
    const LinearSys sys = aux_system();
    const ReachProblem<PolyZonotope> problem{.initial_set = aux_start(), .t_final = 0.2};
    const ReachSet<PolyZonotope> on = sys.reach(problem, alg::Standard{.time_step = 0.05});
    ChecksScope off(false);
    const ReachSet<PolyZonotope> no = sys.reach(problem, alg::Standard{.time_step = 0.05});
    check(test::close(no.time_point.back().center(), on.time_point.back().center(), 0),
          "reach: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_class_survives_and_encloses(b);
        by_name_and_refusals(b);
    });
    checks_and_their_switch();
    return test::finish("linearSys reach from a polynomial zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
