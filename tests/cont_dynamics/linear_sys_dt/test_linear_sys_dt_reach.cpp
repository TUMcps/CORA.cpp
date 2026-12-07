// test_linear_sys_dt_reach - linearSysDT reach and outputSet: random runs stay in the sets
//
// Random runs with initial states in R0, inputs in u_nom + U, disturbances in W and noise in V
// (fixed seeds) lie in the reachable states and outputs, also when the sets are reduced; wrong
// sets are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/reach.m
// CORA: contDynamics/@linearSysDT/outputSet.m
// PROPERTY: contDynamics/@linearSysDT/reach.m
// PROPERTY: contDynamics/@linearSysDT/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A damped rotation with an input, an offset, a disturbance and an output with feedthrough.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.2, 0.0}, {-0.2, 0.9, 0.1}, {0.0, 0.0, 0.8}}),
                       Tensor({{0.1, 0.0}, {0.0, 0.2}, {0.3, 0.1}}), test::vec({0.01, 0.0, -0.02}),
                       Tensor({{1.0, 0.0, 1.0}, {0.0, 1.0, 0.0}}), Tensor({{0.0, 0.5}, {0.2, 0.0}}),
                       test::vec({0.1, -0.1}), Tensor({{1.0}, {0.0}, {1.0}}),
                       Tensor({{1.0, 0.0}, {0.5, 1.0}}), 0.1);
}

/// The sets of the runs: R0, U, W, V, and a nominal input of 6 time points.
ReachProblem<> aux_problem() {
    ReachProblem<> P;
    P.initial_set =
        Zonotope(test::vec({1.0, 0.0, 0.5}), Tensor({{0.1, 0.0, 0.0}, {0.0, 0.1, 0.05}}));
    P.input_set = Zonotope(test::vec({0.0, 0.1}), Tensor({{0.2, 0.0}, {0.1, 0.1}}));
    P.disturbance_set = Zonotope(test::vec({0.0}), Tensor({{0.05}}));
    P.noise_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.01, 0.0}, {0.0, 0.02}}));
    P.input = Tensor({{1.0, 0.0}, {0.5, -0.5}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, 0.0}, {0.3, 0.3}});
    P.t_final = 0.5;
    return P;
}

/// Runs lie in the sets.
void runs_lie_in_the_sets(const std::string &b) {
    const LinearSysDT sys = aux_system();
    const ReachProblem<> P = aux_problem();
    Rng rng(11);
    const int64_t N = 40, K = 6;
    const Tensor x0 = P.initial_set->rand_point(N, rng);
    // per run and time point: u_nom + a point of U, a point of W, a point of V
    const Tensor u =
        P.input->expand_dims(0) + P.input_set->rand_point(N * K, rng).reshape(Shape{N, K, 2});
    const Tensor w = P.disturbance_set->rand_point(N * (K - 1), rng).reshape(Shape{N, K - 1, 1});
    const Tensor v = P.noise_set->rand_point(N * K, rng).reshape(Shape{N, K, 2});
    const Trajectory T = sys.simulate(x0, P.t_final, u, w, v);
    for (const int order : {50, 2}) {
        const ReachSet<> R = sys.reach(P, alg::DiscreteStandard{.zonotope_order = order});
        const ReachSet<> Y = sys.output_set(R, P);
        check(R.time_point.size() == 6 && Y.time_point.size() == 6 && R.time_interval.empty(),
              b + ": six time points");
        for (int64_t k = 0; k < K; ++k) {
            const Tensor xk = T.x()->slice(2, k, k + 1).reshape(Shape{N, 3});
            const Tensor yk = T.y()->slice(2, k, k + 1).reshape(Shape{N, 2});
            check(R.time_point[std::size_t(k)].contains(xk, "exact", 1e-9).all(),
                  b + ": the states at " + std::to_string(k));
            check(Y.time_point[std::size_t(k)].contains(yk, "exact", 1e-9).all(),
                  b + ": the outputs at " + std::to_string(k));
        }
    }
}

/// Wrong sets are refused.
void wrong_sets_are_refused(const std::string &b) {
    const LinearSysDT sys = aux_system();
    ReachProblem<> P = aux_problem();
    P.initial_set = Zonotope(test::vec({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { sys.reach(P, alg::DiscreteStandard{}); }, Error::dimension_mismatch),
          b + ": R0 of the wrong dimension");
    check(
        test::raises([&] { sys.reach(aux_problem(), alg::DiscreteStandard{.zonotope_order = 0}); },
                     Error::wrong_value),
        b + ": zonotope_order 0");
    const ReachSet<> on = sys.reach(aux_problem(), alg::DiscreteStandard{});
    ChecksScope off(false);
    const ReachSet<> R = sys.reach(aux_problem(), alg::DiscreteStandard{});
    check(test::close(sys.output_set(R, aux_problem()).time_point.back().center(),
                      sys.output_set(on, aux_problem()).time_point.back().center(), 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        runs_lie_in_the_sets(b);
        wrong_sets_are_refused(b);
    });
    return test::finish("linearSysDT reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
