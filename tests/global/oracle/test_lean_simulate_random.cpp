// test_lean_simulate_random - the drawn start states and inputs of simulate_random
//
// simulate_random of a linear or nonlinear system, a hybrid and a parallel hybrid automaton draws
// one start state and one constant input per run from their zonotopes. The test repeats the draws
// and compares the states and inputs that the runs record with CORALean's points, bit for bit; that
// they lie in the sets is `Zonotope.randPointFloat_mem` at the reals (a certificate of the kind
// `reals`). The runs are checked in test_lean_checks_simulate, which certifies simulate_random; a
// draw in its set alone does not.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/simulateRandom.m
// CORA: hybridDynamics/@hybridAutomaton/simulateRandom.m
// CORA: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "../../dynamics/hybrid_automaton/hybrid_testing.h"
#include "../../dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton_testing.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kRuns = 6;

/// The points of Z at the next factors of `rng`, computed by the oracle, one per row.
lean::Tensor aux_points(const Zonotope &Z, Rng &rng) {
    const int64_t m = Z.nr_generators();
    const Tensor B = Tensor::from_data(rng.uniform(std::size_t(m * kRuns), -1.0, 1.0), {m, kRuns});
    return lean::ask("zonotope.randPoint", {{"c", lean::Wire(Z.center())},
                                            {"G", lean::Wire(Z.generators().matrix_transpose())},
                                            {"B", lean::Wire(B)}})
        .get<lean::Tensor>("P");
}

/// The start states of the runs, and their inputs at the first step, against the oracle's points.
void aux_runs(const std::string &what, const Trajectory &traj, const Zonotope &X0,
              const Zonotope &U, uint64_t seed) {
    Rng draws(seed);
    oracle::check(what + " start states", traj.initial_state().reshape({kRuns, X0.dim()}),
                  aux_points(X0, draws));
    const Tensor u = *traj.u();
    oracle::check(what + " inputs", u.slice(1, 0, 1).reshape({kRuns, U.dim()}),
                  aux_points(U, draws));
}

/// The runs of a linear system do not record their inputs: the start states, and the runs from the
/// oracle's states and inputs are the runs of simulate_random.
void aux_linear(oracle::Random &rnd) {
    const LinearSys sys(rnd.matrix(3, 3) * 0.3, rnd.matrix(3, 2));
    const Zonotope X0 = rnd.zonotope(3, 4), U = rnd.zonotope(2, 3);
    Rng rng(21), draws(21);
    // one start state and one constant input per run
    const Trajectory traj =
        sys.simulate_random({.initial_set = X0, .input_set = U, .t_final = 0.2}, kRuns, rng);
    // the drawn start states against the recorded ones
    const Tensor x0 = aux_points(X0, draws).gather(), u = aux_points(U, draws).gather();
    oracle::check("linearSys start states", traj.initial_state().reshape({kRuns, 3}),
                  lean::Tensor::from(x0));
    // simulate the drawn states and inputs again, and compare the runs
    const Trajectory again = sys.simulate({.initial_state = x0, .input = u, .t_final = 0.2},
                                          alg::LinearSimulate{alg::Exact{}});
    // bit for bit on lean, up to rounding on the other backends
    const double tol = oracle::pass() == "lean" ? 0.0 : 1e-12;
    test::check((*traj.x() - *again.x()).abs().max().item() <= tol,
                "linearSys: the runs of the drawn inputs");
}

/// The same for a damped pendulum with inputs, integrated with Runge-Kutta steps.
void aux_nonlinear(oracle::Random &rnd) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1] + u[0], -sin(x[0]) - 0.3 * x[1] + u[1]};
        },
        2, 2);
    const Zonotope X0 = rnd.zonotope(2, 3), U = rnd.zonotope(2, 3);
    // the runs from the drawn states and inputs are repeated
    Rng rng(24), draws(24);
    const Trajectory traj =
        sys.simulate_random({.initial_set = X0, .input_set = U, .t_final = 0.2}, kRuns, rng);
    const Tensor x0 = aux_points(X0, draws).gather(), u = aux_points(U, draws).gather();
    oracle::check("nonlinearSys start states", traj.initial_state().reshape({kRuns, 2}),
                  lean::Tensor::from(x0));
    // the drawn states and inputs, simulated again
    const Trajectory again = sys.simulate({.initial_state = x0, .input = u, .t_final = 0.2},
                                          alg::NonlinearSimulate{alg::RungeKutta4{}});
    const double tol = oracle::pass() == "lean" ? 0.0 : 1e-12;
    test::check((*traj.x() - *again.x()).abs().max().item() <= tol,
                "nonlinearSys: the runs of the drawn inputs");
}

void aux_hybrid() {
    // a hybrid automaton of two rooms
    const Zonotope X0(Tensor({20.5, 20.5}), Tensor({{0.05, 0.0}, {0.01, 0.05}}));
    const Zonotope U(Tensor({4.0}), Tensor({{0.05}, {0.02}}));
    HybridReachProblem problem{.initial_set = X0, .t_final = 0.1};
    problem.input_set = {U};
    Rng rng(22);
    const Trajectory traj = test::hybrid::room_heating().simulate_random(problem, kRuns, rng, 0.05);
    aux_runs("hybridAutomaton", traj, X0, U, 22);
}

void aux_parallel() {
    const Zonotope X0(Tensor({1.5, 2.0}), Tensor({{0.1, 0.0}, {0.02, 0.1}}));
    const Zonotope U(Tensor({0.1}), Tensor({{0.05}, {0.01}}));
    const ParallelReachProblem problem{
        .initial_set = X0, .start_locations = {0, 0}, .t_final = 0.1, .input_set = U};
    Rng rng(23);
    const Trajectory traj = test::thermostats().simulate_random(problem, kRuns, rng, 0.05);
    aux_runs("parallelHybridAutomaton", traj, X0, U, 23);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("zonotope.randPoint")) {
        return test::finish("lean simulate random");
    }
    oracle::run("zonotope.randPoint", [](oracle::Random &rnd) {
        aux_linear(rnd);
        aux_nonlinear(rnd);
        aux_hybrid();
        aux_parallel();
    });
    return test::finish("lean simulate random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
