// test_linear_sys_dt_conf_synth_dyn - conformance synthesis of R0, W and V by the facets
//
// CORA's confSynth_dyn is the "white" program with the facet constraints: the generators of R0,
// W and V are scaled and their centers moved so that every deviation of the measurements from the
// nominal outputs (unifyTrajectories) lies in the halfspaces of the reachable output sets
// (reachableHalfspaces). The synthesized sets make the suite conform under both checks of
// isconform; shrunk by 10% they do not (the optimum touches a measurement); the generator
// constraints reach the same optimum; an impossible bound (no scaling, no moved center) has no
// solution.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@linearSysDT/confSynth_dyn.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_conform_unifyTrajectories.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_conform_reachableHalfspaces.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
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

/// A system of confSynth_dyn: the disturbance enters every state, the noise every output.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.1}, {-0.1, 0.9}}), Tensor({{0.0}, {0.1}}),
                       test::vec({0.0, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{0.0}}),
                       test::vec({0.0}), Tensor::eye(2), Tensor({{1.0}}), 0.1);
}

/// The true sets R0, W and V, without an input set.
ReachProblem<> aux_true_sets() {
    ReachProblem<> P;
    P.initial_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    P.disturbance_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.01}}));
    P.noise_set = Zonotope(test::vec({0.0}), Tensor({{0.01}}));
    return P;
}

/// The sets to scale: the same generators shrunk to a tenth.
ReachProblem<> aux_estimate() {
    ReachProblem<> P = aux_true_sets();
    P.initial_set = Zonotope(P.initial_set->center(), P.initial_set->generators() * 0.1);
    P.disturbance_set =
        Zonotope(P.disturbance_set->center(), P.disturbance_set->generators() * 0.1);
    P.noise_set = Zonotope(P.noise_set->center(), P.noise_set->generators() * 0.1);
    return P;
}

/// M test cases of S realizations of K points from the true sets, nominal initial states zero.
Trajectory aux_suite(Rng &rng, int64_t M, int64_t S, int64_t K) {
    const LinearSysDT sys = aux_system();
    const ReachProblem<> P = aux_true_sets();
    const Tensor u =
        Zonotope(test::vec({0.0}), Tensor({{1.0}})).rand_point(M * K, rng).reshape(Shape{M, K, 1});
    const Tensor x0 = Tensor::zeros(Shape{M, 2});
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        // one realization: a point of every set
        const Trajectory T = sys.simulate(
            x0 + P.initial_set->rand_point(M, rng), double(K - 1) * 0.1, u,
            P.disturbance_set->rand_point(M * (K - 1), rng).reshape(Shape{M, K - 1, 2}),
            P.noise_set->rand_point(M * K, rng).reshape(Shape{M, K, 1}));
        ys.push_back(T.y()->squeeze(1));
    }
    return Trajectory(u, x0.reshape(Shape{M, 1, 1, 2}), Tensor::stack(ys, 1), {}, 0.1);
}

/// The sets with their generators scaled by f about their centers.
ReachProblem<> aux_scaled(const ReachProblem<> &P, double f) {
    ReachProblem<> Q = P;
    Q.initial_set = Zonotope(P.initial_set->center(), P.initial_set->generators() * f);
    Q.disturbance_set = Zonotope(P.disturbance_set->center(), P.disturbance_set->generators() * f);
    Q.noise_set = Zonotope(P.noise_set->center(), P.noise_set->generators() * f);
    return Q;
}

/// The synthesized sets conform, and are tight.
void synthesis(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(21);
    const Trajectory suite = aux_suite(rng, 4, 3, 6);
    // the estimate does not conform; the synthesized sets do, under both checks
    check(!sys.isconform(suite, aux_estimate(), 1e-9).conform, b + ": the estimate does not");
    const ConformResult r =
        sys.conform(suite, aux_estimate(), alg::ConformWhite{.constraints = "half"});
    check(r.feasible, b + ": a solution");
    check(sys.isconform(suite, r.sets, 1e-7).conform, b + ": dyn: conform");
    check(sys.isconform(suite, r.sets, alg::IsconformBruteForce{}, 1e-7).conform,
          b + ": brute force: conform");
    // the optimum touches a measurement: shrunk by 10% the sets do not conform
    check(!sys.isconform(suite, aux_scaled(r.sets, 0.9), 1e-9).conform, b + ": tight");
    // the generator constraints, exact as well, reach the same optimum
    const ConformResult g =
        sys.conform(suite, aux_estimate(), alg::ConformWhite{.constraints = "gen"});
    check(g.feasible && sys.isconform(suite, g.sets, 1e-7).conform, b + ": gen: conform");
    check(std::abs(g.cost.item() - r.cost.item()) <= 1e-6 * r.cost.item(),
          b + ": the same optimum");
}

/// Neither scaling nor moved centers: no solution.
void impossible(const std::string &b) {
    const LinearSysDT sys = aux_system();
    Rng rng(22);
    const Trajectory suite = aux_suite(rng, 3, 2, 5);
    const ConformResult r =
        sys.conform(suite, aux_estimate(),
                    alg::ConformWhite{.constraints = "half", .a_min = 0, .a_max = 1, .cp_lim = 0});
    check(!r.feasible, b + ": no solution within the bounds");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        synthesis(b);
        impossible(b);
        // while the programs are checked the sets are proved to hold the data
        const LinProgCheckScope checked("on");
        synthesis(b + ", checked");
    });
    return test::finish("linearSysDT confSynth_dyn");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
