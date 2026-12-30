// test_lean_checks_conform - test suites and conformance of an ARX model
//
// The reachable sets of an ARX model are compared with CORALean bit for bit
// (contDynamics/linearARX/reach). Whether a measured output lies in one of them is decided by the
// oracle, exactly up to the tolerance: of the outputs of create_test_suite, of the flags of
// isconform and of the sets that conform returns (global.checkGuardCut without a hyperplane, a = 0,
// on the one point).

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/createTestSuite.m [one-sided]
// ORACLE: contDynamics/@contDynamics/isconform.m [one-sided]
// ORACLE: contDynamics/@contDynamics/conform.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/test_suite.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kSteps = 6;
constexpr double kStep = 0.1;

/// Whether the point y lies within the tolerance of the zonotope.
bool aux_holds_point(const Zonotope &R, const std::vector<double> &y) {
    const auto p = int64_t(y.size());
    Json point = Json::object().set("c", vec(y)).set("G", Json::array());
    return verdict("global.checkGuardCut", request(p)
                                               .set("a", vec(std::vector<double>(y.size(), 0.0)))
                                               .set("d", num(0.0))
                                               .set("c", vec(R.center()))
                                               .set("G", rows(R.generators()))
                                               .set("sets", Json::array().push(std::move(point))));
}

/// An ARX model of order 2 with 2 outputs and 1 input.
LinearARX aux_model() {
    return LinearARX(
        Tensor::from_data({0.5, 0.125, 0.0, 0.25, -0.25, 0.0, 0.125, -0.125}, {2, 2, 2}),
        Tensor::from_data({1.0, 0.0, 0.5, 0.25, 0.0, 0.5}, {3, 2, 1}), kStep);
}

/// The reachable sets of the test case m of the suite under the sets of `problem`: the start set
/// around the first two measured outputs, the inputs around the nominal ones u (K, 1).
ReachSet<> aux_reach(const LinearARX &sys, const Tensor &u, ReachProblem<> problem,
                     const Tensor &window) {
    problem.initial_set =
        Zonotope(window + problem.initial_set->center(), problem.initial_set->generators());
    problem.t_final = double(kSteps - 1) * kStep;
    problem.input = u;
    return sys.reach(problem);
}

/// The outputs of a suite lie in the reachable sets of their test case.
void aux_suites(oracle::Random &) {
    const LinearARX sys = aux_model();
    for (const bool uncertain : {false, true}) {
        ReachProblem<> P;
        const double r = uncertain ? 0.125 : 0.0;
        P.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4) * r);
        P.input_set = Zonotope(Tensor::zeros({1}), Tensor({{r}}));
        Rng rng(4);
        const TestSuiteOptions options{.p_extr = 0.5};
        const Trajectory suite = create_test_suite(sys, P, kSteps, 2, 3, options, rng);
        const std::vector<double> y = suite.y()->data();
        for (int64_t m = 0; m < 2; ++m) {
            // the sets of the nominal input of the case, from the zero start
            const Tensor u = suite.u()->slice(0, m, m + 1).reshape({kSteps, 1});
            const ReachSet<> R = aux_reach(sys, u, P, Tensor::zeros({4}));
            for (int64_t s = 0; s < 3; ++s) {
                for (int64_t k = 0; k < kSteps; ++k) {
                    const std::size_t at = std::size_t(((m * 3 + s) * kSteps + k) * 2);
                    const std::vector<double> out{y[at], y[at + 1]};
                    const Zonotope &Z = R.time_point[std::size_t(k)];
                    const std::string what =
                        "suite, case " + std::to_string(m) + ", time " + std::to_string(k);
                    test::check(aux_holds_point(Z, out), what + ": the output is in the set");
                    test::check(!aux_holds_point(Z, {out[0] + 10, out[1]}),
                                what + ": a moved output is not");
                }
            }
        }
    }
}

/// The flags of isconform for the sets of conform are the answers of the oracle on the reachable
/// sets, for those sets and for smaller ones.
void aux_conformance(oracle::Random &rnd) {
    const LinearARX sys = aux_model();
    const Tensor u = rnd.matrix(kSteps, 1).reshape({1, kSteps, 1});
    const Tensor y = rnd.matrix(3 * kSteps, 2).reshape({1, 3, kSteps, 2});
    // one start window for the realizations
    const Tensor head = y.slice(1, 0, 1).slice(2, 0, 2).broadcast_to({1, 3, 2, 2});
    const Trajectory suite(u, std::nullopt, Tensor::concat({head, y.slice(2, 2, kSteps)}, 2), {},
                           kStep);
    ReachProblem<> estimate;
    estimate.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    estimate.input_set = Zonotope(Tensor::zeros({1}), Tensor::ones({1, 1}));
    const ConformResult r = sys.conform(suite, estimate, alg::ConformWhite{.constraints = "gen"});
    test::check(r.feasible, "conform: a solution");
    // the sets of conform and smaller ones: each flag of isconform against the oracle
    const std::vector<double> measured = suite.y()->data();
    const Tensor window = head.slice(1, 0, 1).reshape({4});
    int64_t outside = 0;
    for (const double shrink : {1.0, 0.5}) {
        ReachProblem<> P = r.sets;
        for (std::optional<Zonotope> *Z : {&P.initial_set, &P.input_set}) {
            *Z = Zonotope((*Z)->center(), (*Z)->generators() * shrink);
        }
        const std::vector<double> flags = sys.isconform(suite, P, kTol).inside.data();
        const ReachSet<> R = aux_reach(sys, u.reshape({kSteps, 1}), P, window);
        test::check(flags.size() == std::size_t(3 * kSteps), "a flag per sample and time");
        for (std::size_t i = 0; i < flags.size() && i < std::size_t(3 * kSteps); ++i) {
            const Zonotope &Z = R.time_point[i % std::size_t(kSteps)];
            const bool in = aux_holds_point(Z, {measured[2 * i], measured[2 * i + 1]});
            const std::string what = "sample " + std::to_string(i);
            test::check(in == (flags[i] != 0.0), what + ": the flag of isconform");
            test::check(shrink < 1.0 || in, what + ": held by the sets of conform");
            outside += in ? 0 : 1;
        }
    }
    test::check(outside > 0, "smaller sets leave samples out");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkGuardCut")) {
        return test::finish("lean checks of conformance");
    }
    oracle::run("global.checkGuardCut", aux_suites);
    oracle::run("global.checkGuardCut", aux_conformance);
    return test::finish("lean checks of conformance");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
