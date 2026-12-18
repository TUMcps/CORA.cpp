// test_suite - random test suites of a discrete-time system for conformance
//
// create_test_suite draws n_m test cases of n_k time points: each has a nominal input curve (one
// per input: "rand", "randn", "bezier", "sigmoid" or "sin_wave", with random parameters from
// curve_set) and a nominal initial state (a point of state_set, else 0); its n_s realizations add
// a point of R0 to the initial state and a point of U to the input of every step (extreme points
// with probability p_extr) and record the outputs of the system. The suite is what conform and
// isconform take.
//
// Syntax:
//           Trajectory suite = create_test_suite(sys, problem, n_k, n_m, n_s, options, rng);
//           Trajectory suite = create_test_suite(sys, problem, n_k, n_m, n_s);
//
// Options:
//           p_extr - the probability of an extreme point of R0 and of U; in [0, 1]; default: 0
//           input_curve - the curve of each input (one name for all); default: {"randn"}
//           curve_set - the box of the parameters (u_min, u_max, the fraction of nonzero steps,
//             the start, A1, A2) of the curves; default: [-10, -1] x [1, 10] x 1 x 0 x [0, 2]^2
//           state_set - the set of the nominal initial states; default: none, the origin
//
// See also: linear_sys_dt.h, nonlinear_sys_dt.h, conformance.h
//
// References: none (random test cases, as the conformance papers use them)

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Zeqi Li
// CORA: contDynamics/@contDynamics/createTestSuite.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options.h"
#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics {
/// The options of create_test_suite.
struct TestSuiteOptions {
    double p_extr = 0; ///< the probability of an extreme point of R0 and of U
    /// The curve of each input, "rand", "randn", "bezier", "sigmoid" or "sin_wave"; one for all.
    std::vector<std::string> input_curve = {"randn"};
    /// The box of the parameters of the curves; none: the default box.
    std::optional<sets::Interval> curve_set = std::nullopt;
    /// The set of the nominal initial states; none: the origin.
    std::optional<sets::Set> state_set = std::nullopt;

    /// The name of the options in the messages.
    static constexpr const char *type = "TestSuiteOptions";
    /// How a call writes the options, as the examples of the messages show it.
    static constexpr const char *call = "TestSuiteOptions";

    /// The fields of the options that have limits, for the checks.
    static constexpr auto fields() {
        return std::make_tuple(field(
            "p_extr", &TestSuiteOptions::p_extr,
            alg::options::range(0, 1).but(
                {.doc = "the probability of an extreme point of R0 and U", .example = "0.5"})));
    }
};

/// n_m random test cases of n_k time points with n_s realizations each, of a discrete-time system
/// under the sets R0 and U of problem; the draws come from rng.
Trajectory create_test_suite(const DiscDynamics &sys, const ReachProblem<> &problem, int64_t n_k,
                             int64_t n_m, int64_t n_s, const TestSuiteOptions &options, Rng &rng);

/// The same with the default options and a fresh Rng(kSeed).
Trajectory create_test_suite(const DiscDynamics &sys, const ReachProblem<> &problem, int64_t n_k,
                             int64_t n_m, int64_t n_s);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
