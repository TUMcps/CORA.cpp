// conform - the uncertain sets of a discrete-time linear system made conformant to a test suite
//
// Finds the sets R0, U, W and V of the least cost whose reachable outputs hold every measured
// output of the test suite (white box: the system is known, the sets are scaled and moved). The
// sets of the problem give the shape: their generators are scaled, their centers moved. The
// algorithm is one linear program (priv_conform_white), a quadratic one for the "frob" cost, or
// several for outliers and the recursion (priv_conform_strategies). The cost carries the gradient
// of the optimal cost on torch, so the matrices of the system can be fit by gradient descent
// through it (docs/conformance.md). Raises Error::wrong_value if t_final < 0, an option is invalid,
// or the suite has no outputs or no states; Error::dimension_mismatch if a set or the suite does
// not fit the system.
//
// Syntax:
//           ConformResult r = sys.conform(suite, problem);
//           ConformResult r = sys.conform(suite, problem, alg);
//           ConformResult r = sys.conform(test_suite, problem, custom);
//           ConformResult r = sys.conform(test_suite, problem, name);
//           ConformResult r = sys.conform(test_suite, problem, name, options);
//
// Inputs:
//           sys - a linear discrete-time system
//           suite - the test cases with inputs u, initial states x and outputs y
//           problem - the sets to scale: initial_set R0 (required), input_set U, disturbance_set W,
//             noise_set V, and t_final (0: the whole suite)
//           alg - alg::ConformWhite with its options (constraints, cost, task, bounds, outliers,
//             recursion); optional, default: alg::ConformWhite{}
//           test_suite - a trajectory
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           r.sets - the conformant sets as a problem that reach takes
//           r.cost - the cost of the solution
//           r.scaling - the scaling factors of the sets
//           r.deviations - the deviations y - y_nom of the new centers (M, S, K, p)
//           r.feasible - whether a solution exists
//           r.outliers - the test cases left outside
//
// See also: isconform, general_output_model
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
//        verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::conform are wrong.
template <class Alg>
void aux_check_inputs(const ReachProblem<> &problem, const Alg &alg) {
    validate_options(alg);
    if (!(problem.t_final >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be >= 0 (0: the whole suite)"));
    }
}


// The Proof ---------------------------------------------------------------------------------------

/// Whether the test case m is left outside.
bool aux_is_outlier(const ConformResult &r, int64_t m) {
    return std::find(r.outliers.begin(), r.outliers.end(), m) != r.outliers.end();
}

/// While the programs are checked, the measurements of the test cases that are not left outside are
/// proved to conform with the sets, up to 1e-7 or that share of the largest output.
ConformResult aux_checked(const LinearSysDT &sys, const Trajectory &suite, ConformResult r) {
    if (!linprog_checked() || !r.feasible) {
        return r;
    }
    double size = 1.0;
    for (const double y : suite.y()->data()) {
        size = std::isfinite(y) ? std::max(size, std::abs(y)) : size;
    }
    const Tensor inside = sys.isconform(suite, r.sets, 10.0 * sets::kPointsProved * size).inside;
    const std::vector<double> flags = inside.data();
    const std::size_t cases = std::size_t(inside.size(0)), each = flags.size() / cases;
    for (std::size_t k = 0; k < flags.size(); ++k) {
        if (flags[k] == 0.0 && !aux_is_outlier(r, int64_t(k / each))) {
            CORA_FAIL(Error::solver_issue, "the sets are not proved to hold every measurement");
        }
    }
    return r;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformResult LinearSysDT::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                   const alg::Conform &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, alg);
    }
    // 1. the setup of the conformance problem
    const ConformSetup setup = priv_conform_setup(*this, test_suite, problem);
    // 2. its data
    const ConformData data = priv_conform_data(setup);
    // 3. the algorithm decides
    return std::visit(
        [&](const auto &a) -> ConformResult {
            using A = std::decay_t<decltype(a)>;
            if constexpr (std::is_same_v<A, alg::ConformWhite>) {
                return aux_checked(
                    *this, test_suite,
                    priv_conform_result(problem, setup, data, priv_conform_program(data, a)));
            } else {
                CORA_FAIL(Error::wrong_value, "the algorithm is not one of conform");
            }
        },
        alg);
}


// An algorithm of one's own -----------------------------------------------------------------------

ConformResult
LinearSysDT::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                     const alg::Algorithm<ConformResult(const LinearSysDT &, const Trajectory &,
                                                        const ReachProblem<> &)> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, alg);
    }

    // 1. the conformance result, computed by the algorithm of the user
    return alg.run(*this, test_suite, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
