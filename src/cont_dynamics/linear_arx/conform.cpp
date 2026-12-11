// conform - the sets of a linear ARX model made conformant to a test suite
//
// The outputs of the model are linear in its first window of p outputs and its inputs, with the
// matrices of its general output model, so the reachable outputs are zonotopes and the sets are
// found as for a linear discrete-time system (priv_conform_white): the generators of R0 (a set of
// windows) and of U are scaled by the factors of least cost and their centers moved so that every
// measured output lies in its set. The noise V enters as an input of the current output. The
// options, the outliers and the recursion are those of LinearSysDT::conform; on torch the cost
// carries the gradient of the optimal value. Raises Error::wrong_value if t_final < 0, an option is
// invalid, or the suite has fewer than p outputs; Error::not_supported if the problem has a
// disturbance set.
//
// Syntax:
//           ConformResult r = sys.conform(suite, problem);
//           ConformResult r = sys.conform(suite, problem, alg);
//           ConformResult r = sys.conform(test_suite, problem, custom);
//           ConformResult r = sys.conform(test_suite, problem, name);
//           ConformResult r = sys.conform(test_suite, problem, name, options);
//
// Inputs:
//           sys - a linear ARX model
//           suite - the test cases with inputs u and outputs y; the first p outputs give the window
//           problem - the sets to scale: initial_set R0, the window of dimension p q, input_set U,
//             noise_set V, and t_final (0: the whole suite)
//           alg - alg::ConformWhite with its options; optional, default: alg::ConformWhite{}
//           test_suite - a trajectory
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           r.sets - the conformant sets as a problem that reach takes
//           r.cost - the cost of the solution
//           r.scaling - the scaling factors of the sets
//           r.deviations - the deviations y - y_nom of the new centers (M, S, K, q)
//           r.feasible - whether a solution exists
//           r.outliers - the test cases left outside
//
// See also: isconform, general_output_model
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/conform.h"
#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/conform_white.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::conform are wrong.
template <class Alg>
void aux_check_inputs(const ReachProblem<> &problem, const Alg &alg) {
    validate_options(alg);
    if (!(problem.t_final >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("conform: t_final must be >= 0 (0: the whole suite)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformResult LinearARX::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                 const alg::Conform &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, alg);
    }

    // 1. the test suite with the windows of outputs and inputs
    const ConformSuite s = priv_arx_conform_suite(test_suite, problem, order(), output_dim(),
                                                  input_dim(), time_step(), A_bar_, "conform");
    // 2. the data of the conformance problem
    const ConformData data = priv_arx_conform_data(*this, s);
    // 3. the white-noise algorithm
    const alg::ConformWhite &a = std::get<alg::ConformWhite>(alg);
    // 4. the conformance result
    return priv_conform_result(problem, s, data, priv_conform_program(data, a));
}


// An algorithm of one's own -----------------------------------------------------------------------

ConformResult
LinearARX::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                   const alg::Algorithm<ConformResult(const LinearARX &, const Trajectory &,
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
