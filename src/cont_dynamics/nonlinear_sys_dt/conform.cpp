// conform - reachset conformance synthesis of a discrete-time nonlinear system
//
// The system is linearized along the nominal run of every test case (from x0 + c(R0) under u +
// c(U)); the reachable outputs of the linearization are the zonotopes of its general output model,
// so the sets are found as for a linear system (priv_conform_white): the generators of R0 and U are
// scaled by the factors of least cost such that every measured output lies in its set. The
// disturbance W adds to the next state, the noise V to the output. The options, the outliers and
// the recursion are those of LinearSysDT::conform; on torch the cost carries the gradient of the
// optimal value.
//
// Raises Error::wrong_value if t_final < 0, an option is out of range, the test cases lack initial
// states or outputs, or their sampling time differs from dt; Error::dimension_mismatch if the sets
// or the test cases have other dimensions than the system.
//
// Syntax:
//           r = sys.conform(suite, problem);
//           r = sys.conform(suite, problem, alg);
//           r = sys.conform(test_suite, problem, custom);
//           r = sys.conform(test_suite, problem, name);
//           r = sys.conform(test_suite, problem, name, options);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states, m inputs and p outputs
//           suite - the test cases: inputs u, initial states x and measured outputs y
//           problem - the sets R0, U, W and V, of the dimensions n, m, n and p, whose shapes the
//             result takes; t_final is the time horizon, 0 for the whole suite
//           alg - the algorithm: alg::ConformWhite (default); optional
//           test_suite - a trajectory
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           r - the conformant sets, the cost, the scaling factors, the deviations of the new
//             centers and whether a solution exists
//
// See also: general_output_model, LinearSysDT::conform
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
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cont_dynamics/nonlinear_sys_dt/private/priv_general_output.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The general output model of every test case at the centers of the sets.
ConformModels aux_general_output_models(const NonlinearSysDT &self, const ConformSuite &s) {
    const int64_t M = s.x0.shape()[0];
    std::vector<Tensor> Cs, Ds, ys;
    for (int64_t i = 0; i < M; ++i) {
        std::optional<Tensor> u;
        if (s.U) {
            u = s.u.slice(0, i, i + 1).squeeze(0) + s.U->center();
        }
        const Tensor x0 = s.x0.slice(0, i, i + 1).squeeze(0) + s.X0.center();
        const GeneralOutputModel G = priv_general_output_linearized(self, x0, u, s.K, s.r, s.s);
        Cs.push_back(G.C);
        if (s.U) {
            Ds.push_back(G.D);
        }
        ys.push_back(G.y->squeeze(0));
    }
    return priv_conform_stack(Cs, Ds, ys);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::conform are wrong.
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

ConformResult NonlinearSysDT::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                      const alg::Conform &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, alg);
    }

    // 1. the backend of the data (a suite without outputs is refused below)
    const Tensor like = test_suite.y() ? *test_suite.y() : Tensor();
    // 2. the dimensions of the conformance problem
    const ConformDims dims{.n = dim(),
                           .p = output_dim(),
                           .m = input_dim(),
                           .r = dim(),
                           .s = output_dim(),
                           .time_step = time_step()};
    // 3. the test suite with its sets
    const ConformSuite s = priv_conform_suite(test_suite, problem, dims, like, "conform");
    // 4. the general output model of every test case
    const ConformModels models = aux_general_output_models(*this, s);
    // 5. the conformance result: the data, solved by the white-noise algorithm
    return priv_conform_models_result(problem, s, models, alg);
}


// An algorithm of one's own -----------------------------------------------------------------------

ConformResult NonlinearSysDT::conform(
    const Trajectory &test_suite, const ReachProblem<> &problem,
    const alg::Algorithm<ConformResult(const NonlinearSysDT &, const Trajectory &,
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
