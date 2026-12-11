// conform - reachset conformance synthesis of a nonlinear ARX model
//
// The model is linearized along the nominal run of every test case (from its first p measured
// outputs plus the center of R0, under u + c(U)); the reachable outputs of the linearization are
// the zonotopes of its general output model (general_output_model), so the sets are found as for a
// linear system (priv_conform_white). The noise v(k) adds to the output y(k) like the linearization
// error l(k), so its matrices are E of the general output model, and the center of V moves the
// nominal outputs through E. The options, the outliers and the recursion are those of
// LinearSysDT::conform.
//
// Raises Error::wrong_value if t_final < 0 or an option is out of range.
//
// Syntax:
//           r = sys.conform(suite, problem);
//           r = sys.conform(suite, problem, alg);
//           r = sys.conform(test_suite, problem, custom);
//           r = sys.conform(test_suite, problem, name);
//           r = sys.conform(test_suite, problem, name, options);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           suite - the test cases: inputs u and measured outputs y; the first p outputs give the
//             window
//           problem - the sets R0, U and V, of the dimensions p q (the window), m and q, whose
//             shapes the result takes; t_final is the time horizon, 0 for the whole suite
//           alg - the algorithm: alg::ConformWhite (default); optional
//           test_suite - a trajectory
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           r - the conformant sets, the cost, the scaling factors, the deviations of the new
//             centers and whether a solution exists
//
// See also: general_output_model, LinearARX::conform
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
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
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

/// The general output model of every test case at the centers of the sets: D of u, then E of v.
ConformModels aux_general_output_models(const NonlinearARX &self, const ConformSuite &s) {
    const int64_t p = self.order(), q = self.output_dim(), m = self.input_dim();
    const int64_t M = s.x0.shape()[0];
    std::vector<Tensor> Cs, Ds, ys;
    for (int64_t i = 0; i < M; ++i) {
        const Tensor y0 = (s.x0.slice(0, i, i + 1).squeeze(0) + s.X0.center()).reshape(Shape{p, q});
        std::optional<Tensor> u;
        if (m > 0) {
            u = (s.u.slice(0, i, i + 1).squeeze(0) + s.U->center()).slice(1, 0, m);
        }
        const GeneralOutputModel G = self.general_output_model(s.K, y0, u);
        Cs.push_back(G.C);
        std::vector<Tensor> parts;
        if (m > 0) {
            parts.push_back(G.D);
        }
        if (s.s > 0) {
            parts.push_back(*G.E);
        }
        if (!parts.empty()) {
            Ds.push_back(Tensor::concat(parts, 3));
        }
        // the center of V moves the nominal outputs, to first order through E
        Tensor y = G.y->squeeze(0);
        if (s.s > 0) {
            const Tensor c_v = s.U->center().slice(0, m, m + q).reshape(Shape{q, 1});
            y = y + G.E->sum(1).matmul(c_v).squeeze(-1);
        }
        ys.push_back(y);
    }
    return priv_conform_stack(Cs, Ds, ys);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::conform are wrong.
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

ConformResult NonlinearARX::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    const alg::Conform &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, alg);
    }

    // 1. the sizes: order, outputs, inputs
    const int64_t p = order(), q = output_dim(), m = input_dim();
    // 2. the backend of the data (a suite without outputs is refused below)
    const Tensor like = test_suite.y() ? *test_suite.y() : Tensor();
    // 3. the test suite with the windows of outputs and inputs
    const ConformSuite s =
        priv_arx_conform_suite(test_suite, problem, p, q, m, time_step(), like, "conform");
    // 4. the general output model of every test case
    const ConformModels models = aux_general_output_models(*this, s);
    // 5. the conformance result: the data, solved by the white-noise algorithm
    return priv_conform_models_result(problem, s, models, alg);
}


// An algorithm of one's own -----------------------------------------------------------------------

ConformResult
NonlinearARX::conform(const Trajectory &test_suite, const ReachProblem<> &problem,
                      const alg::Algorithm<ConformResult(const NonlinearARX &, const Trajectory &,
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
