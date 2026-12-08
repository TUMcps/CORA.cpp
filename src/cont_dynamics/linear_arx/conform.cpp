// conform - reachset conformance synthesis of a linear ARX model, as CORA's conform
//
// The outputs of a linear ARX model are linear in its first window and its inputs with the
// matrices of its GO model, so its reachable outputs are zonotopes and the sets are found as for a
// linear system (priv_conform_white): the generators of R0 (a set of windows) and of U are scaled
// by the factors of least cost, and their centers moved, such that every measured output lies in
// its set. The noise V enters as an input of the current output (CORA's augment_u_with_v). The
// options, outliers and recursion are those of LinearSysDT::conform; on torch the cost carries the
// gradient of the optimal value.
//
// Syntax:
//           r = sys.conform(suite, problem);
//           r = sys.conform(suite, problem, alg);
//
// Inputs:
//           suite - the test cases (u, outputs y; the first p outputs give the window)
//           problem - R0 (p q), U, V and t_final
//           alg - alg::ConformWhite
//
// Outputs:
//           r - the conformant sets, the cost, the scaling factors, the deviations, feasibility
//
// See also: isconform, compute_go
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <variant>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::conform are wrong.
void aux_check_inputs(const ReachProblem<> &problem, const alg::Conform &alg) {
    std::visit([](const auto &a) { a.validate(); }, alg);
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
                                                  input_dim(), time_step_, A_bar_, "conform");
    // 2. the data of the conformance problem
    const ConformData data = priv_arx_conform_data(*this, s);
    // 3. the white-noise algorithm
    const alg::ConformWhite &a = std::get<alg::ConformWhite>(alg);
    // 4. the conformance result
    return priv_conform_result(problem, s, data, priv_conform_program(data, a));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
