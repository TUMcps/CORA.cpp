// isconform - reachset conformance checking of a linear ARX model, as CORA's isconform
//
// Whether every measured output of the test suite lies in its reachable output set: the zonotope
// of the GO model from R0 (a set of windows) and U, with the noise V entering the current output,
// around the nominal output from the window of the first p measured outputs. Measurements that are
// NaN count as inside.
//
// Syntax:
//           c = sys.isconform(suite, problem);
//           c = sys.isconform(suite, problem, tol);
//
// Inputs:
//           suite - the test cases (u, outputs y)
//           problem - R0 (p q), U, V and t_final
//           tol - the tolerance of the containment
//
// Outputs:
//           c - whether all lie inside, the flags (M, S, K) and the deviations
//
// See also: conform
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/isconform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::isconform are wrong.
void aux_check_inputs(const ReachProblem<> &problem) {
    if (!(!std::isinf(problem.t_final)))
        CORA_FAIL(Error::not_supported,
                  std::string("isconform: the infinite horizon needs states (LinearSysDT)"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck LinearARX::isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                  Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(problem);

    const ConformSuite s = priv_arx_conform_suite(test_suite, problem, order(), output_dim(),
                                                  input_dim(), time_step_, A_bar_, "isconform");
    const ConformData data = priv_arx_conform_data(*this, s);
    ConformCheck c;
    c.inside = priv_conform_inside(data, tol);
    c.deviations = data.deviations;
    c.conform = c.inside.min().item() > 0;
    return c;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
