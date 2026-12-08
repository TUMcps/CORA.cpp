// validate - the checks of a reach problem against a linear system
//
// Nothing is returned; the function raises if the problem does not fit. The problem needs an
// initial set of dimension n and a positive, finite t_final. An input set needs the system to have
// B, a zonotope of the dimension of the columns of B, and one system with one initial set. reach
// runs these checks once on entry; an algorithm registered from Python runs the same, so a
// prototype raises the messages of the built-in algorithms.
//
// Syntax:
//           sys.validate(problem);
//
// Inputs:
//           sys - a linear system
//           problem - the reach problem: initial_set, input_set (none, or a zonotope), t_final
//
// Outputs:
//           -
//
// Errors:
//           Error::wrong_value - no initial set, t_final not positive and finite, or an input set
//             but no B
//           Error::dimension_mismatch - the initial set or the input set has the wrong dimension
//           Error::not_supported - an input set with a batch of systems or of initial sets, or a
//             field of
//             the problem that a linear system does not use
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   03-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA checks params inside each reach (validateOptions).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::validate are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem) {
    // the fields the system uses
    reject_unused("reach", problem, Uses::nothing);
    // the initial set of the system's dimension and a positive, finite horizon
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    }
    if (!(problem.initial_set->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "reach: the initial set has the dimension " +
                                                 std::to_string(problem.initial_set->dim()) +
                                                 ", the system " + std::to_string(self.dim()));
    }
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "reach: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
    // an input set: B, the dimension of its columns, and no batch
    if (!problem.input_set) {
        return;
    }
    const Zonotope &U = *problem.input_set;
    if (!(self.B().has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: an input_set needs B; use LinearSys(A, B)"));
    }
    if (!(U.dim() == self.B()->shape().back())) {
        CORA_FAIL(Error::dimension_mismatch, "reach: the input set needs the dimension " +
                                                 std::to_string(self.B()->shape().back()) +
                                                 " of the columns of B, got " +
                                                 std::to_string(U.dim()));
    }
    if (!((self.A_sparse() || self.A().ndim() == 2) && problem.initial_set->center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("reach: with an input set, one system and one initial set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void LinearSys::validate(const ReachProblem<> &problem) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
