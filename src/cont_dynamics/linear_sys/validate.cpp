// validate - the checks of a reach problem against a linear system
//
// reach runs them once when it checks its input; an algorithm registered from Python runs the
// same, so a prototype gets the messages of the built-in algorithms.
//
// Syntax:
//           sys.validate(problem);
//
// Inputs:
//           problem - initial_set, input_set (none, or a zonotope of the columns of B), t_final
//
// Outputs:
//           -  (an Error if the problem does not fit the system)
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA checks params inside each reach (validateOptions).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::validate are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem) {
    // the fields the system uses
    reject_unused("reach", problem, Uses::nothing);
    // the initial set of the system's dimension and a positive, finite horizon
    if (!(problem.initial_set.has_value()))
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    if (!(problem.initial_set->dim() == self.dim()))
        CORA_FAIL(Error::dimension_mismatch, "reach: the initial set has the dimension " +
                                                 std::to_string(problem.initial_set->dim()) +
                                                 ", the system " + std::to_string(self.dim()));
    if (!(problem.t_final > 0 && problem.t_final < 1e300))
        CORA_FAIL(Error::wrong_value, "reach: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
}

/// Raises if the inputs of LinearSys::validate are wrong.
void aux_check_late(const std::optional<Tensor> &B, const Zonotope &U,
                    const std::shared_ptr<const SparseMatrix> &A_sparse, const Tensor &A,
                    const ReachProblem<> &problem) {
    if (!(B.has_value()))
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: an input_set needs B; use LinearSys(A, B)"));
    if (!(U.dim() == B->shape().back()))
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the input set needs the dimension " + std::to_string(B->shape().back()) +
                      " of the columns of B, got " + std::to_string(U.dim()));
    if (!((A_sparse || A.ndim() == 2) && problem.initial_set->center().ndim() == 1))
        CORA_FAIL(Error::not_supported,
                  std::string("reach: with an input set, one system and one initial set"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void LinearSys::validate(const ReachProblem<> &problem) const {
    // check inputs
    Validation checks;
    if (checks.on()) aux_check_inputs(*this, problem);

    if (!problem.input_set) return;
    // an input set: B, the dimension of its columns, and no batch
    const Zonotope &U = *problem.input_set;

    if (checks.on()) aux_check_late(B_, U, A_sparse_, A_, problem);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
