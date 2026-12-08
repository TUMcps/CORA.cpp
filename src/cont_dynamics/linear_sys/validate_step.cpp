// validate_step - the checks that the single-step operations of linear_sys share
//
// Nothing is returned; the function raises if an argument is invalid. The set X must lie in the
// state space of the system, the step size must be positive and the series needs at least one term.
// The message names the operation that called.
//
// Syntax:
//           sys.validate_step(op, X, time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system
//           op - the name of the calling operation, for the message
//           X - the set of the step, a zonotope
//           time_step - the step size, positive
//           taylor_terms - the order of the series, at least 1
//
// Outputs:
//           -
//
// Errors:
//           Error::dimension_mismatch - X is not of dimension n
//           Error::wrong_value - time_step <= 0 or taylor_terms < 1
//
// See also: validate, one_step, homogeneous_solution

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA validates through its options structs (validateOptions).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::validate_step are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &X, const char *op, double time_step,
                      int taylor_terms) {
    // the set lives in the state space, the step has a size and the series has terms
    if (!(X.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) +
                                                 ": the set must have the dimension " +
                                                 std::to_string(self.dim()) +
                                                 " of the states, got " + std::to_string(X.dim()));
    }
    if (!(time_step > 0 && taylor_terms >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string(op) + ": needs time_step > 0 and taylor_terms >= 1, got " +
                      std::to_string(time_step) + " and " + std::to_string(taylor_terms));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void LinearSys::validate_step(const char *op, const Zonotope &X, double time_step,
                              int taylor_terms) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, op, time_step, taylor_terms);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
