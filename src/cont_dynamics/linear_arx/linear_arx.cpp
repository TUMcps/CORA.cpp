// linear_arx - the constructor of LinearARX: the matrices checked against each other
//
// A_bar holds p square matrices of the outputs, B_bar the p + 1 matrices of the inputs with the
// rows of the outputs; the sampling time is positive. CORA takes cell arrays of matrices; here
// each is one tensor with the lag as the leading axis.
//
// Syntax:
//           LinearARX sys(A_bar, B_bar, dt);
//
// Inputs:
//           A_bar (p, q, q), B_bar (p + 1, q, m), time_step
//
// Outputs:
//           sys - the model
//
// See also: simulate, identify

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/linearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <string>
#include <utility>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::LinearARX are wrong.
void aux_check_inputs(const Tensor &A_bar_, const Tensor &B_bar_, double time_step_) {
    if (!(A_bar_.defined() && A_bar_.ndim() == 3 && A_bar_.shape()[0] >= 1 &&
          A_bar_.shape()[1] == A_bar_.shape()[2])) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("linearARX: A_bar must be (p, q, q) with p >= 1"));
    }
    // the input matrices: one more lag than the outputs, their rows
    if (!(B_bar_.defined() && B_bar_.ndim() == 3 && A_bar_.ndim() == 3 &&
          B_bar_.shape()[0] == A_bar_.shape()[0] + 1 && B_bar_.shape()[1] == A_bar_.shape()[1] &&
          B_bar_.shape()[2] >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("linearARX: B_bar must be (p + 1, q, m) with m >= 1"));
    }
    if (!(time_step_ > 0 && std::isfinite(time_step_))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("linearARX: the sampling time must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearARX::LinearARX(Tensor A_bar, Tensor B_bar, double time_step)
    : A_bar_(std::move(A_bar)), B_bar_(std::move(B_bar)), time_step_(time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_bar_, B_bar_, time_step_);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
