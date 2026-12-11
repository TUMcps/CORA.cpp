// linear_arx - the constructor of a linear ARX model
//
//           y(k) = sum_{i=1}^{p} A_i y(k-i) + sum_{i=0}^{p} B_i u(k-i)
//
// The model has the order p, q outputs and m inputs. Each matrix of a lag is one slice of the
// tensor, the lag being the leading axis. Raises Error::wrong_input_in_constructor if A_bar is not
// (p, q, q) with p >= 1, B_bar is not (p + 1, q, m) with m >= 1, or time_step is not positive and
// finite.
//
// Syntax:
//           LinearARX sys(A_bar, B_bar, time_step);
//
// Inputs:
//           A_bar - the output matrices A_1..A_p, one per lag (p, q, q)
//           B_bar - the input matrices B_0..B_p, one per lag (p + 1, q, m)
//           time_step - the sampling time, positive and finite
//
// Outputs:
//           sys - the model y(k) = sum_{i=1}^{p} A_i y(k-i) + sum_{i=0}^{p} B_i u(k-i)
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
#include "cora/cont_dynamics/dynamics.h"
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
void aux_check_inputs(const Tensor &A_bar_, const Tensor &B_bar_, double time_step) {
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
    if (!(time_step > 0 && std::isfinite(time_step))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("linearARX: the sampling time must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearARX::LinearARX(Tensor A_bar, Tensor B_bar, double time_step)
    : DiscDynamics("LinearARX", time_step), A_bar_(std::move(A_bar)), B_bar_(std::move(B_bar)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_bar_, B_bar_, time_step);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
