// test_nonlin_param_sys_nonlinear_sys - the parameters as states or inputs
//
//   HAND       constant p: (x, p)' = (-p x + u, 0); varying p: x' = -p x + u with the inputs (u, p)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no such conversion

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/settings.h"
#include "param_systems.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinearSys states = test::decay().nonlinear_sys();
    check(states.dim() == 2 && states.input_dim() == 1 &&
              close(states.dynamics(vec({3.0, 2.0}), vec({1.0})), {-5.0, 0.0}),
          "constant parameters are states");
    const NonlinearSys inputs = test::decay(ParamType::varying).nonlinear_sys();
    check(inputs.dim() == 1 && inputs.input_dim() == 2 &&
              close(inputs.dynamics(vec({3.0}), vec({1.0, 2.0})), {-5.0}),
          "varying parameters are inputs");
    // the same without the checks
    ChecksScope off(false);
    check(test::decay().nonlinear_sys().dim() == 2, "valid with checks off");
    return test::finish("nonlin_param_sys nonlinear_sys");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
