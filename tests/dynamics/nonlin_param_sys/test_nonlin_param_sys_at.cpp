// test_nonlin_param_sys_at - the nonlinear system at given parameters
//
//   HAND       x' = -2 x + u at x = 3, u = 1 is -5
//   ERROR      a wrong number of parameters, one that is not finite

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "param_systems.h"
#include "testing.h"

#include <limits>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinParamSys sys = test::decay();
    check(close(sys.at(vec({2.0})).dynamics(vec({3.0}), vec({1.0})), {-5.0}), "by hand");
    check(test::raises([&] { sys.at(vec({1.0, 2.0})); }, Error::dimension_mismatch) &&
              test::raises([&] { sys.at(vec({std::numeric_limits<double>::infinity()})); },
                           Error::wrong_value),
          "refused: two parameters, an infinite one");
    ChecksScope off(false);
    check(sys.at(vec({2.0})).input_dim() == 1, "valid with checks off");
    return test::finish("nonlin_param_sys at");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
