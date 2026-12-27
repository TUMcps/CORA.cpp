// test_nonlin_param_sys_display - the text of the system
//
//   HAND       the sizes, the equation in x, u and p, the kind of the parameters

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/display.m
// CORA: contDynamics/@nonlinParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "param_systems.h"
#include "testing.h"

#include <string>

using namespace cora::dynamics;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::string s = test::decay().display();
    const auto has = [&s](const char *part) { return s.find(part) != std::string::npos; };
    check(has("NonlinParamSys") && has("1 parameter") && has("x1'") && has("p1") && has("u1") &&
              has("constant"),
          "the block names its parts");
    check(test::raises([] { test::decay().at(cora::Tensor({1.0, 2.0})); },
                       cora::Error::dimension_mismatch),
          "a wrong number of parameters is refused");
    check(test::decay(ParamType::varying).display().find("varying") != std::string::npos,
          "varying parameters");
    // the same without the checks
    cora::ChecksScope off(false);
    check(!test::decay().display().empty(), "valid with checks off");
    return test::finish("nonlin_param_sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
