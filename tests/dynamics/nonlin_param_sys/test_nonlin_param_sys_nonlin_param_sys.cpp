// test_nonlin_param_sys_nonlin_param_sys - the constructors and the sizes
//
//   HAND       the sizes, the kind of the parameters, the output equation
//   ERROR      no parameter, an output equation of another size, no vector field without parameters

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/nonlinParamSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "param_systems.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinParamSys sys = test::decay();
    check(sys.dim() == 1 && sys.input_dim() == 1 && sys.param_dim() == 1 && sys.output_dim() == 1 &&
              sys.type() == ParamType::constant && !sys.has_output_equation(),
          "the sizes");
    check(sys.joint().input_dim() == 2, "the parameters are further inputs of joint");
    // an output equation y = (p x, x)
    const auto f = [](const test::Exprs &x, const test::Exprs &, const test::Exprs &p) {
        return test::Exprs{p[0] * x[0]};
    };
    const auto g = [](const test::Exprs &x, const test::Exprs &, const test::Exprs &p) {
        return test::Exprs{p[0] * x[0], x[0]};
    };
    const NonlinParamSys out(f, 1, 0, 1, g, 2, ParamType::varying);
    check(out.output_dim() == 2 && out.has_output_equation() && out.type() == ParamType::varying,
          "with an output equation");
    // errors
    check(test::raises([&] { NonlinParamSys(f, 1, 0, 0); }, Error::wrong_input_in_constructor) &&
              test::raises([&] { NonlinParamSys(f, 1, 0, 1, g, 3); },
                           Error::wrong_input_in_constructor) &&
              test::raises([&] { sys.dynamics(Tensor({{1.0}}), Tensor({{1.0}})); },
                           Error::not_supported),
          "refused: no parameter, a wrong output, one vector field");
    return test::finish("nonlin_param_sys");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
