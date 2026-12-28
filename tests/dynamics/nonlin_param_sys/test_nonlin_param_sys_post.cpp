// test_nonlin_param_sys_post - the step after a step
//
//   HAND       init_reach and post give the sets of reach, value for value; the order is kept
//   ERROR      a set of parameters of another size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "param_systems.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinParamSys sys = test::quadratic();
    const Zonotope R0(vec({1.0}), Tensor({{0.1}}));
    const Interval P(vec({0.5}), vec({1.0}));
    const alg::ParamLinearization alg{.time_step = 0.05, .zonotope_order = 3};
    const ParamStep first = sys.init_reach(R0, std::nullopt, P, alg);
    const ParamStep second = sys.post(first, std::nullopt, P, alg);
    // the same steps in reach
    const ReachSet<> R = sys.reach({.initial_set = R0, .t_final = 0.1, .parameter_set = P}, alg);
    check(R.time_point[2].generators().data() == second.time_point.generators().data() &&
              R.time_interval[1].generators().data() == second.time_interval.generators().data(),
          "the second step of reach");
    check(second.time_point.nr_generators() <= 3, "the order is kept");
    check(test::raises([&] { sys.post(first, std::nullopt, P.cart_prod(P), alg); },
                       Error::dimension_mismatch),
          "refused: two parameters");
    // the same without the checks
    ChecksScope off(false);
    check(sys.post(first, std::nullopt, P, alg).time_point.dim() == 1, "valid with checks off");
    return test::finish("nonlin_param_sys post");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
