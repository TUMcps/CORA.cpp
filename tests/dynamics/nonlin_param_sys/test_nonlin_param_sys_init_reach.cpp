// test_nonlin_param_sys_init_reach - the first step by the linearization over the parameters
//
//   HAND       x' = p, p in [1, 2]: after 0.1 the state is in [0, 0.2] from [-0.1, 0]
//   ERROR      no step size, a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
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
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const NonlinParamSys sys([](const test::Exprs &, const test::Exprs &,
                                const test::Exprs &p) { return test::Exprs{p[0]}; },
                             1, 0, 1);
    const Zonotope R0(vec({-0.05}), Tensor({{0.05}}));
    const Interval P(vec({1.0}), vec({2.0}));
    const ParamStep S = sys.init_reach(R0, std::nullopt, P, {.time_step = 0.1});
    check(close(S.time_point.interval().inf(), {0.0}) &&
              close(S.time_point.interval().sup(), {0.2}),
          "by hand");
    // over the step: from the initial set to the end
    check(S.time_interval.interval().inf().item() <= -0.1 + 1e-12 &&
              S.time_interval.interval().sup().item() >= 0.2 - 1e-12 && close(S.error, {0.0}),
          "over the step: from the initial set to the end; a linear system has no error");
    check(test::raises([&] { sys.init_reach(R0, std::nullopt, P, {}); }, Error::wrong_value) &&
              test::raises(
                  [&] { sys.init_reach(R0.cart_prod(R0), std::nullopt, P, {.time_step = 0.1}); },
                  Error::dimension_mismatch),
          "refused: no step size, another dimension");
    ChecksScope off(false);
    check(close(sys.init_reach(R0, std::nullopt, P, {.time_step = 0.1}).time_point.interval().sup(),
                {0.2}),
          "valid with checks off");
    return test::finish("nonlin_param_sys init_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
