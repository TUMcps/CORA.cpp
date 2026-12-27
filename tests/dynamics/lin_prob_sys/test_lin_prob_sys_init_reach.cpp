// test_lin_prob_sys_init_reach - the first step of the laws
//
//   HAND       the mean and the variance at the end of the step of x' = -x + u + w; over the step
//   the
//              confidence set holds those of both ends
//   ERROR      no step size, a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/initReach.m
// CORA: contDynamics/@linProbSys/private/priv_pexpm.m
// CORA: contDynamics/@linProbSys/private/priv_tie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = -x + u + w and the laws N(m, 0.04), m in [0.9, 1.1].
LinProbSys aux_system() { return LinProbSys(Tensor({{-1.0}}), Tensor({{1.0}})); }

ProbZonotope aux_laws() {
    return ProbZonotope(Zonotope(vec({1.0}), Tensor({{0.1}})), Tensor({{0.2}}), 3);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const Zonotope inputs(vec({0.5}), Tensor({{0.1}}));
    const ProbStep S = aux_system().init_reach(aux_laws(), inputs, {.time_step = 0.5});
    const double f = std::exp(-0.5);
    check(close(S.time_point.sigma().item(), f * f * 0.04 + (1 - f * f) / 2, 1e-12), "variance");
    // the means for constant inputs, enlarged for those that change within the step
    const Interval means = S.time_point.mean().interval();
    const double low = f * 0.9 + (1 - f) * 0.4, high = f * 1.1 + (1 - f) * 0.6;
    check(means.sup().item() >= high && means.sup().item() <= high + 0.03 &&
              means.inf().item() <= low && means.inf().item() >= low - 0.03,
          "the means");
    // the confidence sets of both ends of the step
    const double top = S.time_interval.interval().sup().item();
    check(top >= 1.1 + 3 * 0.2 && top >= S.time_point.interval().sup().item(), "over the step");
    // the input 0 without an input set
    check(close(aux_system()
                    .init_reach(aux_laws(), std::nullopt, {.time_step = 0.5})
                    .time_point.center(),
                {f}, 1e-9),
          "without an input set");
    check(test::raises([&] { aux_system().init_reach(aux_laws(), inputs, {}); },
                       Error::wrong_value) &&
              test::raises(
                  [&] {
                      aux_system().init_reach(aux_laws(),
                                              Zonotope(vec({0.0, 0.0}), Tensor({{0.1, 0.1}})),
                                              {.time_step = 0.5});
                  },
                  Error::dimension_mismatch),
          "refused: no step size, two inputs");
    ChecksScope off(false);
    check(aux_system().init_reach(aux_laws(), inputs, {.time_step = 0.5}).time_point.dim() == 1,
          "valid with checks off");
    return test::finish("lin_prob_sys init_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
