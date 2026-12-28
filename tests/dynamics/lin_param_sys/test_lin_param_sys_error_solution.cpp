// test_lin_param_sys_error_solution - what a set of inputs adds within a step
//
//   HAND       A = 0: the step size times the set; A = -1: (1 - e^-r) v is inside
//   STATED PROPERTY  for every matrix of the set and constant v in V, the integral lies in the set
//   ERROR      a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/errorSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kStep = 0.1;
const alg::LinParamStandard kAlg{.time_step = kStep, .taylor_terms = 6};

/// The set of the numbers c + g [-1, 1] as a matrix (1, 1).
Zonotope aux_scalar(double c, double g) {
    return Zonotope::matrix(Tensor({{c}}), Tensor({{g}}).expand_dims(0));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // A = 0: every input in [-2, 2] moves the state by at most 0.2
    const Zonotope V(vec({0.0}), Tensor({{2.0}}));
    const Interval S = LinParamSys(aux_scalar(0, 0)).error_solution(V, kAlg).interval();
    check(close(S.sup(), {0.2}) && close(S.inf(), {-0.2}), "A = 0: r V");
    // x' = a x + v with a in [-1.5, -0.5]
    Rng rng(4);
    for (const ParamType type : {ParamType::constant, ParamType::varying}) {
        const LinParamSys sys(aux_scalar(-1, 0.5), std::nullopt, std::nullopt, type);
        const Zonotope W(vec({1.0}), Tensor({{0.5}}));
        const Zonotope R = sys.error_solution(W, kAlg);
        for (int k = 0; k < 40; ++k) {
            const double a = -1 + 0.5 * rng.uniform(1, -1.0, 1.0)[0];
            const double v = 1 + 0.5 * rng.uniform(1, -1.0, 1.0)[0];
            // the integral of e^(a s) v over the step
            check(R.contains(vec({(std::exp(a * kStep) - 1) / a * v}), "exact", 1e-12),
                  "the integral is inside");
        }
        check(R.interval().sup().item() < 0.16, "it is not wide");
    }
    check(test::raises(
              [&] {
                  LinParamSys(aux_scalar(0, 0))
                      .error_solution(Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}})), kAlg);
              },
              Error::dimension_mismatch),
          "refused: another dimension");
    ChecksScope off(false);
    check(close(LinParamSys(aux_scalar(0, 0)).error_solution(V, kAlg).interval().sup(), {0.2}),
          "valid with checks off");
    return test::finish("lin_param_sys error_solution");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
