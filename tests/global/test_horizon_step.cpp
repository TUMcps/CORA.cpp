// test_horizon_step - the step size whose steps reach the time horizon, and the reaches that use it
//
// horizon_step keeps a step whose N = ceil(t_final / h - 1e-9) steps reach t_final in exact
// arithmetic, and else returns the least double above it that does. Every open-loop reach runs with
// it: its R.time_step is that double.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/horizon_step

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_time.h"
#include "global/horizon_step.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::dynamics;
using namespace cora::sets;
using cora::ExactTime;
using cora::horizon_step;
using cora::Tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether n steps of h reach t_final in exact arithmetic.
bool aux_reaches(double h, std::uint32_t n, double t_final) {
    return !(ExactTime(h).times(n) < ExactTime(t_final));
}

/// The step h' of (t_final, h): the least double from h whose n steps reach t_final.
void aux_check_step(double t_final, double h, std::uint32_t n, const std::string &what) {
    const double up = horizon_step(h, t_final);
    check(up >= h && aux_reaches(up, n, t_final), what + ": the steps reach the horizon");
    check(up == h || !aux_reaches(std::nextafter(up, 0.0), n, t_final), what + ": the least step");
    check(horizon_step(up, t_final) == up, what + ": the step stays on a second call");
}

/// Every reach of x' = -x over [0, t_final] with h runs with horizon_step and covers t_final.
template <class Sys, class Alg>
void aux_check_reach(const Sys &sys, const Alg &alg, const std::string &what) {
    const ReachProblem<> problem{.initial_set = Zonotope(Tensor::ones({2}), Tensor::eye(2) * 0.1),
                                 .t_final = 0.1};
    const auto R = sys.reach(problem, alg);
    check(R.time_step == horizon_step(0.01, 0.1) && R.time_step > 0.01,
          what + ": the step above 0.01");
    check(R.time_interval.size() == 10, what + ": ten steps");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. steps that reach the horizon stay: exact ones and those that pass it
    check(horizon_step(0.25, 1.0) == 0.25 && horizon_step(0.3, 1.0) == 0.3, "a step that stays");
    check(horizon_step(0.0, 1.0) == 0.0 && horizon_step(0.1, -1.0) == 0.1 &&
              horizon_step(2.0, 1e-12) == 2.0,
          "an invalid step or a horizon below the slack stays");
    // 2. steps that end before it move up: fl(0.01) * 10 < fl(0.1), and GEAR's 0.2 / 182
    check(!aux_reaches(0.01, 10, 0.1) && !aux_reaches(0.2 / 182, 182, 0.2), "they end before");
    aux_check_step(0.1, 0.01, 10, "0.1 / 0.01");
    aux_check_step(0.2, 0.2 / 182, 182, "GEAR");
    aux_check_step(1.0, 1.0 / 3 * (1 - 1e-12), 3, "a step within the slack");
    // 3. a start time: the horizon is t_final - t_start exactly
    const double h = horizon_step(0.1, 1.1, 1.0);
    check(!(ExactTime(h).times(1) < ExactTime(1.1) - ExactTime(1.0)), "from a start time");
    // 4. the reaches of a linear and of a nonlinear system
    const LinearSys lin(Tensor::eye(2) * -1.0);
    aux_check_reach(lin, alg::Standard{.time_step = 0.01}, "standard");
    aux_check_reach(lin, alg::WrappingFree{.time_step = 0.01}, "wrapping_free");
    aux_check_reach(lin, alg::FromStart{.time_step = 0.01}, "from_start");
    aux_check_reach(lin, alg::Krylov{.time_step = 0.01}, "krylov");
    const NonlinearSys sys(
        [](const std::vector<cora::tensor::Expr> &x) {
            return std::vector<cora::tensor::Expr>{-x[0], -x[1]};
        },
        2);
    aux_check_reach(sys, alg::Linearization{.time_step = 0.01}, "linearization");
    return test::finish("horizon_step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
