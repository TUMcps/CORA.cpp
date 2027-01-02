// test_nonlinear_sys_conform_rrt - isconform_rrt and conform_rrt
//
// The reference x' = -x + w with w in [-0.5, 0.5] against the model x' = -x + u: the input set
// [-0.1, 0.1] is too small and is enlarged until the sets hold every reference state.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/private/priv_conform_RRT.m
// CORA: contDynamics/@contDynamics/private/priv_isconform_RRT.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_RRT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/conform_rrt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_input_set_grows_to_the_reference(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-1 * x[0] + u[0]};
        },
        1, 1);
    // two realizations of x' = -x + w from 1, w = -0.5 and 0.5
    const int K = 5;
    const double dt = 0.1;
    std::vector<double> x;
    for (const double w : {-0.5, 0.5}) {
        for (int k = 0; k < K; ++k) {
            x.push_back(w + (1 - w) * std::exp(-k * dt));
        }
    }
    const Trajectory suite(std::nullopt, test::vec(x).reshape(Shape{1, 2, K, 1}), std::nullopt, {},
                           dt);
    // the input set of the model is too small
    const ReachProblem<> problem{.initial_set = Zonotope(test::vec({1.0}), Tensor({{0.01}})),
                                 .input_set = Zonotope(test::vec({0.0}), Tensor({{0.1}}))};
    const ConformCheck before = isconform_rrt(sys, suite, problem);
    check(!before.conform && before.inside.size(1) == 2, b + ": too small");
    const ConformResult r =
        conform_rrt(sys, suite, problem, {.increment = {0.1}, .increment_index = {0}});
    check(r.feasible, b + ": enlarged");
    const Interval U = r.sets.input_set->interval();
    check(U.inf().item() < -0.3 && U.inf().item() > -0.7 && U.sup().item() > 0.3 &&
              U.sup().item() < 0.7,
          b + ": near the input of the reference");
    check(isconform_rrt(sys, suite, r.sets).conform, b + ": then conformant");
    check(test::close(r.cost.item(), (U.sup() - U.inf()).item() - 0.2, 1e-9),
          b + ": the cost is the width added");
    // the checks off give the same result
    {
        const ChecksScope off(false);
        check(isconform_rrt(sys, suite, r.sets).conform, b + ": checks off");
        check(
            conform_rrt(sys, suite, problem, {.increment = {0.1}, .increment_index = {0}}).feasible,
            b + ": checks off, conform");
    }
    // random inputs of [-0.5, 0.5] per realization: conformant after the enlargement
    Rng rng(4);
    std::vector<double> random;
    for (const double w : rng.uniform(std::size_t{6}, -0.5, 0.5)) {
        for (int k = 0; k < K; ++k) {
            random.push_back(w + (1 - w) * std::exp(-k * dt));
        }
    }
    const Trajectory draws(std::nullopt, test::vec(random).reshape(Shape{1, 6, K, 1}), std::nullopt,
                           {}, dt);
    const ConformResult grown =
        conform_rrt(sys, draws, problem, {.increment = {0.1}, .increment_index = {0}});
    check(grown.feasible && isconform_rrt(sys, draws, grown.sets).conform, b + ": random inputs");
    // too few iterations and wrong options
    const ConformResult stopped = conform_rrt(
        sys, suite, problem, {.increment = {0.01}, .increment_index = {0}, .max_iterations = 2});
    check(!stopped.feasible, b + ": too few iterations");
    check(test::raises([&] { conform_rrt(sys, suite, problem, {}); }, Error::wrong_value),
          b + ": conform needs an increment");
    check(test::raises(
              [&] {
                  conform_rrt(
                      sys, suite, problem,
                      {.post_processing_order = 2, .increment = {0.1}, .increment_index = {0}});
              },
              Error::wrong_value),
          b + ": conform needs order 1");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_input_set_grows_to_the_reference(b); });
    return test::finish("nonlinear_sys conform_rrt");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
