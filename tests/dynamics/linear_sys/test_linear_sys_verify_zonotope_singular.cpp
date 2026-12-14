// test_linear_sys_verify_zonotope_singular - verify (zonotope algorithm) with a singular A
//
// The double integrator x1' = x2, x2' = u with the constant input u = 0.1 has no inverse of A, so
// the particular solution of the input runs on the series of A instead. Its trajectory is known in
// closed form: x1(t) = x1(0) + x2(0) t + 0.05 t^2, x2(t) = x2(0) + 0.1 t, so that on [0, 2]
// x1 is at most 0.01 + 0.02 + 0.2 = 0.23 over R0 = [-0.01, 0.01]^2.

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdict of x1 <= bound over [0, 2], and what it says about the closed form.
void verdict_of(const LinearSys &sys, const ReachProblem<> &problem, double bound, bool verified) {
    const VerifyResult r = sys.verify(
        problem, {Specification::safe_set(test::halfspace(test::column({1.0, 0.0}), bound))},
        alg::ReachAvoidZonotope{});
    const std::string w = "x1 <= " + std::to_string(bound) + ": ";
    check(r.verified == verified, w + "the verdict of the closed form");
    if (!verified && r.falsification) {
        // the counterexample reaches x1 above the bound at its time, by the closed form
        const std::vector<double> x0 = r.falsification->x0.data();
        const double t = r.falsification->time;
        check(x0[0] >= -0.01 && x0[0] <= 0.01 && x0[1] >= -0.01 && x0[1] <= 0.01,
              w + "the counterexample starts in R0");
        check(x0[0] + x0[1] * t + 0.05 * t * t > bound, w + "the counterexample exceeds the bound");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const LinearSys sys(Tensor::from_data({0.0, 1.0, 0.0, 0.0}, {2, 2}),
                        Tensor::from_data({0.0, 1.0}, {2, 1}));
    const ReachProblem<> problem{
        .initial_set = Zonotope(Tensor::from_data({0.0, 0.0}, {2}),
                                Tensor::from_data({0.01, 0.0, 0.0, 0.01}, {2, 2})),
        .input_set = Zonotope(Tensor::from_data({0.1}, {1}),
                              Tensor::from_data(std::vector<double>{}, {1, 0}).matrix_transpose()),
        .t_final = 2};
    verdict_of(sys, problem, 0.5, true);
    verdict_of(sys, problem, 0.2, false);
    return test::finish("linear_sys verify zonotope singular");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
