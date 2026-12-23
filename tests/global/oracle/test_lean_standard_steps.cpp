// test_lean_standard_steps - the steps of "standard" with an input against CORALean, bit for bit
//
// StandardSteps (CORA's priv_reach_standard) maps the affine solutions of the time point and of the
// interval by e^{A dt}, adds the constant input, accumulates the time-varying input solution and
// reduces the sums to the zonotope order; CORALean's standardStepsFloat runs the same operations
// of its zonotope float layer in the same order. The matrix exponential e^{A dt} (the exponential
// of the tensor backends), the correction matrix F and the input solution of one step are inputs of
// both sides; every other operation is compared bit for bit at nearest. The orders 1 and 2 reduce
// from the second step on.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/standard_steps.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps of CORA.cpp and of the oracle from a random set, matrix and input solution.
/// The curvature of the constant input is zero: the oracle's op is CORA's recurrence, which adds it
/// unmapped in every step, where CORA.cpp maps it (test_linear_sys_reach_constant_input).
void aux_agree(Random &rnd, int64_t n, int64_t m, int order, int steps) {
    // 1. the inputs of both sides: a contraction-like e^{A dt}, a small F, the input solution
    const Tensor e_adt = rnd.matrix(n, n) * 0.25 + 0.75 * Tensor::eye(n);
    const Tensor lo = rnd.matrix(n, n).abs() * -0.01, hi = rnd.matrix(n, n).abs() * 0.01;
    const Interval F = Interval::matrix(lo, hi);
    const Zonotope X0 = rnd.zonotope(n, m);
    const Zonotope none(Tensor::zeros({n}), Tensor::zeros({0, n}));
    const InputSolution in{0.1 * rnd.zonotope(n, m), rnd.point(n) * 0.1, none};
    // 2. the steps of CORA.cpp
    StandardSteps mine(X0, e_adt, F, in, order);
    // 3. the steps of the oracle
    const std::vector<lean::StandardStep> theirs = lean::standard_steps(
        {X0, e_adt, F, lean::StepInput{in.PU, in.Pu, in.Cinput}}, order, steps);
    test::check(theirs.size() == std::size_t(steps), "standard_steps: the number of steps");
    for (std::size_t k = 0; k < theirs.size() && k < std::size_t(steps); ++k) {
        const std::string name = "step " + std::to_string(k);
        check(name + " set", mine.next(), theirs[k].interval);
        check(name + " end", mine.time_point(), theirs[k].point);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.standardSteps", [](Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 3}, {3, 4}, {5, 6}}) {
            for (const int order : {1, 2}) {
                aux_agree(rnd, n, m, order, 5);
            }
        }
    });
    return test::finish("lean standard steps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
