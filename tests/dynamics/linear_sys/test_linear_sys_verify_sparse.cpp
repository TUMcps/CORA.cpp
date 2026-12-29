// test_linear_sys_verify_sparse - verify (support function) of a sparse system with a transient
//
// A is block diagonal with the blocks [-1 1e4; 0 -1], so fewer than a tenth of its entries are
// nonzero and its log norm is large (a Lyapunov weight bounds its growth). The output y = x_1 of
// x(t) = e^{At} x0 is e^{-t} (x_1 + 1e4 t x_2) in closed form, at most e^{-1} (1 + 1e4 1.1) =
// 4047.6 for t <= 2 and x0 in R0 = ones(40) + [0, 0.1, 0 ...] [-1, 1]. The verdict is checked
// against that value, and a counterexample against the exponential of A at its time.

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/verify.m
// PROPERTY: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kN = 40;
constexpr double kPeak = 4047.6; // the largest output of the closed form over R0 and [0, 2]
constexpr double kHorizon = 2.0;

/// The system, y = x_1.
LinearSys aux_system() {
    std::vector<double> A(kN * kN, 0.0), C(kN, 0.0);
    for (int i = 0; i < kN; i += 2) {
        A[i * kN + i] = -1;
        A[(i + 1) * kN + i + 1] = -1;
        A[i * kN + i + 1] = 1e4;
    }
    C[0] = 1;
    return {Tensor::from_data(A, {kN, kN}),
            Tensor::from_data(std::vector<double>(kN, 0.0), {kN, 1}),
            Tensor::from_data(C, {1, kN})};
}

/// The initial set: ones with the second state in [0.9, 1.1].
Zonotope aux_initial_set() {
    std::vector<double> G(kN, 0.0);
    G[1] = 0.1;
    return {Tensor::from_data(std::vector<double>(kN, 1.0), {kN}),
            Tensor::from_data(G, {kN, 1}).matrix_transpose()};
}

VerifyResult aux_verify(const LinearSys &sys, double bound) {
    const Zonotope none(Tensor::from_data(std::vector<double>{0}, {1}),
                        Tensor::from_data(std::vector<double>{}, {1, 0}).matrix_transpose());
    return sys.verify({aux_initial_set(), none, kHorizon},
                      {Specification::safe_set(test::halfspace(test::column({1.0}), bound))},
                      alg::ReachAvoidSupportFunction{});
}

/// A bound above the peak is verified, and the closed form stays below it on a grid of times.
void verified_above_the_peak(const LinearSys &sys) {
    const VerifyResult r = aux_verify(sys, 4100.0);
    check(r.verified, "sparse: verified above the peak of the output");
    check(!r.falsification.has_value(), "sparse: no counterexample if verified");
    double worst = 0;
    for (int k = 0; k <= 200; ++k) {
        const double t = kHorizon * k / 200.0;
        worst = std::max(worst, std::exp(-t) * (1.1 + 1e4 * t * 1.1));
    }
    check(worst < 4100.0 && worst > kPeak - 1.0, "sparse: the closed form peaks below the bound");
}

/// A bound below the peak is falsified by an initial state of R0 whose output exceeds it.
void falsified_below_the_peak(const LinearSys &sys) {
    const double bound = 3800.0;
    const VerifyResult r = aux_verify(sys, bound);
    check(!r.verified, "sparse: not verified below the peak of the output");
    check(r.falsification.has_value(), "sparse: a counterexample");
    if (!r.falsification) {
        return;
    }
    const Tensor x0 = r.falsification->x0;
    check(
        aux_initial_set().contains(x0.reshape({1, kN}), "exact", default_tol(DType::float64)).all(),
        "sparse: the counterexample starts in R0");
    const Tensor A = sys.A() * r.falsification->time;
    const double y = A.expm().matmul(x0.reshape({kN, 1})).data()[0];
    check(y > bound, "sparse: the output of the counterexample exceeds the bound at its time");
}

/// x_1' = a x_1 + u beside x_i' = 800 x_i, whose growth bound overflows: a verdict may be missing,
/// with a warning, but none is wrong, and the initial set is a hit. The backend changes nothing.
void no_wrong_verdict_beside_growth(double a, double center, double radius) {
    const double d = 1.01 * (a == 0 ? 1.0 : std::expm1(a) / a);
    for (const std::string made : {"lean", "eigen"}) {
        for (const std::string around : {"lean", "eigen"}) {
            const BackendScope tensors(made);
            std::vector<double> A(kN * kN, 0.0), b(kN, 0.0);
            A[0] = a;
            b[0] = 1;
            for (int i = 1; i < kN; ++i) {
                A[i * kN + i] = 800;
            }
            const LinearSys sys(Tensor::from_data(A, {kN, kN}), Tensor::from_data(b, {kN, 1}),
                                Tensor::from_data(b, {1, kN}));
            // from the origin: x_1 rises to d / 1.01 at most, the other states stay 0
            const Zonotope X0(Tensor::zeros({kN}), Tensor::zeros({0, kN}));
            const Zonotope U(Tensor({center}), Tensor({{radius}}));
            const Specification above =
                Specification::safe_set(test::halfspace(test::column({1.0}), d));
            const Specification below =
                Specification::safe_set(test::halfspace(test::column({1.0}), 0.5 * d));
            const Specification start =
                Specification::safe_set(test::halfspace(test::column({1.0}), -0.1));
            // the three calls and their warnings
            int warnings = 0;
            const WarningHandler before = set_warning_handler([&](const Message &) { ++warnings; });
            const BackendScope call(around);
            const auto run = [&](const Specification &spec) {
                return sys.verify({X0, U, 1.0}, {spec}, alg::ReachAvoidSupportFunction{});
            };
            const VerifyResult r1 = run(above), r2 = run(below), r3 = run(start);
            set_warning_handler(before);
            // x_1 stays below d, exceeds d / 2, and violates the third at the start
            const std::string w = "sparse, tensors of " + made + ", called on " + around + ": ";
            check(!r1.falsification, w + "not falsified");
            check(!r2.verified, w + "not verified");
            check(r3.falsification && r3.falsification->time == 0, w + "the initial set is a hit");
            check(r3.decided_by == VerifyLoop::certified, w + "the hit by the certified loop");
            const int unknown = int(!r1.verified) + int(!r2.falsification);
            check(warnings == unknown, w + "a warning says why");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const LinearSys sys = aux_system();
    verified_above_the_peak(sys);
    falsified_below_the_peak(sys);
    for (const double a : {0.0, 1e-14}) {
        no_wrong_verdict_beside_growth(a, 1.0, 0.0);
        no_wrong_verdict_beside_growth(a, 0.0, 1.0);
        no_wrong_verdict_beside_growth(a, 0.5, 0.5);
    }
    // random input sets with center + radius = 1, so that d stays the largest state
    Rng rng(8);
    for (int t = 0; t < 2; ++t) {
        const double radius = rng.uniform(0.0, 0.5);
        no_wrong_verdict_beside_growth(0.0, 1.0 - radius, radius);
    }
    return test::finish("linear_sys verify sparse");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
