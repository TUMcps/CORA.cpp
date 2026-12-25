// test_linear_sys_verify_input - verify (support function) with an input and a nearly singular A
//
// x1' = a x1 + u, x2' = r x2 from the origin has x1(t) = u (e^{at} - 1) / a, about u t for a small
// a. With an inverse of A computed in floating point the bound x1 <= 0.5 was verified for a = 1e-14
// and 1e-15, though x1(1) = 1. Checked for a constant input and an input set, on both sides of the
// largest output, and for a stiff A whose norm times the step is far above 1. With r = 800 the
// growth of x2 hides most verdicts: one may be missing, none is wrong.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// verify of x1' = a x1 + u, x2' = rate x2 from the origin until t = 1 against x1 <= d, with the
/// inputs u in [c - r, c + r].
VerifyResult aux_verify(double rate, double a, double c, double r, double d) {
    const Tensor A = Tensor::from_data(std::vector<double>{a, 0, 0, rate}, {2, 2});
    const Zonotope X0(Tensor::zeros({2}), Tensor::zeros({0, 2}));
    const Zonotope U(Tensor({c}), r == 0 ? Tensor::zeros({0, 1}) : Tensor({{r}}));
    return LinearSys(A, Tensor({{1.0}, {0.0}}))
        .verify({X0, U, 1.0},
                {Specification::safe_set(test::halfspace(test::column({1.0, 0.0}), d))},
                alg::ReachAvoidSupportFunction{});
}

/// Verified above the largest x1(1) = (c + r) (e^a - 1) / a, falsified below it; at a large rate
/// maybe unknown, but never the other verdict.
void aux_both_sides(double rate, double a, double c, double r) {
    const double peak = (c + r) * (a == 0 ? 1.0 : std::expm1(a) / a);
    std::ostringstream name;
    name << "rate " << rate << ", a = " << a << ", input " << c << " +- " << r << ": ";
    const std::string w = name.str();
    const VerifyResult above = aux_verify(rate, a, c, r, 1.01 * peak);
    const bool decided = rate < 10;
    check((above.verified || !decided) && !above.falsification, w + "verified above the peak");
    for (const double share : {0.5, 0.99}) {
        const VerifyResult below = aux_verify(rate, a, c, r, share * peak);
        check(!below.verified && (below.falsification || !decided), w + "falsified below the peak");
    }
}

/// The counterexample of a box starts in it: c + g = 0.1 + 0.2 rounds above the exact sum, so the
/// point is moved to the double 0.3, which is below it.
template <class Alg>
void aux_start_in_box(const std::string &w, Alg alg) {
    const Zonotope X0(Tensor({0.1, 0.0}), Tensor({{0.2, 0.0}}));
    const Zonotope U(Tensor({0.0}), Tensor::zeros({0, 1}));
    const VerifyResult r =
        LinearSys(Tensor::zeros({2, 2}), Tensor({{1.0}, {0.0}}))
            .verify({X0, U, 1.0},
                    {Specification::safe_set(test::halfspace(test::column({1.0, 0.0}), 0.15))},
                    alg);
    check(r.falsification && r.falsification->x0.data()[0] <= 0.3, w + "the start in the box");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend("eigen");
    // x_1(1) = 1 violates x_1 <= 0.5
    const VerifyResult r = aux_verify(2.0, 1e-14, 1.0, 0.0, 0.5);
    check(!r.verified && r.falsification.has_value(), "a = 1e-14, x_1 <= 0.5: falsified");
    aux_start_in_box("support function: ", alg::ReachAvoidSupportFunction{});
    aux_start_in_box("zonotope: ", alg::ReachAvoidZonotope{});
    const WarningHandler before = set_warning_handler([](const Message &) {});
    for (const double rate : {2.0, 800.0}) {
        for (const double a :
             {0.0, 1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-10, 1e-3, -1e-14}) {
            aux_both_sides(rate, a, 1.0, 0.0);
            aux_both_sides(rate, a, 0.0, 1.0);
            aux_both_sides(rate, a, 0.5, 0.5);
        }
        // the first step takes |A| dt = 60, where the plain series would cancel
        aux_both_sides(rate, -6000.0, 1.0, 0.0);
        aux_both_sides(rate, -6000.0, 0.5, 0.5);
    }
    set_warning_handler(before);
    return test::finish("linear_sys verify input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
