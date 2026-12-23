// test_linear_sys_verify_input - verify (support function) with an input and a nearly singular A
//
// x1' = a x1 + u, x2' = r x2 (r = 2: the certified loop, r = 800: the second one) from the
// origin has x1(t) = u (e^{at} - 1) / a, about u t for a small a. With an inverse of A computed in
// floating point the bound x1 <= 0.5 was verified for a = 1e-14 and 1e-15, though x1(1) = 1.
// Checked for a constant input and an input set, on both sides of the largest output, and for a
// stiff A whose norm times the step is far above 1.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_over_input.h"
#include "spec_testing.h"
#include "testing.h"

#include <cmath>
#include <optional>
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

/// Verified above the largest x1(1) = (c + r) (e^a - 1) / a, falsified below it.
void aux_both_sides(double rate, double a, double c, double r) {
    const double peak = (c + r) * (a == 0 ? 1.0 : std::expm1(a) / a);
    std::ostringstream name;
    name << "rate " << rate << ", a = " << a << ", input " << c << " +- " << r << ": ";
    const std::string w = name.str();
    const VerifyResult above = aux_verify(rate, a, c, r, 1.01 * peak);
    check(above.verified && !above.falsification, w + "verified above the peak");
    check(above.decided_by == (rate < 10 ? VerifyLoop::certified : VerifyLoop::second),
          w + "the loop that decides");
    for (const double share : {0.5, 0.99}) {
        const VerifyResult below = aux_verify(rate, a, c, r, share * peak);
        check(!below.verified && below.falsification.has_value(), w + "falsified below the peak");
    }
}

/// x1' = 15 x1 - 15 x2 + 4e-16 x3 + u, x2' = u, x3' = u, |u| <= 1: A (1, 1, 1)' cancels to 4e-16,
/// as small as the rounding, but x1(1) = 1 + 4e-16 (e^15 - 16) / 15^2 for u = 1. The sum of the
/// outer solution stopped there without a remainder and held 1 + 2e-16 only.
void the_terms_after_a_small_one() {
    const double a = 15, d = 4e-16;
    const Tensor A({{a, -a, d}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    const std::vector<double> s = priv_verify_balance_scales(A.data(), 3);
    const std::optional<Tensor> P =
        priv_verify_over_input(A, Tensor({{1.0}, {1.0}, {1.0}}), s, 1.0);
    check(P.has_value(), "the outer solution");
    const std::vector<double> reach = P ? P->abs().sum(-1, true).data() : std::vector<double>(3);
    const double x1 = 1 + d * (std::exp(a) - 1 - a) / (a * a);
    check(x1 - 1 > 5e-12 && reach[0] >= x1, "it holds the solution for u = 1");
    check(reach[0] <= 1 + 1e-10 && reach[1] >= 1 && reach[1] <= 1 + 1e-10, "and little more");
}

/// The box of the later terms alone: a decaying state, whose sum ends early.
void the_outer_solution_is_tight() {
    for (const double rate : {-1.0, 0.0, 3.0}) {
        const Tensor A = Tensor::from_data(std::vector<double>{rate}, {1, 1});
        const std::optional<Tensor> P = priv_verify_over_input(A, Tensor({{0.5}}), {1.0}, 0.25);
        const double reach = P ? P->abs().sum().item() : 0;
        const double r = std::abs(rate), exact = r == 0 ? 0.125 : 0.5 * std::expm1(r * 0.25) / r;
        check(std::abs(reach - exact) < 1e-15, "the sum of |A|, rate " + std::to_string(rate));
    }
    check(!priv_verify_over_input(Tensor({{1e3}}), Tensor({{1.0}}), {1.0}, 1.0), "no convergence");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend("eigen");
    for (const double rate : {2.0, 800.0}) {
        // x_1(1) = 1 violates x_1 <= 0.5
        const VerifyResult r = aux_verify(rate, 1e-14, 1.0, 0.0, 0.5);
        check(!r.verified && r.falsification.has_value(), "a = 1e-14, x_1 <= 0.5: falsified");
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
    the_terms_after_a_small_one();
    the_outer_solution_is_tight();
    return test::finish("linear_sys verify input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
