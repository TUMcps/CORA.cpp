// test_linear_sys_terms_verify - verify with an offset, a disturbance, a feedthrough and a noise
//
// The verdict flips at the exact bound of the outputs, worked out by hand, for each algorithm.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::optional<Tensor> none;

Zonotope box(const std::vector<double> &lo, const std::vector<double> &hi) {
    return Interval(test::vec(lo), test::vec(hi)).zonotope();
}

const std::vector<std::string> kAlgorithms = {"reach_avoid_support_function",
                                              "reach_avoid_zonotope", "reach_avoid_krylov"};

std::vector<Specification> below(double b) {
    return {Specification::safe_set(Polytope(Tensor({{1.0}}), test::vec({b})))};
}

std::vector<Specification> not_above(double b) {
    return {Specification::unsafe_set(Polytope(Tensor({{-1.0}}), test::vec({-b})))};
}

/// The verdicts just above and just below the largest output `top`, for a safe and an unsafe set.
void flips_at(const std::string &b, const LinearSys &sys, const ReachProblem<> &p, double top,
              bool certified) {
    for (const std::string &name : kAlgorithms) {
        for (const auto &specs : {below(top + 0.01), not_above(top + 0.01)}) {
            const VerifyResult res = sys.verify(p, specs, name);
            check(res.verified && res.decided_by.has_value() == certified,
                  b + ": " + name + ": verified");
        }
        for (const auto &specs : {below(top - 0.01), not_above(top - 0.01)}) {
            // the krylov algorithm finds no counterexample: it stops at a coarse step
            const VerifyResult res = name == "reach_avoid_krylov"
                                         ? sys.verify(p, specs, name, {{"min_time_step", 1e-4}})
                                         : sys.verify(p, specs, name);
            check(!res.verified, b + ": " + name + ": not verified");
            check(name == "reach_avoid_krylov" || res.falsification,
                  b + ": " + name + ": falsified");
        }
    }
}

/// x(0) = 0, t in [0, 1], T = 1 - 1/e: each largest output.
void each_term(const std::string &b) {
    const Tensor A({{-1.0}}), I({{1.0}});
    const double T = 1 - std::exp(-1.0);
    const ReachProblem<> p{
        .initial_set = box({0.0}, {0.0}), .input_set = box({-0.5}, {0.5}), .t_final = 1.0};
    ReachProblem<> w = p, v = p;
    w.disturbance_set = box({0.0}, {0.25});
    v.noise_set = box({-0.1}, {0.3});
    flips_at(b + ": c", LinearSys(A, I, test::vec({1.0}), none), p, 1.5 * T, true);
    flips_at(b + ": E", LinearSys(A, I, none, none, none, none, I), w, 0.75 * T, true);
    flips_at(b + ": k", LinearSys(A, I, none, none, none, test::vec({2.0})), p, 2 + 0.5 * T, false);
    flips_at(b + ": D", LinearSys(A, I, none, none, Tensor({{3.0}})), p, 1.5 + 0.5 * T, false);
    flips_at(b + ": D alone", LinearSys(A, none, none, none, Tensor({{3.0}})), p, 1.5, false);
    flips_at(b + ": F", LinearSys(A, I, none, none, none, none, none, Tensor({{2.0}})), v,
             0.6 + 0.5 * T, false);
}

/// An unsafe box of two outputs under a noise: a corner that the box moved row by row would meet is
/// never a counterexample.
void unsafe_polytope(const std::string &b) {
    // y = x + v with v on the diagonal, |v1 = v2| <= 1, which misses the box around (0.8, -0.8)
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -1.0}}), none, none, none, none, none, none,
                        Tensor({{1.0}, {1.0}}));
    const ReachProblem<> p{.initial_set = box({-0.01, -0.01}, {0.01, 0.01}),
                           .input_set = box({0.0}, {0.0}),
                           .t_final = 1.0,
                           .noise_set = box({-1.0}, {1.0})};
    const auto around = [](double x, double y) {
        return std::vector{Specification::unsafe_set(
            Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                     test::vec({x + 0.1, -(x - 0.1), y + 0.1, -(y - 0.1)})))};
    };
    const VerifyResult apart = sys.verify(p, around(0.8, -0.8), "reach_avoid_zonotope");
    check(!apart.falsification, b + ": no false counterexample");
    check(sys.verify(p, around(3.0, 0.0), "reach_avoid_zonotope").verified, b + ": far away");
    const VerifyResult hit = sys.verify(p, around(0.0, 0.0), "reach_avoid_zonotope");
    check(!hit.verified && hit.falsification, b + ": the center of the noise is in it");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        each_term(b);
        unsafe_polytope(b);
    });
    return test::finish("linear sys terms verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
