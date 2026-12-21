// test_linear_sys_verify_zonotope_polytopes - verify (zonotope) with oblique specifications
//
// The system x' = A x, A = [-0.1 -1; 1 -0.1], has the solution x(t) = exp(-0.1 t) R(t) x0 with the
// rotation R(t). Over the box R0 the maximum of a linear function a'x(t) is attained at a corner
// and has a closed form; a specification whose bound lies above or below that maximum has a known
// verdict.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kT = 3.0;      // the horizon
constexpr double kRadius = 0.1; // the half width of R0

LinearSys system() {
    return LinearSys(Tensor::from_data({-0.1, -1.0, 1.0, -0.1}, {2, 2}),
                     Tensor::from_data({0.0, 0.0}, {2, 1}));
}

ReachProblem<> problem() {
    return {Zonotope(Tensor::from_data({1.0, 0.0}, {2}),
                     Tensor::from_data({kRadius, 0.0, 0.0, kRadius}, {2, 2})),
            Zonotope(Tensor::from_data({0.0}, {1}),
                     Tensor::from_data(std::vector<double>{}, {1, 0}).matrix_transpose()),
            kT};
}

/// The state at time t of the initial state x0, by the closed form.
std::vector<double> state(const std::vector<double> &x0, double t) {
    const double s = std::exp(-0.1 * t), co = std::cos(t), si = std::sin(t);
    return {s * (co * x0[0] - si * x0[1]), s * (si * x0[0] + co * x0[1])};
}

/// max over R0 and t in [0, kT] of a'x(t) (a fine grid in t, the corners of R0).
double max_value(const std::vector<double> &a) {
    double best = -1e300;
    for (int k = 0; k <= 30000; ++k) {
        const double t = kT * k / 30000.0;
        for (double s1 : {-1.0, 1.0}) {
            for (double s2 : {-1.0, 1.0}) {
                const std::vector<double> x = state({1.0 + s1 * kRadius, s2 * kRadius}, t);
                best = std::max(best, a[0] * x[0] + a[1] * x[1]);
            }
        }
    }
    return best;
}

Specification safe_halfspace(double a1, double a2, double b) {
    return Specification::safe_set(test::halfspace(test::column({a1, a2}), b));
}

/// The unsafe triangle {x1 + x2 >= s, x1 <= 5, x2 <= 5}: oblique, with a bounded hull.
Specification unsafe_triangle(double s) {
    return Specification::unsafe_set(test::polytope(
        {{test::column({-1, -1}), -s}, {test::column({1, 0}), 5.0}, {test::column({0, 1}), 5.0}}));
}

/// A verdict and its counterexample against the closed form: verified iff the bound is above the
/// maximum; a counterexample starts in R0 and violates the specification at its time.
void expect(const std::string &w, const VerifyResult &r, bool verified,
            const std::function<bool(const std::vector<double> &)> &violates) {
    check(r.verified == verified, w + ": the verdict of the closed form");
    if (!verified && r.falsification) {
        const std::vector<double> x0 = r.falsification->x0.data();
        check(std::abs(x0[0] - 1.0) <= kRadius + 1e-9 && std::abs(x0[1]) <= kRadius + 1e-9,
              w + ": the counterexample starts in R0");
        check(violates(state(x0, r.falsification->time)), w + ": the counterexample violates it");
    }
}

/// An oblique safe halfspace x1 + x2 <= b: above the maximum it is verified, below it falsified
/// (the inner approximation witnesses the violation).
void oblique_safe_halfspace() {
    const std::vector<double> a = {1.0, 1.0};
    const double top = max_value(a);
    for (double offset : {0.3, -0.05}) {
        const double b = top + offset;
        const VerifyResult r =
            system().verify(problem(), {safe_halfspace(1, 1, b)}, alg::ReachAvoidZonotope{});
        expect("safe x1 + x2 <= max " + std::to_string(offset), r, offset > 0,
               [&](const std::vector<double> &x) { return x[0] + x[1] > b; });
    }
}

/// An oblique unsafe triangle: verified when its corner lies beyond the reachable maximum of
/// x1 + x2, falsified when the reachable set runs into it.
void oblique_unsafe_triangle() {
    const std::vector<double> a = {1.0, 1.0};
    const double top = max_value(a);
    for (double offset : {0.3, -0.05}) {
        const double s = top + offset;
        const VerifyResult r =
            system().verify(problem(), {unsafe_triangle(s)}, alg::ReachAvoidZonotope{});
        expect("unsafe triangle at max " + std::to_string(offset), r, offset > 0,
               [&](const std::vector<double> &x) { return x[0] + x[1] >= s - 1e-9; });
    }
}

/// An unsafe set of oblique rows that is unbounded (no interval hull) is handled like a bounded
/// one.
void unbounded_unsafe_set() {
    const double top = max_value({1.0, 1.0});
    for (double offset : {0.3, -0.05}) {
        const double s = top + offset;
        // {x1 + x2 >= s, x1 - x2 >= -20}: unbounded to the upper right
        const Specification spec = Specification::unsafe_set(
            test::polytope({{test::column({-1, -1}), -s}, {test::column({-1, 1}), 20.0}}));
        const VerifyResult r = system().verify(problem(), {spec}, alg::ReachAvoidZonotope{});
        expect("unbounded unsafe set " + std::to_string(offset), r, offset > 0,
               [&](const std::vector<double> &x) { return x[0] + x[1] >= s - 1e-9; });
    }
}

/// A safe set of two oblique rows {x1 + x2 <= b, x1 - x2 <= 5}: the distance of a sampled output to
/// a polytope of several rows (a linear program) when it lies outside, and the verdict as above.
void oblique_safe_polytope() {
    const double top = max_value({1.0, 1.0});
    for (double offset : {0.3, 0.01, -0.01, -0.3}) {
        const double b = top + offset;
        const Specification spec = Specification::safe_set(
            test::polytope({{test::column({1, 1}), b}, {test::column({1, -1}), 5.0}}));
        const VerifyResult r = system().verify(problem(), {spec}, alg::ReachAvoidZonotope{});
        expect("safe polytope at max " + std::to_string(offset), r, offset > 0,
               [&](const std::vector<double> &x) { return x[0] + x[1] > b; });
    }
}

/// A safe wedge of three rows that the initial output violates by all three rows (the distance to a
/// polytope of three rows in the plane is a linear program): falsified, with a counterexample.
void wedge_violated_by_three_rows() {
    const Specification spec = Specification::safe_set(test::polytope(
        {{test::column({1, 0}), 0.5}, {test::column({0, 1}), -0.5}, {test::column({1, 1}), 0.0}}));
    const VerifyResult r = system().verify(problem(), {spec}, alg::ReachAvoidZonotope{});
    expect("safe wedge", r, false, [](const std::vector<double> &x) {
        return x[0] > 0.5 || x[1] > -0.5 || x[0] + x[1] > 0.0;
    });
}

/// A system that grows fast (log norm times horizon above 20) gets a Lyapunov weight in the sound
/// pass; the verdicts on x1 <= bound follow the closed form x1(T) = exp(2 T) x0 (the maximum).
void growing_system() {
    const LinearSys sys(Tensor::from_data({2.0, 0.0, 0.0, -1.0}, {2, 2}),
                        Tensor::from_data({0.0, 0.0}, {2, 1}));
    const double T = 12.0;
    const ReachProblem<> p{Zonotope(Tensor::from_data({1.0, 1.0}, {2}),
                                    Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {2, 2})),
                           problem().input_set, T};
    const double top = std::exp(2.0 * T) * 1.1;
    for (double factor : {1.2, 0.8}) {
        const VerifyResult r =
            sys.verify(p, {safe_halfspace(1, 0, factor * top)}, alg::ReachAvoidZonotope{});
        check(r.verified == (factor > 1),
              "growing system, x1 <= " + std::to_string(factor) + " max");
        if (r.falsification) {
            const std::vector<double> x0 = r.falsification->x0.data();
            check(std::exp(2.0 * r.falsification->time) * x0[0] > factor * top,
                  "growing system: the counterexample violates the bound");
        }
    }
}

/// An empty unsafe set is refused.
void empty_unsafe_set() {
    const Specification spec = Specification::unsafe_set(
        test::polytope({{test::column({1, 1}), 0.0}, {test::column({-1, -1}), -1.0}}));
    check(test::raises([&] { system().verify(problem(), {spec}, alg::ReachAvoidZonotope{}); },
                       Error::wrong_value),
          "an empty unsafe set is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    oblique_safe_halfspace();
    oblique_unsafe_triangle();
    unbounded_unsafe_set();
    oblique_safe_polytope();
    wedge_violated_by_three_rows();
    growing_system();
    empty_unsafe_set();
    return test::finish("linear_sys verify zonotope, oblique specifications");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
