// test_stl_model_check_reach_set - whether a reachable set satisfies a formula, by three methods

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl, Florian Lercher
// CORA: specification/@stl/modelCheckReachSet.m
// PROPERTY: specification/@stl/modelCheckReachSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_temporal_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::LinearSys;
namespace alg = cora::dynamics::alg;
using cora::dynamics::ReachSet;
using cora::sets::Interval;
using cora::sets::Polytope;
using cora::sets::Set;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::vector<std::string> kMethods = {"rtl", "signals", "incremental", "sampledTime"};

/// CORA's rotation x' = (-x2, x1) from the point (0, -1), steps of 0.5 up to t_final.
ReachSet<> rotation(double t_final) {
    const LinearSys sys(Tensor({{0.0, -1.0}, {1.0, 0.0}}));
    const Zonotope X0(test::vec({0, -1}), Tensor::zeros({0, 2}));
    return sys.reach({.initial_set = X0, .t_final = t_final},
                     alg::Standard{.time_step = 0.5, .taylor_terms = 10, .zonotope_order = 10});
}

/// The halfspace a x <= c in the plane.
Polytope halfspace(double a1, double a2, double c) {
    return Polytope(Tensor::from_data({a1, a2}, {1, 2}), Tensor::from_data({c}, {1}));
}

/// Whether every method gives the verdict.
bool all_methods(const Stl &phi, const ReachSet<> &R, bool verdict) {
    for (const std::string &m : kMethods) {
        if (phi.model_check_reach_set(R, m) != verdict) {
            return false;
        }
    }
    return true;
}

/// CORA's three cases on the rotation.
void cora_cases(const std::string &b) {
    const auto y = StlExpr::variables("y", 2);
    const double point = std::sqrt(2.0) / 2;
    const Stl eq1 = (y[1] < -point).until(y[0] > point, StlInterval(0, 2));
    check(all_methods(eq1, rotation(2), false), b + ": the until is not shown");
    const Stl eq2 = Stl::in(y, Set(halfspace(0, -1, -0.4))).finally(StlInterval(1, 2));
    check(all_methods(eq2, rotation(2.5), true), b + ": the set is reached");
    const Stl eq3 = Stl::in(y, Set(halfspace(0, 1, 0.5))).globally(StlInterval(1, 2));
    check(all_methods(eq3, rotation(2), true), b + ": the set is kept");
    check(eq3.model_check_reach_set(rotation(2)), b + ": rtl by default");
}

/// The branches of a hybrid automaton (built by hand): only signals takes several.
void branches(const std::string &b) {
    const auto x = StlExpr::variables("x", 1);
    const auto seg = [](double lo, double hi) {
        return Set(Interval(test::vec({lo}), test::vec({hi})));
    };
    // a root over [0, 1] with two children over [1, 3]
    std::vector<ReachSet<Set>> R(3);
    R[0].time_interval = {seg(0, 1)};
    R[0].time_interval_times = {{0, 1}};
    R[1].time_interval = {seg(1, 2), seg(2, 3)};
    R[1].time_interval_times = {{1, 2}, {2, 3}};
    R[1].parent = 0;
    R[2].time_interval = {seg(1, 2), seg(4, 6)};
    R[2].time_interval_times = {{1, 2}, {2, 3}};
    R[2].parent = 0;
    // the second child leaves x < 3.5; both stay below 7
    const Stl below = (x[0] < 3.5).globally(StlInterval(0, 3));
    check(!below.model_check_reach_set(R), b + ": the second branch leaves");
    check((x[0] < 7.0).globally(StlInterval(0, 3)).model_check_reach_set(R, "signals"),
          b + ": both branches stay below 7");
    const std::vector<ReachSet<Set>> one = {R[0]};
    check((x[0] < 1.5).globally(StlInterval(0, 1)).model_check_reach_set(one, "incremental"),
          b + ": a single branch by the incremental method");
    check(test::raises([&] { (void)below.model_check_reach_set(R, "incremental"); },
                       Error::not_supported),
          b + ": several branches incrementally");
    check(test::raises([&] { (void)below.model_check_reach_set(R, "rtl"); }, Error::not_supported),
          b + ": several branches by rtl");
}

/// A step with NaN has no answer in any method, for a formula and for its negation.
void a_step_with_nan(const std::string &b) {
    const auto y = StlExpr::variables("y", 2);
    ReachSet<> R = rotation(2);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (Zonotope &Z : R.time_interval) {
        Z = Zonotope(test::vec({nan, nan}), Tensor::zeros({0, 2}));
    }
    R.time_point = {R.time_interval.begin(), R.time_interval.end()};
    for (const Stl &phi :
         {(y[1] < 0.5).globally(StlInterval(0, 2)), (y[1] > 0.5).globally(StlInterval(0, 2))}) {
        for (const std::string &m : kMethods) {
            check(test::raises([&] { (void)phi.model_check_reach_set(R, m); },
                               Error::reach_set_explosion),
                  b + ": a set with NaN by " + m);
        }
    }
}

/// What a method cannot do, and the checks off.
void limits(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    ReachSet<> R = rotation(2);
    check(test::raises([&] { (void)(x[0] < 1.0).model_check_reach_set(R, "exact"); },
                       Error::wrong_value),
          b + ": an unknown method");
    check(test::raises([&] { (void)(x[0] * x[0] < 1.0).model_check_reach_set(R, "rtl"); },
                       Error::not_supported),
          b + ": a nonlinear comparison by rtl");
    check((x[0] * x[0] + x[1] * x[1] < 2.0)
              .globally(StlInterval(0, 2))
              .model_check_reach_set(R, "signals"),
          b + ": a nonlinear comparison by signals");
    // a formula longer than the reachable set
    check(
        test::raises(
            [&] { (void)(x[0] < 9.0).globally(StlInterval(0, 9)).model_check_reach_set(R, "rtl"); },
            Error::wrong_value),
        b + ": a formula past the end");
    check(
        test::raises(
            [&] {
                (void)(x[0] < 9.0).globally(StlInterval(0, 9)).model_check_reach_set(R, "signals");
            },
            Error::wrong_value),
        b + ": signals past the end");
    // step times that are not uniform
    ReachSet<> adaptive = R;
    adaptive.time = {0, 0.5, 1, 1.5, 2};
    check(test::raises([&] { (void)(x[0] < 1.0).model_check_reach_set(adaptive, "rtl"); },
                       Error::not_supported),
          b + ": rtl needs a uniform step");
    check((x[0] < 2.0).globally(StlInterval(0, 2)).model_check_reach_set(adaptive, "signals"),
          b + ": signals takes the step times");
    // true and false as parts of the formula
    check((Stl(true) | (x[0] > 5.0)).model_check_reach_set(R) &&
              !Stl(false).model_check_reach_set(R),
          b + ": the constants");
    ChecksScope off(false);
    check(!(x[0] > 5.0).model_check_reach_set(R), b + ": checks off");
}

/// Whether a formula has a release anywhere.
bool has_release(const Stl &phi) {
    if (!phi.temporal()) {
        return false;
    }
    if (phi.kind() == StlKind::release) {
        return true;
    }
    const bool binary =
        phi.kind() == StlKind::and_ || phi.kind() == StlKind::or_ || phi.kind() == StlKind::until;
    return has_release(phi.lhs()) || (binary && has_release(phi.rhs()));
}

/// Stated property (Roehm et al. 2016, Thm. 1; Lercher and Althoff 2024, Cor. 1): a verdict true
/// on the reachable set of the rotation from (0, -1) holds for its trajectory (sin t, -cos t).
void soundness(const std::string &b) {
    const ReachSet<> R = rotation(4.0);
    std::vector<double> t;
    std::vector<double> xs;
    for (int k = 0; k <= 8 * 64; ++k) {
        t.push_back(k / 64.0);
        xs.push_back(std::sin(t.back()));
        xs.push_back(-std::cos(t.back()));
    }
    // random formulas without release, within the horizon; rtl may refuse a large normal form
    const Tensor x = Tensor::from_data(xs, {static_cast<int64_t>(t.size()), 2});
    Rng rng(29);
    int shown = 0;
    bool sound = true;
    for (int k = 0; k < 60; ++k) {
        const Stl phi = stl_test::random_temporal(rng, 2);
        if (has_release(phi) || phi.maximum_time() > 3.5) {
            continue;
        }
        for (const std::string &m : kMethods) {
            try {
                if (phi.model_check_reach_set(R, m)) {
                    ++shown;
                    sound = sound && phi.model_check_trace(x, t);
                }
            } catch (const Error &e) {
                sound = sound && m == "rtl" && e.id() == Error::not_supported;
            }
        }
    }
    check(sound, b + ": a verdict true holds for the trajectory");
    check(shown > 0, b + ": some formulas are shown");
}

/// All cases on one backend.
void run(const std::string &b) {
    cora_cases(b);
    branches(b);
    a_step_with_nan(b);
    limits(b);
    soundness(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_model_check_reach_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
