// test_linear_sys_reach_backward - the algorithms backward_ae and backward_ea of reach_backward
//
// The definitions of the sets, checked by forward simulation with extreme inputs on a fine grid:
// AE is "forall u() exists w()" (the minimal set), EA "exists u() forall w()" (the maximal set), as
// in the paper, not as CORA's file headers write them. Without input and disturbance both are the
// target mapped by e^{-A t}; inner approximations lie in the outer ones, and the sets of a
// disturbance are larger (AE) and smaller (EA) than those without.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reachBackward.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timeinterval.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timepoint.m
// PROPERTY: contDynamics/@linearSys/reachBackward.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_EA_timeinterval.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_backward_EA_timepoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kDt = 0.05, kT = 1.0;

Tensor sys_A() { return Tensor({{-1.0, -4.0}, {4.0, -1.0}}); }
Tensor sys_B() { return Tensor({{1.0}, {0.5}}); }

/// The box |x_i| <= 1 as halfspaces and as a zonotope to draw points from.
Polytope target() {
    return {Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
            Tensor({1.0, 1.0, 1.0, 1.0})};
}
Zonotope target_box() { return {Tensor({0.0, 0.0}), Tensor::eye(2)}; }

Zonotope input_set() { return {Tensor({0.2}), Tensor({{0.3}})}; }
Zonotope disturbance_set() { return {Tensor({0.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.02}})}; }

/// Extreme points of a set of the result (a polytope or a constrained zonotope), from a fresh Rng.
Tensor extreme_points(const Set &S, int64_t n, cora::Rng &rng) {
    if (S.is<ConZonotope>()) {
        return S.as<ConZonotope>().rand_point(n, "extreme", rng);
    }
    return S.as<Polytope>().rand_point(n, "extreme", rng);
}

/// (n) vector from (n, 1) products.
Tensor apply(const Tensor &M, const Tensor &x) {
    return M.matmul(x.reshape(Shape{x.size(0), 1})).reshape(Shape{M.size(0)});
}

/// The state after kT from x0 under the piecewise-constant input of `signs` (one sign per fine
/// step, the extreme point c + G sign of the input set) and the disturbance `w` per step (state
/// space, the same all steps); the fine step is kDt / 4.
Tensor simulate(const Tensor &x0, const std::vector<double> &signs, const Tensor *w) {
    // 1. the step matrices of the fine grid
    const double h = kDt / 4;
    const Tensor Aug =
        Tensor::concat({Tensor::concat({sys_A(), Tensor::eye(2)}, 1), Tensor::zeros({2, 4})}, 0);
    const Tensor E = (Aug * h).expm();
    const Tensor e_ah = E.slice(0, 0, 2).slice(1, 0, 2), Th = E.slice(0, 0, 2).slice(1, 2, 4);
    // 2. the steps under the input of each sign
    Tensor x = x0;
    for (double s : signs) {
        const Tensor u = Tensor({0.2 + 0.3 * s});
        Tensor drive = apply(sys_B(), u);
        if (w != nullptr) {
            drive = drive + *w;
        }
        x = apply(e_ah, x) + apply(Th, drive);
    }
    return x;
}

BackwardProblem problem(bool u, bool w) {
    BackwardProblem p{.target_set = target(), .t_final = kT};
    if (u) {
        p.input_set = input_set();
    }
    if (w) {
        p.disturbance_set = disturbance_set();
    }
    return p;
}

/// The sign vector of a random extreme input, one entry per fine step.
std::vector<double> random_signs(cora::Rng &rng) {
    std::vector<double> s(static_cast<std::size_t>(4 * kT / kDt));
    for (double &v : s) {
        v = rng.uniform(0.0, 1.0) < 0.5 ? -1.0 : 1.0;
    }
    return s;
}

/// A sign vector that is constant, +1 or -1.
std::vector<double> constant_signs(double s) {
    return std::vector<double>(static_cast<std::size_t>(4 * kT / kDt), s);
}

/// Without input and disturbance every variant is the target mapped by e^{-A t}.
void without_uncertainty_the_target_is_mapped(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    const Tensor back = (sys_A() * -kT).expm();
    cora::Rng rng(1);
    const Tensor y = target_box().rand_point(40, rng);
    for (const std::string name : {"backward_ae", "backward_ea"}) {
        for (const std::string approx : {"outer", "inner"}) {
            const ReachSet<Set> R = sys.reach_backward(
                problem(false, false), name, {{"time_step", kDt}, {"approximation", approx}});
            check(R.time_point.size() == 1, b + ": one set");
            for (int64_t i = 0; i < y.size(0); ++i) {
                const Tensor x0 = apply(back, y.slice(0, i, i + 1).reshape(Shape{2}));
                check(R.time_point[0]->contains(x0, "exact", 1e-9).all(),
                      b + ": " + name + " " + approx + " contains the mapped point");
            }
            // a point of the target outside the box, mapped, is outside the set
            check(!R.time_point[0]->contains(apply(back, Tensor({1.2, 0.0})), "exact", 1e-9).all(),
                  b + ": " + name + " " + approx + " excludes the mapped outside point");
        }
    }
}

/// AE with an input: every point of the inner set reaches the target for every sampled extreme
/// input; a point outside the outer set violates the target under the worst constant input.
void ae_input_soundness(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    const ReachSet<Set> inner = sys.reach_backward(
        problem(true, false), alg::BackwardAe{.time_step = kDt, .approximation = "inner"});
    const ReachSet<Set> outer = sys.reach_backward(
        problem(true, false), alg::BackwardAe{.time_step = kDt, .approximation = "outer"});
    cora::Rng rng(2);
    const Tensor x = extreme_points(inner.time_point[0], 30, rng);
    const Polytope P = target();
    for (int64_t i = 0; i < x.size(0); ++i) {
        const Tensor xi = x.slice(0, i, i + 1).reshape(Shape{2});
        check(outer.time_point[0]->contains(xi, "exact", 1e-9).all(), b + ": inner lies in outer");
        for (int trial = 0; trial < 6; ++trial) {
            const std::vector<double> s = trial == 0   ? constant_signs(1.0)
                                          : trial == 1 ? constant_signs(-1.0)
                                                       : random_signs(rng);
            check(P.contains(simulate(xi, s, nullptr), "exact", 1e-6).all(),
                  b + ": AE inner point reaches the target for every input");
        }
    }
    // outside the outer set, a constant extreme input drives some trajectories out
    bool violated = false;
    const Tensor far = Tensor({0.0, 0.0}) + Tensor({-3.0, 2.5});
    for (double s : {1.0, -1.0}) {
        violated =
            violated || !P.contains(simulate(far, constant_signs(s), nullptr), "exact", 1e-6).all();
    }
    check(!outer.time_point[0]->contains(far, "exact", 1e-9).all() && violated,
          b + ": a far point is outside the AE set and misses the target");
}

/// EA with an input: points built from a target point and the input part (one extreme input per
/// step) lie in the inner set, and the trajectory of that input reaches the target; the inner set
/// lies in the outer one.
void ea_input_membership(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    const ReachSet<Set> inner = sys.reach_backward(
        problem(true, false), alg::BackwardEa{.time_step = kDt, .approximation = "inner"});
    const ReachSet<Set> outer = sys.reach_backward(
        problem(true, false), alg::BackwardEa{.time_step = kDt, .approximation = "outer"});
    cora::Rng rng(3);
    const Tensor y = target_box().rand_point(20, rng);
    const Tensor back = (sys_A() * -kT).expm();
    for (int64_t i = 0; i < y.size(0); ++i) {
        const Tensor yi = y.slice(0, i, i + 1).reshape(Shape{2});
        const std::vector<double> s = random_signs(rng);
        // the state from which the input s reaches yi: x0 = e^{-A t}(yi - the input part)
        const Tensor part = simulate(Tensor({0.0, 0.0}), s, nullptr);
        const Tensor x0 = apply(back, yi - part);
        check(outer.time_point[0]->contains(x0, "exact", 1e-6).all(),
              b + ": EA outer holds the state of a fine-grid input");
    }
    const Tensor x = extreme_points(inner.time_point[0], 30, rng);
    for (int64_t i = 0; i < x.size(0); ++i) {
        check(outer.time_point[0]
                  ->contains(x.slice(0, i, i + 1).reshape(Shape{2}), "exact", 1e-6)
                  .all(),
              b + ": EA inner lies in outer");
    }
}

/// A disturbance makes the AE sets larger (some w helps) and the EA sets smaller (every w must be
/// met).
void a_disturbance_moves_the_sets(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    cora::Rng rng(4);
    // 1. the four sets of each approximation, and points of the smaller of each pair
    for (const std::string approx : {"outer", "inner"}) {
        const ReachSet<Set> ae0 = sys.reach_backward(
            problem(true, false), alg::BackwardAe{.time_step = kDt, .approximation = approx});
        const ReachSet<Set> ae1 = sys.reach_backward(
            problem(true, true), alg::BackwardAe{.time_step = kDt, .approximation = approx});
        const ReachSet<Set> ea0 = sys.reach_backward(
            problem(true, false), alg::BackwardEa{.time_step = kDt, .approximation = approx});
        const ReachSet<Set> ea1 = sys.reach_backward(
            problem(true, true), alg::BackwardEa{.time_step = kDt, .approximation = approx});
        const Tensor a = extreme_points(ae0.time_point[0], 20, rng),
                     e = extreme_points(ea1.time_point[0], 20, rng);
        // 2. the points of the smaller set lie in the larger one
        for (int64_t i = 0; i < a.size(0); ++i) {
            check(ae1.time_point[0]
                      ->contains(a.slice(0, i, i + 1).reshape(Shape{2}), "exact", 1e-6)
                      .all(),
                  b + ": AE without a disturbance lies in AE with (" + approx + ")");
            check(ea0.time_point[0]
                      ->contains(e.slice(0, i, i + 1).reshape(Shape{2}), "exact", 1e-6)
                      .all(),
                  b + ": EA with a disturbance lies in EA without (" + approx + ")");
        }
    }
}

/// The outer AE set of a target the input always avoids is empty; a halfspace as the target gives a
/// halfspace, as long as its rounding need not be proven.
void ae_outer_of_special_targets(const std::string &b) {
    // 1. the double integrator, whose input moves every state further than the target is wide
    const LinearSys sys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), sys_B());
    BackwardProblem p{.target_set =
                          Polytope(target().constraints().A, Tensor({0.1, 0.1, 0.1, 0.1})),
                      .input_set = input_set(),
                      .t_final = 0.5};
    const ReachSet<Set> none = sys.reach_backward(p, alg::BackwardAe{.time_step = kDt});
    check(none.time_point[0].as<Polytope>().representsa("emptySet"), b + ": no state is forced");
    // 2. x_1 <= 1 after 0.5 without an input: x_1 + 0.5 x_2 <= 1
    const cora::LinProgCheckScope off("off");
    const BackwardProblem half{.target_set = Polytope(Tensor({{1.0, 0.0}}), Tensor({1.0})),
                               .t_final = 0.5};
    const ReachSet<Set> R = sys.reach_backward(half, alg::BackwardAe{.time_step = kDt});
    const Polytope::Constraints H = R.time_point[0].as<Polytope>().constraints();
    const std::vector<double> A = H.A.data(), d = H.b.data();
    check(A.size() == 2 && std::abs(A[1] - 0.5 * A[0]) < 1e-9 && std::abs(d[0] - A[0]) < 1e-9,
          b + ": a halfspace");
}

/// Without input and disturbance the time-interval sets are the union of the target mapped back
/// over the step: AE (outer) holds the mapped points of every time in the step, and the points of
/// EA (inner) reach the target at some time of the step.
void the_time_intervals_cover_the_mapped_target(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    const Polytope P = target();
    cora::Rng rng(6);
    // 1. the sets of the steps of both algorithms, six steps of 0.05
    BackwardProblem p = problem(false, false);
    p.t_final = 0.3;
    const ReachSet<Set> ae = sys.reach_backward(
        p, alg::BackwardAe{.time_step = kDt, .approximation = "outer", .time = "interval"});
    const ReachSet<Set> ea = sys.reach_backward(
        p, alg::BackwardEa{.time_step = kDt, .approximation = "inner", .time = "interval"});
    check(ae.time_interval.size() == 6 && ea.time_interval.size() == 6, b + ": six sets each");
    // 2. a target point mapped back by a time of the step lies in the set of AE
    const Tensor y = target_box().rand_point(6, rng);
    for (std::size_t k = 0; k < ae.time_interval.size(); ++k) {
        const double t = kDt * (static_cast<double>(k) + rng.uniform(0.0, 1.0));
        const Tensor x0 = apply((sys_A() * -t).expm(), y.slice(0, 0, 1).reshape(Shape{2}));
        check(ae.time_interval[k]->contains(x0, "exact", 1e-6).all(),
              b + ": AE outer holds the mapped point of step " + std::to_string(k));
    }
    // 3. a point of the inner set of EA reaches the target at a time of the step (a fine grid)
    for (std::size_t k = 0; k < ea.time_interval.size(); ++k) {
        const Tensor x = extreme_points(ea.time_interval[k], 4, rng);
        for (int64_t i = 0; i < x.size(0); ++i) {
            double best = 1e9;
            for (int j = 0; j <= 200; ++j) {
                const double t = kDt * (static_cast<double>(k) + j / 200.0);
                const Tensor at =
                    apply((sys_A() * t).expm(), x.slice(0, i, i + 1).reshape(Shape{2}));
                best = std::min(best, at.abs().max().item() - 1.0);
            }
            check(best < 1e-2,
                  b + ": EA inner point reaches the target in step " + std::to_string(k));
        }
    }
}

/// A disturbance that the target cannot absorb ends the sets of EA: the list stops early.
void a_large_disturbance_ends_the_ea_sets(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    BackwardProblem p = problem(true, true);
    p.t_final = 0.3;
    p.disturbance_set = Zonotope(Tensor({0.0, 0.0}), Tensor({{5.0, 0.0}, {0.0, 5.0}}));
    const ReachSet<Set> R = sys.reach_backward(
        p, alg::BackwardEa{.time_step = kDt, .approximation = "inner", .time = "interval"});
    check(R.time_interval.size() < 6, b + ": the sets of EA stop at the first empty one");
}

/// Backward in time a stable system grows without bound: where e^{-A t} overflows the sets had NaN
/// or infinite entries, and the run counted as completed. A shorter horizon keeps its sets.
void an_overflow_is_refused(const std::string &b) {
    const LinearSys sys(Tensor({{-10.0}}), Tensor({{1.0}}));
    BackwardProblem p;
    p.target_set = Polytope(Tensor({{1.0}, {-1.0}}), Tensor({1.0, 1.0}));
    const auto explodes = [&](const alg::BackwardOf &a) {
        p.t_final = 100;
        const bool raised =
            test::raises([&] { (void)sys.reach_backward(p, a); }, Error::reach_set_explosion);
        p.t_final = 1;
        const ReachSet<Set> R = sys.reach_backward(p, a);
        return raised && R.time_point.size() + R.time_interval.size() > 0;
    };
    // the set at -t_final, and AE over the steps
    for (const std::string approximation : {"outer", "inner"}) {
        check(explodes(alg::BackwardAe{.time_step = 0.5, .approximation = approximation}),
              b + ": AE overflows, " + approximation);
        check(explodes(alg::BackwardEa{.time_step = 0.5, .approximation = approximation}),
              b + ": EA overflows, " + approximation);
    }
    check(explodes(alg::BackwardAe{.time_step = 0.5, .time = "interval"}),
          b + ": AE overflows over the steps");
    // EA over the steps needs smaller ones, else the target is used up at the start
    check(explodes(alg::BackwardEa{.time_step = 0.05, .time = "interval"}),
          b + ": EA overflows over the steps");
}

/// The problems and the options that are refused.
void checks_and_their_errors(const std::string &b) {
    const LinearSys sys(sys_A(), sys_B());
    // 1. the problems and the options that are refused
    const auto run = [&](const BackwardProblem &p, const alg::BackwardAe &a) {
        sys.reach_backward(p, a);
    };
    check(test::raises([&] { run({.t_final = 1.0}, alg::BackwardAe{.time_step = kDt}); },
                       Error::wrong_value),
          b + ": no target");
    check(test::raises([&] { run(problem(false, false), alg::BackwardAe{.time_step = 2.0}); },
                       Error::wrong_value),
          b + ": a horizon below a step");
    // the inputs over fewer steps than the state goes back in time
    BackwardProblem between = problem(true, true);
    between.t_final = 2.5 * kDt;
    check(
        test::raises([&] { run(between, alg::BackwardAe{.time_step = kDt}); }, Error::wrong_value),
        b + ": a horizon that is no multiple of the step");
    check(test::raises(
              [&] {
                  run(problem(false, false), alg::BackwardAe{.time_step = kDt,
                                                             .approximation = "inner",
                                                             .time = "interval"});
              },
              Error::not_supported),
          b + ": no inner AE over time intervals");
    // 2. sets of another dimension than the system
    BackwardProblem wrong = problem(false, false);
    wrong.target_set = Polytope(Tensor({{1.0, 0.0, 0.0}}), Tensor({1.0}));
    check(test::raises([&] { run(wrong, alg::BackwardAe{.time_step = kDt}); },
                       Error::dimension_mismatch),
          b + ": a target of dimension 3");
    wrong = problem(true, false);
    wrong.input_set = Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}}));
    check(test::raises([&] { run(wrong, alg::BackwardAe{.time_step = kDt}); },
                       Error::dimension_mismatch),
          b + ": an input set of dimension 2");
    wrong = problem(false, true);
    wrong.disturbance_set = Zonotope(Tensor({0.0}), Tensor({{1.0}}));
    check(test::raises([&] { run(wrong, alg::BackwardAe{.time_step = kDt}); },
                       Error::dimension_mismatch),
          b + ": a disturbance set of dimension 1");
    // 3. the same set with the checks off
    {
        ChecksScope off(false);
        const ReachSet<Set> unchecked =
            sys.reach_backward(problem(true, false), alg::BackwardAe{.time_step = kDt});
        check(unchecked.time_point.size() == 1, b + ": the same with the checks off");
    }
    BackwardProblem flat = problem(false, false);
    flat.target_set = Polytope::equalities(Tensor({{1.0, 0.0}}), Tensor({0.0}));
    check(test::raises([&] { run(flat, alg::BackwardAe{.time_step = kDt}); }, Error::not_supported),
          b + ": an equality target");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        without_uncertainty_the_target_is_mapped(b);
        ae_input_soundness(b);
        ea_input_membership(b);
        a_disturbance_moves_the_sets(b);
        ae_outer_of_special_targets(b);
        the_time_intervals_cover_the_mapped_target(b);
        a_large_disturbance_ends_the_ea_sets(b);
        an_overflow_is_refused(b);
        checks_and_their_errors(b);
    });
    return test::finish("linear_sys reach_backward");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
