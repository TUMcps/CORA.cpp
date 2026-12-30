// test_linear_sys_falsify - linearSys falsify: violations found by linear programs
//
// CORA's example: x' = A x + u with a rotating, stable A, the initial set [9.9, 10.1]^2 and the
// input set [-1, 0]^2 on [0, 1]. An unsafe box around a reachable state is falsified, one far away
// is not, with the robustness of the nearest reachable output; the run returned, simulated on its
// own, has that robustness, and no sampled initial state and input does better (the optimum is
// global); a finer input grid is never worse; a safe set that is too small is falsified, one
// that holds everything is not; a window that holds no grid point gets its centre; the output
// y = C x is checked; a formula violated at the grid points alone is not reported; wrong calls are
// refused.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m
// PROPERTY: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"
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
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The system of CORA's test with B = I, and its problem.
LinearSys rotation() { return LinearSys(Tensor({{-0.7, -2.0}, {2.0, -0.7}}), Tensor::eye(2)); }

FalsifyProblem problem() {
    FalsifyProblem p;
    p.initial_set = Set(Interval(test::vec({9.9, 9.9}), test::vec({10.1, 10.1})));
    p.input_set = Set(Interval(test::vec({-1.0, -1.0}), test::vec({0.0, 0.0})));
    p.t_final = 1.0;
    return p;
}

/// The state of the system at t after the run: the input pieces from the start times tu.
std::vector<double> flow(const LinearSys &sys, const FalsifyRun &run, double t) {
    const Tensor &A = sys.A(), &B = *sys.B();
    std::vector<double> x = run.x0.data();
    const std::vector<double> tu = run.tu.data(), u = run.u.data();
    const auto n = int64_t(x.size());
    for (size_t i = 0; i < tu.size(); ++i) {
        const double a = tu[i], b = i + 1 < tu.size() ? std::min(tu[i + 1], t) : t;
        if (b <= a) {
            continue;
        }
        const Tensor M = Tensor::concat({Tensor::concat({A, B}, -1), A.zeros_like({2, 4})}, -2);
        // x' = A x + B u over [a, b], the input constant
        std::vector<double> uvec(u.begin() + std::ptrdiff_t(i) * 2,
                                 u.begin() + std::ptrdiff_t(i + 1) * 2);
        const Tensor aug = Tensor::from_data({x[0], x[1], uvec[0], uvec[1]}, {4, 1});
        const Tensor E = (M * (b - a)).expm().matmul(aug);
        const std::vector<double> e = E.data();
        x = {e[0], e[1]};
        (void)n;
    }
    return x;
}

/// The robustness of a point to an unsafe box: the largest signed distance over the rows.
double box_robustness(const std::vector<double> &x, const std::vector<double> &lo,
                      const std::vector<double> &hi) {
    double r = -1e300;
    for (size_t i = 0; i < x.size(); ++i) {
        r = std::max({r, x[i] - hi[i], lo[i] - x[i]});
    }
    return r;
}

/// The input pieces drawn from the input set: N values in [-1, 0]^2.
FalsifyRun random_run(Rng &rng, int64_t N) {
    const std::vector<double> x0 = rng.uniform(2, 9.9, 10.1),
                              w = rng.uniform(size_t(2 * N), -1.0, 0.0);
    std::vector<double> tu;
    tu.reserve(size_t(N));
    for (int64_t i = 0; i < N; ++i) {
        tu.push_back(double(i) / double(N));
    }
    return {Tensor::from_data(x0, {2}), Tensor::from_data(w, {N, 2}), Tensor::from_data(tu, {N})};
}

/// Whether the initial state and the inputs of a run without a nominal input lie in their sets,
/// without a tolerance.
bool in_sets(const FalsifyProblem &p, const FalsifyRun &run) {
    return (*p.initial_set)->contains(run.x0.reshape({1, 2}), "exact", 0.0).all() &&
           (*p.input_set)->contains(run.u, "exact", 0.0).all();
}

/// A reachable state is falsified by an unsafe box around it, a far box is not.
void unsafe_box(const std::string &b) {
    const LinearSys sys = rotation();
    FalsifyProblem p = problem();
    FalsifyOptions o;
    o.n_const_inp = 4;
    // the state of the start (10, 10) with the input -0.5 on all of [0, 1]
    FalsifyRun mid;
    mid.x0 = test::vec({10.0, 10.0});
    mid.u = Tensor({{-0.5, -0.5}});
    mid.tu = test::vec({0.0});
    const std::vector<double> y = flow(sys, mid, 1.0);
    const Interval around(test::vec({y[0] - 0.3, y[1] - 0.3}), test::vec({y[0] + 0.3, y[1] + 0.3}));
    const Specification hit = Specification::unsafe_set(Set(around)).with_time(1.0, 1.0);
    const FalsifyResult r = falsify(sys, p, {hit}, o);
    check(r.falsified && r.robustness < 0, b + ": a box around a reachable state is hit");
    check(in_sets(p, r.run), b + ": the counterexample lies in the sets");
    // the run, simulated on its own, has the robustness
    const std::vector<double> end = flow(sys, r.run, 1.0);
    check(std::abs(box_robustness(end, {y[0] - 0.3, y[1] - 0.3}, {y[0] + 0.3, y[1] + 0.3}) -
                   r.robustness) < 1e-6,
          b + ": the run has the robustness of the optimum");
    // a far box is not hit, and the robustness is the least over the runs
    const Interval far(test::vec({100.0, 100.0}), test::vec({101.0, 101.0}));
    const Specification miss = Specification::unsafe_set(Set(far)).with_time(1.0, 1.0);
    const FalsifyResult s = falsify(sys, p, {miss}, o);
    check(!s.falsified && s.robustness > 0, b + ": a far box is not hit");
    Rng rng(4);
    double least = 1e300;
    for (int i = 0; i < 300; ++i) {
        least = std::min(least, box_robustness(flow(sys, random_run(rng, 4), 1.0), {100.0, 100.0},
                                               {101.0, 101.0}));
    }
    check(least >= s.robustness - 1e-6, b + ": no sampled run is below the optimum " +
                                            std::to_string(s.robustness) + " (" +
                                            std::to_string(least) + ")");
    check(std::abs(box_robustness(flow(sys, s.run, 1.0), {100.0, 100.0}, {101.0, 101.0}) -
                   s.robustness) < 1e-6,
          b + ": the run attains the optimum");
    // a finer grid of input intervals is never worse
    o.n_const_inp = 8;
    check(falsify(sys, p, {miss}, o).robustness <= s.robustness + 1e-9,
          b + ": a finer input grid is not worse");
}

/// A safe set that holds everything is not falsified, a small one is; a window without a grid
/// point.
void safe_box_and_windows(const std::string &b) {
    const LinearSys sys = rotation();
    const FalsifyProblem p = problem();
    FalsifyOptions o;
    o.n_const_inp = 4;
    const Interval big(test::vec({-50.0, -50.0}), test::vec({50.0, 50.0}));
    const FalsifyResult safe = falsify(sys, p, {Specification::safe_set(Set(big))}, o);
    check(!safe.falsified && safe.robustness > 0, b + ": a big safe set holds everything");
    const Interval small(test::vec({-0.1, -0.1}), test::vec({0.1, 0.1}));
    const FalsifyResult unsafe = falsify(sys, p, {Specification::safe_set(Set(small))}, o);
    check(unsafe.falsified, b + ": a small safe set is left");
    check(in_sets(p, unsafe.run), b + ": and from within the sets");
    // a window that holds no grid point of the five intervals gets its centre
    const Specification narrow = Specification::unsafe_set(Set(small)).with_time(0.31, 0.33);
    FalsifyOptions five;
    five.n_const_inp = 5;
    const FalsifyResult w = falsify(sys, p, {narrow}, five);
    check(w.robustness < 1e300 && w.robustness > 0, b + ": a window without a grid point");
    const std::vector<double> at = flow(sys, w.run, 0.32);
    check(std::abs(box_robustness(at, {-0.1, -0.1}, {0.1, 0.1}) - w.robustness) < 1e-6,
          b + ": the run has the robustness at the centre of the window");
}

/// The refinement from five intervals converges and stops.
void refinement(const std::string &b) {
    const LinearSys sys = rotation();
    const FalsifyProblem p = problem();
    const Interval far(test::vec({100.0, 100.0}), test::vec({101.0, 101.0}));
    FalsifyOptions o;
    o.max_time = 5;
    const FalsifyResult r = falsify(sys, p, {Specification::unsafe_set(Set(far))}, o);
    check(!r.falsified && r.n_const_inp >= 10, b + ": the grid was refined");
}

/// The output y = C x is checked.
void output_matrix(const std::string &b) {
    const LinearSys sys(Tensor({{-0.7, -2.0}, {2.0, -0.7}}), Tensor::eye(2), Tensor({{1.0, 0.0}}));
    const FalsifyProblem p = problem();
    FalsifyOptions o;
    o.n_const_inp = 4;
    const Interval y1(test::vec({-100.0}), test::vec({100.0}));
    check(!falsify(sys, p, {Specification::safe_set(Set(y1))}, o).falsified,
          b + ": a one-dimensional output within bounds");
    const Interval narrow(test::vec({-0.01}), test::vec({0.01}));
    check(falsify(sys, p, {Specification::safe_set(Set(narrow))}, o).falsified,
          b + ": a one-dimensional output outside bounds");
    check(test::raises(
              [&] {
                  falsify(sys, p,
                          {Specification::safe_set(
                              Set(Interval(test::vec({0.0, 0.0}), test::vec({1.0, 1.0}))))},
                          o);
              },
              Error::dimension_mismatch),
          b + ": a specification of the state's dimension is refused for a 1-D output");
}

/// The initial and input sets in other classes give the robustness of the same box; a subset
/// is never less robust; a class without a linear encoding is refused.
void set_classes(const std::string &b) {
    // the robustness of the interval problem against a far box
    const LinearSys sys = rotation();
    const FalsifyProblem p = problem();
    const Specification far = Specification::unsafe_set(
        Set(Interval(test::vec({100.0, 100.0}), test::vec({101.0, 101.0}))));
    FalsifyOptions o;
    o.n_const_inp = 3;
    const double r = falsify(sys, p, {far}, o).robustness;
    const Interval box(test::vec({9.9, 9.9}), test::vec({10.1, 10.1}));
    // the box as a polytope, a constrained zonotope with a void generator and a bundle
    const ConZonotope cz(test::vec({10.0, 10.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}, {0.05, 0.05}}),
                         Tensor({{0.0, 0.0, 1.0}}), test::vec({0.0}));
    for (const Set &S : std::vector<Set>{Set(Polytope(box)), Set(cz)}) {
        FalsifyProblem q = p;
        q.initial_set = S;
        check(std::abs(falsify(sys, q, {far}, o).robustness - r) < 1e-6,
              b + ": the initial box as a " + S.class_name());
    }
    FalsifyProblem bundle = p;
    const Zonotope U(Interval(test::vec({-1.0, -1.0}), test::vec({0.0, 0.0})));
    bundle.input_set = Set(ZonoBundle({U, U}));
    check(std::abs(falsify(sys, bundle, {far}, o).robustness - r) < 1e-6,
          b + ": the input box as a bundle");
    // the diagonal of the box, a polytope with an equality, is not less robust
    FalsifyProblem diagonal = p;
    diagonal.initial_set = Set(Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}}), test::vec({10.1, -9.9}),
                                        Tensor({{1.0, -1.0}}), test::vec({0.0})));
    check(falsify(sys, diagonal, {far}, o).robustness >= r - 1e-9, b + ": the diagonal");
    // an ellipsoid has no linear encoding
    FalsifyProblem ball = p;
    ball.initial_set = Set(Ellipsoid(test::vec({10.0, 10.0}), Tensor::eye(2) * 0.01));
    check(test::raises([&] { falsify(sys, ball, {far}, o); }, Error::not_supported),
          b + ": an ellipsoid");
}

/// The programs' points lie on the boundary of their sets, where the rounded numbers of slanted
/// sets leave them outside: a counterexample is moved inside and still counts.
void slanted_sets(const std::string &b) {
    const LinearSys sys = rotation();
    FalsifyProblem p = problem();
    const Tensor G({{0.1, 0.03}, {-0.07, 0.11}, {0.013, 0.09}});
    p.initial_set = Set(Zonotope(test::vec({10.0, 10.0}), G));
    p.input_set = Set(Zonotope(test::vec({-0.5, -0.5}), G * 3.0));
    FalsifyOptions o;
    o.n_const_inp = 4;
    const Interval small(test::vec({-0.1, -0.1}), test::vec({0.1, 0.1}));
    for (const double t : {0.25, 0.4, 0.6, 0.75, 1.0}) {
        const FalsifyResult r =
            falsify(sys, p, {Specification::safe_set(Set(small)).with_time(t, t)}, o);
        check(r.falsified && in_sets(p, r.run), b + ": slanted sets, t = " + std::to_string(t));
    }
}

/// A nominal input in two pieces cuts the input intervals; the run attains the robustness.
void nominal_pieces(const std::string &b) {
    // the problem with the nominal input -0.5 on the first half and 0 on the second
    const LinearSys sys = rotation();
    FalsifyProblem p = problem();
    p.input = Tensor({{-0.5, -0.5}, {0.0, 0.0}});
    FalsifyOptions o;
    o.n_const_inp = 3;
    const FalsifyResult r =
        falsify(sys, p,
                {Specification::unsafe_set(
                     Set(Interval(test::vec({100.0, 100.0}), test::vec({101.0, 101.0}))))
                     .with_time(1.0, 1.0)},
                o);
    // the run, simulated on its own, has the robustness at the end of the horizon
    check(std::abs(box_robustness(flow(sys, r.run, 1.0), {100.0, 100.0}, {101.0, 101.0}) -
                   r.robustness) < 1e-6,
          b + ": the run with the nominal pieces attains the optimum");
    check(r.run.tu.numel() >= 4, b + ": the half time cuts an input interval");
    // no time for a refinement: the first grid is the answer
    FalsifyOptions none;
    none.max_time = 0;
    check(falsify(sys, problem(),
                  {Specification::unsafe_set(
                      Set(Interval(test::vec({100.0, 100.0}), test::vec({101.0, 101.0}))))},
                  none)
                  .n_const_inp == 5,
          b + ": no time to refine");
}

/// The simulation of a run decides: it gives the robustness that the simulation of this test gives,
/// for right and for wrong runs, whatever a program said about them.
void replay(const std::string &b) {
    const LinearSys sys = rotation();
    FalsifyProblem p = problem();
    p.input = Tensor({{-0.5, -0.5}, {0.0, 0.0}});
    const std::vector<double> lo{-3.0, -3.0}, hi{2.0, 2.0};
    // an unsafe box at the end, a safe one at the half
    const Set box(Interval(test::vec(lo), test::vec(hi)));
    const FalsifySpec end =
        priv_falsify_spec(Specification::unsafe_set(box).with_time(1.0, 1.0), p.t_start, p.t_final);
    const FalsifySpec half =
        priv_falsify_spec(Specification::safe_set(box).with_time(0.5, 0.5), p.t_start, p.t_final);
    // random runs: nothing of them comes from a program
    const FalsifyGrid grid = priv_falsify_grid(sys, p, 4, {});
    Rng rng(8);
    for (int trial = 0; trial < 5; ++trial) {
        const FalsifyRun run = random_run(rng, 4);
        check(std::abs(priv_falsify_replay(sys, p, run, {end}, grid) -
                       box_robustness(flow(sys, run, 1.0), lo, hi)) < 1e-9,
              b + ": the replay of an unsafe set");
        check(std::abs(priv_falsify_replay(sys, p, run, {half}, grid) +
                       box_robustness(flow(sys, run, 0.5), lo, hi)) < 1e-9,
              b + ": the replay of a safe set");
        check(priv_falsify_replay(sys, p, run, {end, half}, grid) ==
                  std::min(priv_falsify_replay(sys, p, run, {end}, grid),
                           priv_falsify_replay(sys, p, run, {half}, grid)),
              b + ": the least of both");
    }
    check(std::isinf(priv_falsify_replay(sys, p, random_run(rng, 4), {}, grid)),
          b + ": no specification, no robustness");
}

/// A formula that is violated at the grid points alone is not reported.
void formulas_between_the_grid(const std::string &b) {
    // x' = u = 1 from 0: x(t) = t, on the grid 0, 1/4, ..., 1
    const LinearSys sys(Tensor::zeros({1, 1}), Tensor::eye(1));
    FalsifyProblem p;
    p.initial_set = Set(Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})));
    p.input_set = Set(Zonotope(Tensor({1.0}), Tensor::zeros({0, 1})));
    p.t_final = 1;
    FalsifyOptions o;
    o.n_const_inp = 4;
    const StlExpr x = StlExpr::variables("x", 1)[0];
    const StlInterval all(0, 1);
    // F (0.3 < x < 0.45) holds, but no grid point shows it
    const Stl seen = ((x > 0.3) & (x < 0.45)).finally(all);
    const FalsifyResult held = falsify(sys, p, {Specification::logic(seen)}, o);
    check(!held.falsified && held.robustness > 0, b + ": holds between the grid points");
    // F (x > 1.1) is violated everywhere
    const FalsifyResult broken = falsify(sys, p, {Specification::logic((x > 1.1).finally(all))}, o);
    check(broken.falsified && std::abs(broken.robustness + 0.1) < 1e-6,
          b + ": violated between the grid points too");
}

/// Wrong calls are refused.
void refusals(const std::string &b) {
    // a system, a problem and an unsafe box
    const LinearSys sys = rotation();
    FalsifyProblem p = problem();
    const Specification spec =
        Specification::unsafe_set(Set(Interval(test::vec({0.0, 0.0}), test::vec({1.0, 1.0}))));
    // no initial set, no horizon, another algorithm, a custom specification
    FalsifyProblem none = p;
    none.initial_set.reset();
    check(test::raises([&] { falsify(sys, none, {spec}); }, Error::wrong_value),
          b + ": no initial set");
    FalsifyProblem flat = p;
    flat.t_final = 0.0;
    check(test::raises([&] { falsify(sys, flat, {spec}); }, Error::wrong_value),
          b + ": no horizon");
    FalsifyOptions multi;
    multi.algorithm = "bisection";
    check(test::raises([&] { falsify(sys, p, {spec}, multi); }, Error::wrong_value),
          b + ": another algorithm");
    check(
        test::raises(
            [&] { falsify(sys, p, {Specification::custom([](const ContSet &) { return true; })}); },
            Error::not_supported),
        b + ": a custom specification");
    // a negative time, and sets and inputs of other dimensions
    FalsifyOptions negative;
    negative.max_time = -1;
    check(test::raises([&] { falsify(sys, p, {spec}, negative); }, Error::wrong_value),
          b + ": a negative time");
    const Interval cube(test::vec({0.0, 0.0, 0.0}), test::vec({1.0, 1.0, 1.0}));
    FalsifyProblem wide = p;
    wide.initial_set = Set(cube);
    check(test::raises([&] { falsify(sys, wide, {spec}); }, Error::dimension_mismatch),
          b + ": an initial set of another dimension");
    FalsifyProblem wide_u = p;
    wide_u.input_set = Set(cube);
    check(test::raises([&] { falsify(sys, wide_u, {spec}); }, Error::dimension_mismatch),
          b + ": an input set of another dimension");
    FalsifyProblem wide_in = p;
    wide_in.input = test::vec({0.0, 0.0, 0.0});
    check(test::raises([&] { falsify(sys, wide_in, {spec}); }, Error::dimension_mismatch),
          b + ": a nominal input of another dimension");
    // with the checks off the grid is solved as given
    ChecksScope off(false);
    FalsifyOptions o;
    o.n_const_inp = 2;
    check(falsify(sys, p, {spec}, o).n_const_inp == 2, b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        unsafe_box(b);
        safe_box_and_windows(b);
        refinement(b);
        output_matrix(b);
        set_classes(b);
        slanted_sets(b);
        nominal_pieces(b);
        replay(b);
        formulas_between_the_grid(b);
        refusals(b);
        // while results are checked the violations are proved, and the verdicts are the same
        const LinProgCheckScope checked("on");
        const std::string c = b + ", checked";
        unsafe_box(c);
        safe_box_and_windows(c);
        refinement(c);
        output_matrix(c);
        set_classes(c);
        slanted_sets(c);
        nominal_pieces(c);
        replay(c);
        formulas_between_the_grid(c);
    });
    return test::finish("linear_sys falsify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
