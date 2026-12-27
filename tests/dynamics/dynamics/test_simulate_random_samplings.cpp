// test_simulate_random_samplings - the samplings standard, gaussian and rrt of simulate_random
//
// Seeded properties of the samplings of CORA's simulateRandom, for a linear and a nonlinear
// system: the start points and the inputs lie in their sets, the extreme ones at their corners,
// the input is piecewise constant, the runs stay in the reachable set at the steps, the chi-squared
// quantile matches MATLAB's chi2inv, and the same seed repeats the runs.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@contDynamics/private/priv_simulateStandard.m
// PROPERTY: contDynamics/@contDynamics/private/priv_simulateGaussian.m
// PROPERTY: contDynamics/@contDynamics/private/priv_simulateRRT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/random_gaussian.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_chi2_quantile.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box [-1, 1] x [-1, 1] around (1, 0).
Zonotope box_x0() { return Zonotope(Tensor({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})); }

/// The input box [-0.1, 0.1]^2 around (0.2, 0).
Zonotope box_u() { return Zonotope(Tensor({0.2, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})); }

/// A damped rotation with an input per state.
LinearSys rotation() {
    return LinearSys(Tensor({{-0.2, 1.0}, {-1.0, -0.2}}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
}

/// x' = u: the increments show the inputs.
LinearSys integrator() {
    return LinearSys(Tensor({{0.0, 0.0}, {0.0, 0.0}}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
}

/// A damped pendulum with an input on the velocity.
NonlinearSys pendulum() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1] + u[0], -sin(x[0]) - 0.3 * x[1] + u[1]};
        },
        2, 2);
}

/// Whether every row of P (N, n) lies in the set, up to tol.
bool all_in(const ContSet &S, const Tensor &P, double tol = 1e-9) {
    return S.contains(P, "exact", tol).all();
}

/// Whether row r of P (N, 2) is a corner of the box c +- r.
bool is_corner(const std::vector<double> &P, std::size_t r, double c0, double c1, double rad) {
    return std::abs(std::abs(P[2 * r] - c0) - rad) < 1e-12 &&
           std::abs(std::abs(P[2 * r + 1] - c1) - rad) < 1e-12;
}

/// Whether every run lies at every step in the reachable set of the same system and step.
template <class Sys, class ReachAlg>
bool in_reach(const Sys &sys, const Trajectory &T, double step, const ReachAlg &alg,
              const ReachProblem<> &problem, double tol) {
    const ReachSet<> R = sys.reach(problem, alg);
    const std::vector<Tensor> points = T.points();
    const std::vector<double> &t = T.t();
    // each point at a step of the sets, inside the set of that step
    bool ok = !points.empty();
    for (std::size_t k = 0; k < points.size(); ++k) {
        const auto j = std::size_t(std::llround(t[k] / step));
        ok = ok && std::abs(t[k] - double(j) * step) < 1e-9 && j < R.time_point.size() &&
             all_in(R.time_point[j], points[k], tol);
    }
    return ok;
}

/// standard: the first ceil(frac_vert N) start points are corners, every start point and input
/// lies in its set, the extreme inputs are corners and constant on each piece.
void standard_points_and_pieces(const std::string &b) {
    // the start points
    cora::Rng rng(11);
    const Trajectory T = rotation().simulate_random(
        {.initial_set = box_x0(), .input_set = box_u(), .t_final = 1.0},
        alg::RandomStandard{.time_step = 0.1, .frac_vert = 0.5}, 10, rng);
    const std::vector<double> x0 = T.points()[0].data();
    // the first five are corners of the box, a later one not
    bool corners = true;
    for (std::size_t r = 0; r < 5; ++r) {
        corners = corners && is_corner(x0, r, 1.0, 0.0, 1.0);
    }
    check(corners, b + ": the first half of the start points are corners");
    check(!is_corner(x0, 9, 1.0, 0.0, 1.0), b + ": a later start point is inside");
    check(all_in(box_x0(), T.points()[0]), b + ": the start points lie in the initial set");
    check(T.points().size() == 11, b + ": the steps of the sampling");
    // the pieces of x' = u: the increments are the inputs, constant per piece, corners first
    cora::Rng rng2(12);
    const Trajectory I = integrator().simulate_random(
        {.initial_set = Zonotope(Tensor({0.0, 0.0}), Tensor({{0.0, 0.0}})),
         .input_set = box_u(),
         .t_final = 1.0},
        alg::RandomStandard{.time_step = 0.125, .frac_inp_vert = 0.5, .nr_const_inp = 4}, 6, rng2);
    const std::vector<Tensor> p = I.points();
    check(p.size() == 9, b + ": four pieces of two steps");
    // per piece: the increments of its two steps, corners for the first runs
    bool constant = true, inside = true, corner = true;
    for (std::size_t piece = 0; piece < 4; ++piece) {
        const Tensor u1 = (p[2 * piece + 1] - p[2 * piece]) * 8.0;
        const Tensor u2 = (p[2 * piece + 2] - p[2 * piece + 1]) * 8.0;
        constant = constant && test::close(u1, u2, 1e-9);
        inside = inside && all_in(box_u(), u1, 1e-9);
        const std::vector<double> u = u1.data();
        for (std::size_t r = 0; r < 3; ++r) {
            corner = corner && std::abs(std::abs(u[2 * r] - 0.2) - 0.1) < 1e-9 &&
                     std::abs(std::abs(u[2 * r + 1]) - 0.1) < 1e-9;
        }
    }
    check(constant, b + ": the input is constant on each piece");
    check(inside, b + ": the inputs lie in the input set");
    check(corner, b + ": the first frac_inp_vert * N runs take corners of the input set");
}

/// The runs of each sampling lie in the reachable set of the same system, sampled at its steps.
void runs_in_the_reachable_set(const std::string &b) {
    const ReachProblem<> problem{.initial_set = box_x0(), .input_set = box_u(), .t_final = 1.0};
    const alg::Standard reach{.time_step = 0.1};
    cora::Rng rng(21);
    check(in_reach(rotation(),
                   rotation().simulate_random(
                       problem, alg::RandomStandard{.time_step = 0.1, .frac_vert = 0.3}, 20, rng),
                   0.1, reach, problem, 1e-9),
          b + ": standard runs of the linear system lie in its reachable set");
    check(in_reach(
              rotation(),
              rotation().simulate_random(problem, alg::RandomGaussian{.time_step = 0.1}, 20, rng),
              0.1, reach, problem, 1e-9),
          b + ": gaussian runs of the linear system lie in its reachable set");
    check(in_reach(rotation(),
                   rotation().simulate_random(problem, alg::RandomRrt{.reach_step = 0.1}, 20, rng),
                   0.1, reach, problem, 1e-9),
          b + ": rrt runs of the linear system lie in its reachable set");
    // the nonlinear system, from a smaller initial set
    const Zonotope X0(Tensor({0.5, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    const Zonotope U(Tensor({0.0, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.02}}));
    const ReachProblem<> nl{.initial_set = X0, .input_set = U, .t_final = 0.5};
    const alg::Linearization lin{.time_step = 0.05};
    check(in_reach(pendulum(),
                   pendulum().simulate_random(
                       nl, alg::RandomStandard{.time_step = 0.05, .frac_vert = 0.5}, 10, rng),
                   0.05, lin, nl, 1e-9),
          b + ": standard runs of the nonlinear system lie in its reachable set");
    check(in_reach(pendulum(),
                   pendulum().simulate_random(nl, alg::RandomGaussian{.time_step = 0.05}, 10, rng),
                   0.05, lin, nl, 1e-9),
          b + ": gaussian runs of the nonlinear system lie in its reachable set");
    check(in_reach(pendulum(),
                   pendulum().simulate_random(nl, alg::RandomRrt{.reach_step = 0.05}, 10, rng),
                   0.05, lin, nl, 1e-9),
          b + ": rrt runs of the nonlinear system lie in its reachable set");
}

/// gaussian: the draws lie in their sets (an ellipsoid and an interval too), the same seed repeats
/// them, and the chi-squared quantile is MATLAB's chi2inv.
void gaussian_draws(const std::string &b) {
    cora::Rng first(31), second(31);
    const ReachProblem<sets::Set> problem{
        .initial_set = Set(Ellipsoid(Tensor({1.0, 0.0}), Tensor({{0.5, 0.1}, {0.1, 0.2}}))),
        .input_set = box_u(),
        .t_final = 0.5};
    const Trajectory a = rotation().simulate_random(
        problem, alg::RandomGaussian{.time_step = 0.1, .p_conf = 0.9, .nr_const_inp = 2}, 50,
        first);
    const Trajectory c = rotation().simulate_random(
        problem, alg::RandomGaussian{.time_step = 0.1, .p_conf = 0.9, .nr_const_inp = 2}, 50,
        second);
    check(test::close(a.points().back(), c.points().back(), 0.0), b + ": the same seed repeats");
    check(all_in(*problem.initial_set.value(), a.points()[0]),
          b + ": the start points lie in the ellipsoid");
    cora::Rng rng(32);
    const Interval box(test::vec({-1.0, 2.0}), test::vec({1.0, 3.0}));
    check(all_in(box, Set(box)->rand_point_gaussian(100, 0.5, rng)),
          b + ": the draws in an interval lie in it");
    // a point repeats itself
    const Zonotope point(Tensor({1.0, 2.0}), Tensor({{0.0, 0.0}}));
    check(test::close(Set(point)->rand_point_gaussian(3, 0.8, rng),
                      Tensor({{1.0, 2.0}, {1.0, 2.0}, {1.0, 2.0}}), 0.0),
          b + ": a point repeats");
    // the values of scipy.stats.chi2.ppf (as MATLAB's chi2inv; MATLAB is not installed here)
    check(std::abs(sets::priv_chi2_quantile(0.8, 2) - 3.218875824868201) < 1e-12 &&
              std::abs(sets::priv_chi2_quantile(0.95, 1) - 3.841458820694124) < 1e-12 &&
              std::abs(sets::priv_chi2_quantile(0.7, 5) - 6.0644299841549) < 1e-12 &&
              std::abs(sets::priv_chi2_quantile(0.01, 30) - 14.953456528455435) < 1e-11,
          b + ": the chi-squared quantile is chi2inv");
}

/// rrt: the runs are sampled at the steps of the reachable set, start at corners with vert_samp,
/// and the same seed repeats them.
void rrt_tree(const std::string &b) {
    const ReachProblem<sets::Set> problem{
        .initial_set = Set(Interval(test::vec({0.0, -1.0}), test::vec({2.0, 1.0}))),
        .input_set = box_u(),
        .t_final = 0.5};
    cora::Rng first(41), second(41);
    const Trajectory a = rotation().simulate_random(
        problem, alg::RandomRrt{.reach_step = 0.1, .stretch_fac = 1.2}, 8, first);
    const Trajectory c = rotation().simulate_random(
        problem, alg::RandomRrt{.reach_step = 0.1, .stretch_fac = 1.2}, 8, second);
    check(a.points().size() == 6 && std::abs(a.t().back() - 0.5) < 1e-12,
          b + ": one point per step of the reachable set");
    check(test::close(a.points().back(), c.points().back(), 0.0), b + ": the same seed repeats");
    // with vert_samp the roots are corners
    const std::vector<double> x0 = a.points()[0].data();
    bool corners = true;
    for (std::size_t r = 0; r < 8; ++r) {
        corners = corners && is_corner(x0, r, 1.0, 0.0, 1.0);
    }
    check(corners, b + ": with vert_samp the roots are corners of the initial set");
    // without vert_samp the roots are inside
    cora::Rng rng(42);
    const Trajectory d = rotation().simulate_random(
        problem, alg::RandomRrt{.reach_step = 0.1, .vert_samp = false}, 8, rng);
    check(all_in(*problem.initial_set.value(), d.points()[0]) &&
              !is_corner(d.points()[0].data(), 0, 1.0, 0.0, 1.0),
          b + ": without vert_samp the roots lie inside");
}

/// The samplings by name, and what they refuse.
void by_name_and_refusals() {
    const ReachProblem<sets::Set> problem{
        .initial_set = Set(box_x0()), .input_set = box_u(), .t_final = 0.5};
    cora::Rng rng(51);
    // by name with options
    check(rotation()
                  .simulate_random(problem, "standard", 4, rng,
                                   {{"time_step", 0.1}, {"frac_vert", 1.0}})
                  .points()
                  .size() == 6,
          "standard by name");
    check(pendulum()
                  .simulate_random(problem, "gaussian", 4, rng, {{"time_step", 0.1}})
                  .points()
                  .size() == 6,
          "gaussian by name");
    // the options out of their ranges
    check(test::raises(
              [&] {
                  rotation().simulate_random(problem, alg::RandomStandard{.frac_vert = 2.0}, 4,
                                             rng);
              },
              Error::wrong_value),
          "frac_vert above 1 is refused");
    check(test::raises(
              [&] {
                  rotation().simulate_random(problem, alg::RandomGaussian{.p_conf = 1.0}, 4, rng);
              },
              Error::wrong_value),
          "p_conf of 1 is refused");
    check(test::raises([&] { rotation().simulate_random(problem, alg::RandomRrt{}, 4, rng); },
                       Error::wrong_value),
          "rrt without reach_step is refused");
    // a class without extreme points or an ellipsoid is refused
    const Polytope P(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                     Tensor({1.0, 1.0, 1.0, 1.0}));
    check(test::raises(
              [&] {
                  rotation().simulate_random(
                      {.initial_set = Set(PolyZonotope(Zonotope(P))), .t_final = 0.5},
                      alg::RandomGaussian{}, 4, rng);
              },
              Error::not_supported),
          "normal draws in a polynomial zonotope are refused");
    check(test::raises(
              [&] {
                  rotation().simulate_random({.initial_set = Set(P), .t_final = 0.5},
                                             alg::RandomRrt{.reach_step = 0.1}, 4, rng);
              },
              Error::not_supported),
          "rrt from a polytope is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        standard_points_and_pieces(b);
        gaussian_draws(b);
        rrt_tree(b);
    });
    runs_in_the_reachable_set("host");
    by_name_and_refusals();
    return test::finish("simulate_random samplings");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
