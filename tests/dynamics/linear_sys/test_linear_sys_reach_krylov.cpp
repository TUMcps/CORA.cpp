// test_linear_sys_reach_krylov - linear_sys reach with alg::Krylov: a 1-D flow by hand, agreement
//
// with alg::Standard on a heat grid, enclosure of trajectories (constant inputs), a sparse A,
// states that decay below the normal doubles, checks

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_krylov.m
// CORA: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// CORA: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m
// CORA: contDynamics/@linearSys/private/priv_krylov_R_uTrans.m
// CORA: contDynamics/@linearSys/private/priv_inputSolution_Krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_testing.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using namespace test::lin;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The heat equation on a k x k x k grid with insulated sides (a 7-point stencil), sparse.
SparseMatrix heat_grid(int64_t k) {
    std::vector<int64_t> rows, cols;
    std::vector<double> vals;
    const int64_t n = k * k * k;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t coord[3] = {i % k, (i / k) % k, i / (k * k)};
        const int64_t stride[3] = {1, k, k * k};
        double diag = 0;
        // a neighbor on each side that is inside the grid
        for (int d = 0; d < 3; ++d) {
            for (const int64_t s : {-1, 1}) {
                const int64_t q = coord[d] + s;
                if (q < 0 || q >= k) {
                    continue;
                }
                rows.push_back(i);
                cols.push_back(i + s * stride[d]);
                vals.push_back(0.5);
                diag -= 0.5;
            }
        }
        rows.push_back(i);
        cols.push_back(i);
        vals.push_back(diag - 0.1); // a little loss everywhere, so the flow decays
    }
    return {n, n, rows, cols, vals};
}

/// x' = -x from 1 + [-0.5, 0.5]: the subspaces are one-dimensional and exact, so the time point
/// k is e^{-k dt} times the start, up to rounding.
void flow_in_one_dimension() {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{0.0}}));
    const Zonotope R0(Tensor({1.0}), Tensor({{0.5}}));
    const double dt = 0.1;
    const ReachSet<> R =
        sys.reach({.initial_set = R0, .t_final = 1.0}, alg::Krylov{.time_step = dt});
    check(R.time_point.size() == 11 && R.time_interval.size() == 10, "krylov: 10 steps");
    for (size_t k = 0; k < R.time_point.size(); ++k) {
        const double e = std::exp(-double(k) * dt);
        const Interval I = R.time_point[k].interval();
        check(std::abs(I.inf().item() - 0.5 * e) < 1e-12 &&
                  std::abs(I.sup().item() - 1.5 * e) < 1e-12,
              "krylov: time point " + std::to_string(k) + " is e^{-t} R0");
    }
    // the step's enclosure spans both of its time points
    const Interval first = R.time_interval[0].interval();
    check(first.inf().item() <= 0.5 * std::exp(-dt) && first.sup().item() >= 1.5,
          "krylov: the first step's enclosure");
}

/// With a callback, reach passes each step's time-interval set to it and stores nothing: the
/// sets are those of the call without it.
void callback_receives_the_time_intervals() {
    const LinearSys sys(heat_grid(3), Tensor::zeros({27, 1}), Tensor::eye(27));
    const Zonotope R0(Tensor::ones({27}), Tensor::eye(27) * 0.1);
    const ReachProblem<> problem{.initial_set = R0, .t_final = 0.3};
    const alg::Krylov krylov{.time_step = 0.1, .zonotope_order = 2};
    const ReachSet<> kept = sys.reach(problem, krylov);
    std::vector<Zonotope> seen;
    const ReachSet<> none =
        sys.reach(problem, krylov, [&](const Zonotope &Z) { seen.push_back(Z); });
    check(none.time_interval.empty() && none.time_point.empty(), "krylov callback: nothing stored");
    check(seen.size() == kept.time_interval.size(), "krylov callback: one set per step");
    for (size_t k = 0; k < seen.size(); ++k) {
        const Interval a = seen[k].interval(), b = kept.time_interval[k].interval();
        check(a.inf().data() == b.inf().data() && a.sup().data() == b.sup().data(),
              "krylov callback: step " + std::to_string(k) + " equals the stored set");
    }
}

/// On a 4 x 4 x 4 heat grid (n = 64), with subspaces accurate to eps, the output time
/// points agree with those of alg::Standard; the sparse and the dense A give the same sets.
void agrees_with_standard() {
    const SparseMatrix A = heat_grid(4);
    const int64_t n = A.rows();
    cora::Rng rng(5);
    const Zonotope R0 = Zonotope::generate_random(rng, n, std::nullopt, 3);
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(2, n);
    C(0, 0) = 1.0;
    C(1, 21) = 1.0;
    // the same system with a sparse and a dense A, and alg::Standard's outputs
    const Tensor B = Tensor::zeros({n, 1});
    const LinearSys sparse(A, B, tensor_of(C)), dense(A.dense(), B, tensor_of(C));
    const alg::Krylov krylov{.time_step = 0.05, .zonotope_order = 200};
    const ReachSet<> Rk = sparse.reach({.initial_set = R0, .t_final = 1.0}, krylov);
    const ReachSet<> Rd = dense.reach({.initial_set = R0, .t_final = 1.0}, krylov);
    const ReachSet<> Rs = dense.output_set(
        dense.reach({.initial_set = R0, .t_final = 1.0}, alg::Standard{.time_step = 0.05}));
    // the largest gap to the standard algorithm, and between the sparse and the dense A
    double worst = 0, same = 0;
    for (size_t k = 0; k < Rk.time_point.size(); ++k) {
        const Interval Ik = Rk.time_point[k].interval(), Is = Rs.time_point[k].interval();
        worst = std::max({worst, (Ik.inf() - Is.inf()).abs().max().item(),
                          (Ik.sup() - Is.sup()).abs().max().item()});
        same = std::max(same, (Rk.time_point[k].generators().matrix_transpose() -
                               Rd.time_point[k].generators().matrix_transpose())
                                  .abs()
                                  .max()
                                  .item());
    }
    check(worst < 1e-9, "krylov: the time points of standard, off by " + std::to_string(worst));
    check(same == 0, "krylov: a sparse and a dense A give the same sets");
}

/// Trajectories of x' = A x + B u (constant u, the input set a point) from points of R0 stay in
/// the output time points and, at times inside a step, under the support of its enclosure.
void encloses_trajectories() {
    const SparseMatrix S = heat_grid(2);
    const int64_t n = S.rows();
    const Eigen::MatrixXd A = host_matrix(S.dense().data(), n, n);
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(n, 1), C = Eigen::MatrixXd::Identity(n, n);
    B(3, 0) = 1.0;
    cora::Rng rng(11);
    const Zonotope R0 = Zonotope::generate_random(rng, n, std::nullopt, 2);
    const Zonotope U(Tensor({0.7}), Tensor::zeros({0, 1}));
    const double dt = 0.1;
    const LinearSys sys(S, tensor_of(B), tensor_of(C));
    const ReachSet<> R = sys.reach({.initial_set = R0, .input_set = U, .t_final = 1.0},
                                   alg::Krylov{.time_step = dt});
    const Eigen::MatrixXd c0 = host_matrix(R0.center().data(), n, 1),
                          g0 = host_matrix(R0.generators().matrix_transpose().data(), n, 2);
    // the flow of the integrator system [A B u; 0 0] carries the constant input
    Eigen::MatrixXd Aint = Eigen::MatrixXd::Zero(n + 1, n + 1);
    Aint.topLeftCorner(n, n) = A;
    Aint.topRightCorner(n, 1) = B * 0.7;
    double worst = 1e9;
    for (int i = 0; i < 40; ++i) {
        Eigen::VectorXd beta(2), d(n), x0(n + 1);
        rng.uniform(beta.data(), 2, -1.0, 1.0);
        rng.normal(d.data(), n, 1.0);
        x0 << c0 + g0 * beta, 1.0;
        for (size_t k = 0; k < R.time_interval.size(); ++k) {
            const Eigen::VectorXd xk = ((Aint * (double(k + 1) * dt)).exp() * x0).head(n);
            const Eigen::VectorXd xm = ((Aint * ((double(k) + 0.5) * dt)).exp() * x0).head(n);
            worst = std::min({worst, support(R.time_point[k + 1], d) - d.dot(xk),
                              support(R.time_interval[k], d) - d.dot(xm)});
        }
    }
    check(worst >= -1e-9, "krylov: a trajectory left the sets by " + std::to_string(-worst));
}

/// A non-normal chain over a long horizon, where one subspace has no useful bound: the subspace is
/// restarted in windows, and the trajectories of points of R0 stay in the time points.
void restarted_windows_enclose_trajectories() {
    const int n = 30;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        A(i, i) = -1.0;
        if (i > 0) {
            A(i, i - 1) = 0.6;
        }
        if (i + 1 < n) {
            A(i, i + 1) = -0.5;
        }
    }
    cora::Rng rng(3);
    const Zonotope R0 = Zonotope::generate_random(rng, n, std::nullopt, 2);
    const double dt = 0.5, t_final = 20.0;
    const LinearSys sys(tensor_of(A), Tensor::zeros({n, 1}));
    const ReachSet<> R =
        sys.reach({.initial_set = R0, .t_final = t_final},
                  alg::Krylov{.time_step = dt, .krylov_error = 1e-8, .krylov_step = 5});
    const Eigen::MatrixXd c0 = host_matrix(R0.center().data(), n, 1),
                          g0 = host_matrix(R0.generators().matrix_transpose().data(), n, 2);
    // points of R0 along their exact trajectories, in the directions of the time points
    double worst = 1e9;
    for (int i = 0; i < 20; ++i) {
        Eigen::VectorXd beta(2), d(n);
        rng.uniform(beta.data(), 2, -1.0, 1.0);
        rng.normal(d.data(), n, 1.0);
        for (size_t k = 0; k < R.time_point.size(); ++k) {
            const Eigen::VectorXd xk = (A * (double(k) * dt)).exp() * (c0 + g0 * beta);
            worst = std::min(worst, support(R.time_point[k], d) - d.dot(xk));
        }
    }
    check(worst >= -1e-9,
          "krylov windows: a trajectory left the sets by " + std::to_string(-worst));
}

/// Wrong options and a batch of initial sets are refused; with the checks off the result is the
/// same.
void checks_and_their_switch() {
    const LinearSys sys(heat_grid(2), Tensor::zeros({8, 1}));
    const Zonotope R0(Tensor::ones({8}), Tensor::zeros({0, 8}));
    const ReachProblem<> problem{.initial_set = R0, .t_final = 0.2};
    // the options: a time step, a positive step of the order, a nonnegative error
    check(test::raises([&] { sys.reach(problem, alg::Krylov{}); }, Error::wrong_value),
          "krylov: no time step");
    check(test::raises([&] { sys.reach(problem, alg::Krylov{.time_step = 0.1, .krylov_step = 0}); },
                       Error::wrong_value),
          "krylov: krylov_step 0");
    check(
        test::raises([&] { sys.reach(problem, alg::Krylov{.time_step = 0.1, .krylov_error = -1}); },
                     Error::wrong_value),
        "krylov: a negative krylov_error");
    const Zonotope batch = Zonotope::stack({R0, R0});
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = batch, .t_final = 0.2}, alg::Krylov{.time_step = 0.1});
              },
              Error::not_supported),
          "krylov: a batch of initial sets");
    // the result with the checks on, then off
    const double on = (sys.reach(problem, alg::Krylov{.time_step = 0.1}).time_point.back())
                          .center()
                          .expand_dims(-1)
                          .sum()
                          .item();
    ChecksScope off(false);
    // the same with the checks off
    check((sys.reach(problem, alg::Krylov{.time_step = 0.1}).time_point.back())
                  .center()
                  .expand_dims(-1)
                  .sum()
                  .item() == on,
          "krylov: the same with the checks off");
}

/// Raises Error::reach_set_explosion with what helps.
template <class F>
bool explodes(const F &f) {
    return test::raises(f, Error::reach_set_explosion, "lower t_final");
}

/// x' = diag(-a) x from [0.9, 1.1]^n to t_final: the sets at the ends of the steps hold the exact
/// ones, and all of them are finite and as small as the state.
void decays(const std::string &name, const std::vector<double> &a, double time_step,
            double t_final) {
    const auto n = int64_t(a.size());
    std::vector<double> data(std::size_t(n * n), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        data[i * a.size() + i] = -a[i];
    }
    const LinearSys sys(Tensor::from_data(data, {n, n}));
    const ReachSet<> R =
        sys.reach({.initial_set = Zonotope(Tensor::zeros({n}) + 1.0, Tensor::eye(n) * 0.1),
                   .t_final = t_final},
                  alg::Krylov{.time_step = time_step});
    bool held = R.time_interval.size() == std::size_t(std::lround(t_final / time_step));
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        const Interval box = R.time_point[k].interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        for (std::size_t i = 0; i < a.size(); ++i) {
            // the roundings of the closed form, and some of the least subnormal
            const double x = std::exp(-a[i] * time_step * double(k)), off = 1e-9 * x + 1e-318;
            held = held && lo[i] <= 0.9 * x + off && hi[i] >= 1.1 * x - off;
        }
    }
    check(held, name + ": the sets hold the states");
    const Interval last = R.time_interval.back().interval();
    const double slowest = *std::min_element(a.begin(), a.end());
    check((last.sup() - last.inf()).max().item() <= std::exp(-slowest * (t_final - 0.5)) + 1e-9,
          name + ": the last set is small");
}

/// States that decay below 1e-307, whose halves are subnormal, and below 1e-162, whose squares
/// underflow in the norm of a window's start: the sets had NaN there.
void decayed_states_have_sets(const std::string &b) {
    decays(b + ": x' = -10 x", {10}, 0.1, 100);
    decays(b + ": a fast and a slow state", {1, 100}, 0.02, 20);
    // the output of both states
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -100.0}}), Tensor::zeros({2, 1}),
                        Tensor({{1.0, 1.0}}));
    const ReachSet<> R = sys.reach(
        {.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1), .t_final = 20},
        alg::Krylov{.time_step = 0.02});
    check(R.time_interval.size() == 1000 &&
              std::isfinite(R.time_interval.back().interval().sup().item()),
          b + ": the output of a fast and a slow state");
}

/// Over a long horizon the sets of non-normal, undamped and drifting systems stay as wide as the
/// exact ones, whose radii are |e^{tA}| r: the errors of the iterates, which grow in the scales of
/// the Hessenberg matrix, had widths of 0.05 to 1e24 where a window was too long.
void long_horizons_stay_tight(const std::string &b) {
    for (const auto &[what, A, t_final, dt] :
         {std::tuple{"non-normal, 4", Tensor({{-1.0, 4.0}, {0.0, -1.0}}), 20.0, 0.05},
          std::tuple{"non-normal, 8", Tensor({{-1.0, 8.0}, {0.0, -1.0}}), 20.0, 0.05},
          std::tuple{"a rotation", Tensor({{0.0, 1.0}, {-1.0, 0.0}}), 100.0, 0.1},
          std::tuple{"a double integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), 100.0, 0.1}}) {
        const ReachSet<> R = LinearSys(A).reach(
            {.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1), .t_final = t_final},
            alg::Krylov{.time_step = dt});
        const Interval last = R.time_point.back().interval();
        // e^{tA} in closed form: a decaying shear, a rotation, a shear
        const std::vector<double> entries = A.data();
        const double t = t_final, a = -entries[0], c = entries[1];
        const bool turns = entries[2] != 0.0;
        const double same = turns ? std::cos(t) : std::exp(-a * t);
        const double other = turns ? std::sin(t) : c * t * std::exp(-a * t);
        const std::vector<double> got = (last.sup() - last.inf()).data();
        const std::vector<double> exact{0.2 * (std::abs(same) + std::abs(other)),
                                        0.2 * (std::abs(same) + (turns ? std::abs(other) : 0.0))};
        for (std::size_t i = 0; i < 2; ++i) {
            check(got[i] >= exact[i] * (1 - 1e-9) && got[i] <= exact[i] + 1e-5,
                  b + ": " + what + ": the width " + std::to_string(got[i]) + ", exact " +
                      std::to_string(exact[i]));
        }
    }
}

/// 200 steps of x'' = -w^2 x + u, 0.1 / w each, from x1 in (1 + [-0.1, 0.1]) / w and x2 in
/// 1 + [-0.1, 0.1] with u = w or without an input: in the time w t and the outputs w x1 and x2 it
/// is the same problem for every w. Without rows C the output is the state.
ReachSet<> oscillate(double w, bool input, bool rows) {
    const Tensor A({{0.0, 1.0}, {-w * w, 0.0}}), B({{0.0}, {1.0}});
    const LinearSys sys =
        rows ? LinearSys(A, B, Tensor({{w, 0.0}, {0.0, 1.0}, {w, 1.0}})) : LinearSys(A, B);
    ReachProblem<> problem{
        .initial_set = Zonotope(Tensor({1.0 / w, 1.0}), Tensor({{0.1 / w, 0.0}, {0.0, 0.1}})),
        .t_final = 20.0 / w};
    if (input) {
        problem.input_set = Zonotope(Tensor({w}), Tensor::zeros({0, 1}));
    }
    return sys.reach(problem, alg::Krylov{.time_step = 0.1 / w});
}

/// Whether the set, output i in units of unit[i], holds the states at the time w t: exactly the box
/// of the rotated initial set; and the largest excess of its width.
std::pair<bool, double> holds_rotation(const Zonotope &set, const std::vector<double> &unit,
                                       double time, bool input) {
    const Interval box = set.interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    const double c = std::cos(time), s = std::sin(time), u = input ? 1.0 : 0.0;
    // the rows (w x1, x2, w x1 + x2) of the rotation, and the input's part of them
    const std::vector<std::vector<double>> row{{c, s}, {-s, c}, {c - s, c + s}};
    const std::vector<double> shift{u * (1.0 - c), u * s, u * (1.0 - c + s)};
    bool held = true;
    double excess = 0;
    for (std::size_t i = 0; i < unit.size(); ++i) {
        const double center = row[i][0] + row[i][1] + shift[i];
        const double radius = 0.1 * (std::abs(row[i][0]) + std::abs(row[i][1]));
        held = held && lo[i] / unit[i] <= center - radius + 1e-9 &&
               hi[i] / unit[i] >= center + radius - 1e-9;
        excess = std::max(excess, (hi[i] - lo[i]) / unit[i] - 2 * radius);
    }
    return {held, excess};
}

/// The states of an oscillator have units w apart: its sets hold the exact ones, and they are as
/// tight as those of the rotation w = 1. For w = 100 and 1000 there was no result.
void unbalanced_units_stay_tight(const std::string &b) {
    const std::vector<double> ones{1.0, 1.0, 1.0};
    for (const double w : {10.0, 30.0, 100.0, 1000.0}) {
        for (const bool input : {false, true}) {
            const std::string what =
                b + ": w = " + std::to_string(int(w)) + (input ? ", an input" : "");
            const ReachSet<> R = oscillate(w, input, true), R1 = oscillate(1.0, input, true),
                             X = oscillate(w, input, false);
            bool held = R.time_interval.size() == 200;
            double excess = 0, off = 0;
            for (std::size_t k = 0; held && k <= 200; ++k) {
                const double time = 0.1 * double(k);
                const auto [in, wide] = holds_rotation(R.time_point[k], ones, time, input);
                const auto [state, same] =
                    holds_rotation(X.time_point[k], {1.0 / w, 1.0}, time, input);
                held = in && state;
                excess = std::max({excess, wide, same});
                const Interval mine = R.time_point[k].interval(), its = R1.time_point[k].interval();
                off = std::max({off, (mine.inf() - its.inf()).abs().max().item(),
                                (mine.sup() - its.sup()).abs().max().item()});
            }
            // the states within the steps
            for (std::size_t k = 0; held && k < 200; ++k) {
                for (std::size_t j = 0; held && j <= 8; ++j) {
                    const double time = 0.1 * (double(k) + double(j) / 8);
                    held = holds_rotation(R.time_interval[k], ones, time, input).first;
                }
            }
            check(held, what + ": the sets hold the states");
            // an input adds the box of its integrand per step, in every unit
            check(input || excess < 1e-5, what + ": the excess width " + std::to_string(excess));
            check(off < 1e-5, what + ": off the sets of w = 1 by " + std::to_string(off));
        }
    }
}

/// S refuses nothing: with a krylov_error near eps the states S^-1 x of x'' = -100 x are too large
/// for it, and the steps go on with S = I, where they have a result.
void tight_tolerances_fall_back(const std::string &b) {
    const LinearSys sys(Tensor({{0.0, 1.0}, {-100.0, 0.0}}));
    const ReachProblem<> problem{.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1),
                                 .t_final = 2.0};
    const ReachSet<> R = sys.reach(problem, alg::Krylov{.time_step = 0.01, .krylov_error = 1e-15});
    bool held = R.time_point.size() == 201;
    for (std::size_t k = 0; held && k < R.time_point.size(); ++k) {
        const Interval box = R.time_point[k].interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        const double c = std::cos(0.1 * double(k)), s = std::sin(0.1 * double(k));
        const std::vector<std::vector<double>> row{{c, s / 10}, {-10 * s, c}};
        for (std::size_t i = 0; i < 2; ++i) {
            const double center = row[i][0] + row[i][1];
            const double radius = 0.1 * (std::abs(row[i][0]) + std::abs(row[i][1]));
            held = held && lo[i] <= center - radius + 1e-9 && lo[i] >= center - radius - 1e-4 &&
                   hi[i] >= center + radius - 1e-9 && hi[i] <= center + radius + 1e-4;
        }
    }
    check(held, b + ": krylov_error = 1e-15: the sets of S = I");
}

/// The same where the refusal comes later: x = (z1 / 32, z2) with z' = [2 1; 1 -1] z grows in the
/// state of the small unit, so that a later window has no result in the states S^-1 x.
void later_refusals_fall_back(const std::string &b) {
    const LinearSys sys(Tensor({{2.0, 0.03125}, {32.0, -1.0}}));
    const ReachProblem<> problem{
        .initial_set = Zonotope(Tensor({0.03125, 1.0}), Tensor({{0.003125, 0.0}, {0.0, 0.1}})),
        .t_final = 4.0};
    // step by step: the set at the end, and whether the step ran in the states S^-1 x
    KrylovReachTrace trace;
    priv_trace_krylov(&trace);
    std::vector<bool> scaled;
    std::vector<Zonotope> points;
    const alg::Krylov krylov{.time_step = 0.02, .krylov_error = 1e-14};
    alg::Steps<> steps = krylov.start(sys, problem);
    while (std::optional<alg::Step<>> step = steps.next()) {
        scaled.push_back(!trace.scales.empty());
        points.push_back(step->time_point);
    }
    priv_trace_krylov(nullptr);
    check(points.size() == 200 && scaled.front() && !scaled.back(),
          b + ": a later refusal: S = I from some step on");
    // e^{Mt} = p M + q I with the eigenvalues (1 +- sqrt(13)) / 2 of M = [2 1; 1 -1]
    const double root = std::sqrt(13.0), l1 = (1 + root) / 2, l2 = (1 - root) / 2;
    bool held = points.size() == 200;
    for (std::size_t k = 0; held && k < points.size(); ++k) {
        const double t = 0.02 * double(k + 1);
        const double p = (std::exp(l1 * t) - std::exp(l2 * t)) / root;
        const double q = std::exp(l1 * t) - p * l1;
        const Interval box = points[k].interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        // every entry of e^{Mt} is positive, so the bounds of z are 0.9 and 1.1 times e^{Mt} 1
        const std::vector<double> x{(3 * p + q) / 32, q};
        for (std::size_t i = 0; i < 2; ++i) {
            const double off = 1e-9 * x[i];
            held = held && lo[i] <= 0.9 * x[i] + off && lo[i] >= 0.9 * x[i] - 1e-5 * x[i] &&
                   hi[i] >= 1.1 * x[i] - off && hi[i] <= 1.1 * x[i] + 1e-5 * x[i];
        }
    }
    check(held, b + ": a later refusal: the sets hold the states and are tight");
}

/// An output that overflows is refused by every way to the sets, and so is an initial set that is
/// not finite; the message says what helps.
void sets_that_are_not_finite_are_refused(const std::string &b) {
    // y = 1e307 t, beyond the doubles from t = 18 on
    const LinearSys grows(Tensor({{0.0}}), Tensor({{1.0}}), Tensor({{1e150}}));
    const Zonotope R0(Tensor({1.0}), Tensor({{0.1}}));
    const alg::Krylov krylov{.time_step = 0.1};
    ReachProblem<> problem{.initial_set = R0,
                           .input_set = Zonotope(Tensor({1e157}), Tensor({{1e150}})),
                           .t_final = 20};
    check(explodes([&] { (void)grows.reach(problem, krylov); }), b + ": overflow, reach");
    check(explodes([&] { (void)grows.reach(problem, krylov, [](const Zonotope &) {}); }),
          b + ": overflow, callback");
    check(explodes([&] {
              auto steps = krylov.start(grows, problem);
              while (steps.next()) {
              }
          }),
          b + ": overflow, step by step");
    problem.t_final = 5;
    check(grows.reach(problem, krylov).time_interval.size() == 50, b + ": until t = 5");
    // an initial set that is not finite
    problem.initial_set =
        Zonotope(Tensor({std::numeric_limits<double>::quiet_NaN()}), Tensor({{1.0}}));
    check(explodes([&] { (void)grows.reach(problem, krylov); }), b + ": an initial set with NaN");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the sets of long, unbalanced and hard problems on the default backend
    decayed_states_have_sets("default");
    long_horizons_stay_tight("default");
    unbalanced_units_stay_tight("default");
    tight_tolerances_fall_back("default");
    later_refusals_fall_back("default");
    sets_that_are_not_finite_are_refused("default");
    // the same on the lean backend
    {
        const BackendScope lean("lean");
        decayed_states_have_sets("lean");
        long_horizons_stay_tight("lean");
        unbalanced_units_stay_tight("lean");
        tight_tolerances_fall_back("lean");
        later_refusals_fall_back("lean");
        sets_that_are_not_finite_are_refused("lean");
    }
    // single systems, the callback and the checks
    flow_in_one_dimension();
    callback_receives_the_time_intervals();
    agrees_with_standard();
    encloses_trajectories();
    restarted_windows_enclose_trajectories();
    checks_and_their_switch();
    return test::finish("linear_sys reach krylov");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
