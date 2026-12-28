// test_linear_sys_terms_reach - reach, simulate and falsify with every term
//
// Every reach algorithm holds the exact runs from random points under random inputs, disturbances
// and noise, and equals the run of the same system written with a larger B.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/reachInner.m
// CORA: contDynamics/@linearSys/reachBackward.m
// CORA: contDynamics/@linearSys/simulate.m
// CORA: contDynamics/@linearSys/outputSet.m
// PROPERTY: contDynamics/@linearSys/reach.m
// PROPERTY: contDynamics/@linearSys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/random_rrt.h"
#include "cora/dynamics/dynamics/algorithms/random_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::optional<Tensor> none;

Zonotope box(const std::vector<double> &lo, const std::vector<double> &hi) {
    return Interval(test::vec(lo), test::vec(hi)).zonotope();
}

/// An oscillator with one term of each kind.
LinearSys full() {
    return LinearSys(Tensor({{-0.3, 1.0}, {-1.0, -0.2}}), Tensor({{0.0}, {1.0}}),
                     test::vec({0.4, -0.7}), Tensor({{1.0, 0.5}}), Tensor({{0.3}}),
                     test::vec({2.0}), Tensor({{1.0}, {0.2}}), Tensor({{0.5}}));
}

ReachProblem<> problem() {
    return {.initial_set = box({0.9, -0.1}, {1.1, 0.1}),
            .input_set = box({0.1}, {0.3}),
            .t_final = 1.0,
            .disturbance_set = box({-0.2}, {0.1}),
            .noise_set = box({-0.1}, {0.2})};
}

/// The same with u, w and 1 as the inputs of the state.
LinearSys widened(const LinearSys &s) {
    return LinearSys(s.A(), Tensor::concat({*s.B(), *s.E(), s.c()->expand_dims(-1)}, 1));
}

ReachProblem<> widened(const ReachProblem<> &p) {
    return {.initial_set = p.initial_set,
            .input_set = p.input_set->cart_prod(*p.disturbance_set).cart_prod(test::vec({1.0})),
            .t_final = p.t_final};
}

bool same(const std::vector<Zonotope> &P, const std::vector<Zonotope> &Q) {
    bool equal = P.size() == Q.size() && !P.empty();
    for (std::size_t i = 0; equal && i < P.size(); ++i) {
        equal = close(P[i].center(), Q[i].center(), 0) &&
                close(P[i].generators(), Q[i].generators(), 0);
    }
    return equal;
}

const std::vector<std::string> kStates = {"standard", "wrapping_free", "from_start",
                                          "decomposition"};

/// The reach sets of the algorithm; the decomposition has one block per state.
ReachSet<> reach(const LinearSys &sys, const ReachProblem<> &p, const std::string &name,
                 double time_step) {
    if (name == "decomposition") {
        alg::Decomposition alg{.time_step = time_step, .partition = {}};
        for (int64_t i = 0; i < sys.dim(); ++i) {
            alg.partition.push_back({i, i});
        }
        return sys.reach(p, alg);
    }
    return sys.reach(p, name, {{"time_step", time_step}});
}

/// x' = -x + 1 from 0: x(t) = 1 - e^{-t}; and x' = -x + w, |w| <= 1: |x(t)| <= 1 - e^{-t}.
void hand_solved(const std::string &b) {
    const Tensor A({{-1.0}});
    const Zonotope origin = box({0.0}, {0.0});
    for (const std::string &name : kStates) {
        const ReachSet<> R = reach(LinearSys(A, none, test::vec({1.0}), none),
                                   {.initial_set = origin, .t_final = 1.0}, name, 0.01);
        const Interval last = R.time_point.back().interval();
        const double x = 1 - std::exp(-1.0);
        check(close(last.infimum(), {x}, 1e-12) && close(last.supremum(), {x}, 1e-12),
              b + ": " + name + ": the offset costs no width");
        const ReachSet<> D =
            reach(LinearSys(A, none, none, none, none, none, Tensor({{1.0}})),
                  {.initial_set = origin, .t_final = 1.0, .disturbance_set = box({-1.0}, {1.0})},
                  name, 0.01);
        const double top = D.time_point.back().interval().supremum().item();
        check(top >= x && top < x + 0.02, b + ": " + name + ": the disturbance");
    }
}

/// Every term one after the other and all together, against the runs from random points.
void holds_the_runs(const std::string &b) {
    const LinearSys f = full();
    const ReachProblem<> all = problem();
    struct Case {
        std::string name;
        LinearSys sys;
        ReachProblem<> p;
    };
    // the problems without a disturbance or a noise set, and with one of them
    ReachProblem<> bare{.initial_set = all.initial_set, .input_set = all.input_set, .t_final = 1.0};
    ReachProblem<> with_w = bare, with_v = bare;
    with_w.disturbance_set = all.disturbance_set;
    with_v.noise_set = all.noise_set;
    // the systems with one term, and the one with all
    const std::vector<Case> cases{
        {"c", LinearSys(f.A(), f.B(), f.c(), f.C()), bare},
        {"D", LinearSys(f.A(), f.B(), none, f.C(), f.D()), bare},
        {"D without B", LinearSys(f.A(), none, none, f.C(), f.D()), bare},
        {"k", LinearSys(f.A(), f.B(), none, f.C(), none, f.k()), bare},
        {"E", LinearSys(f.A(), f.B(), none, f.C(), none, none, f.E()), with_w},
        {"F", LinearSys(f.A(), f.B(), none, f.C(), none, none, none, f.F()), with_v},
        {"all", f, all}};
    Rng rng(3);
    const int64_t N = 40;
    for (const Case &c : cases) {
        const auto draw = [&](const std::optional<Zonotope> &S) {
            return S ? std::optional(S->rand_point(N, rng)) : std::nullopt;
        };
        // the runs from random points, each under its own input, disturbance and noise
        const Trajectory T = c.sys.simulate({.initial_state = c.p.initial_set->rand_point(N, rng),
                                             .input = draw(c.p.input_set),
                                             .t_final = 1.0,
                                             .with_output = true,
                                             .disturbance = draw(c.p.disturbance_set),
                                             .noise = draw(c.p.noise_set)},
                                            alg::Exact{.time_step = 0.05});
        // whether every run is in its sets, at the time points and over the steps around them
        const auto holds = [&](const std::vector<Zonotope> &points,
                               const std::vector<Zonotope> &intervals, bool outputs) {
            bool ok = points.size() == 21 && intervals.size() == 20;
            for (int64_t k = 0; ok && k <= 20; ++k) {
                const Tensor x = T.points_at(k, outputs);
                ok = points[std::size_t(k)].interval().contains(x, "exact", 1e-9).all() &&
                     (k == 20 ||
                      intervals[std::size_t(k)].interval().contains(x, "exact", 1e-9).all());
            }
            return ok;
        };
        // the states of each algorithm, and their outputs
        for (const std::string &name : kStates) {
            const ReachSet<> R = reach(c.sys, c.p, name, 0.05);
            const ReachSet<> Y = c.sys.output_set(R, c.p);
            check(holds(R.time_point, R.time_interval, false), b + ": " + c.name + ": " + name);
            check(holds(Y.time_point, Y.time_interval, true),
                  b + ": " + c.name + ": outputs of " + name);
        }
        // the krylov sets are those of the outputs, in one reach set or one by one
        const ReachSet<> K = c.sys.reach(c.p, alg::Krylov{.time_step = 0.05});
        check(holds(K.time_point, K.time_interval, true), b + ": " + c.name + ": krylov");
        std::vector<Zonotope> streamed;
        c.sys.reach(c.p, alg::Krylov{.time_step = 0.05},
                    [&](const Zonotope &Z) { streamed.push_back(Z); });
        check(same(streamed, K.time_interval), b + ": " + c.name + ": the stream");
    }
}

/// Bit for bit the system with a larger B; a proven run stays proven.
void equals_the_larger_input_matrix(const std::string &b) {
    const LinearSys sys = full(), wide = widened(sys);
    const ReachProblem<> p = problem(), q = widened(p);
    for (const std::string &name : kStates) {
        const ReachSet<> R = reach(sys, p, name, 0.05);
        const ReachSet<> S = reach(wide, q, name, 0.05);
        check(same(R.time_interval, S.time_interval) && same(R.time_point, S.time_point) &&
                  R.proven == S.proven,
              b + ": " + name);
    }
    // a term that is zero is none
    const LinearSys zero(sys.A(), sys.B(), test::vec({0.0, 0.0}), none), plain(sys.A(), *sys.B());
    const ReachProblem<> bare{
        .initial_set = p.initial_set, .input_set = p.input_set, .t_final = 1.0};
    check(same(zero.reach(bare, "standard", {{"time_step", 0.05}}).time_interval,
               plain.reach(bare, "standard", {{"time_step", 0.05}}).time_interval),
          b + ": a zero offset");
    // a sparse A
    const LinearSys sparse(SparseMatrix::from_dense(sys.A()), *sys.B(), sys.c(), sys.C(), sys.D(),
                           sys.k(), sys.E(), sys.F());
    check(same(sparse.reach(p, alg::Krylov{.time_step = 0.05}).time_interval,
               sys.reach(p, alg::Krylov{.time_step = 0.05}).time_interval),
          b + ": a sparse A");
}

/// x' = -x + 1 + w, y = x + 2 with |w| <= 1/2 from 0: y(1) in 2 + (1 - e^{-1}) [1/2, 3/2].
void inner_and_backward(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), none, test::vec({1.0}), none, none, test::vec({2.0}),
                        Tensor({{1.0}}));
    const Interval Y = sys.reach({.initial_set = box({0.0}, {0.0}),
                                  .t_final = 1.0,
                                  .disturbance_set = box({-0.5}, {0.5})},
                                 alg::Inner{.time_step = 0.1})
                           .time_point.back()
                           .interval();
    const double T = 1 - std::exp(-1.0);
    check(close(Y.infimum(), {2 + 0.5 * T}, 1e-9) && close(Y.supremum(), {2 + 1.5 * T}, 1e-9),
          b + ": inner");
    // the states that reach [1, 2] at t = 1 without a disturbance: e (x - T)
    const LinearSys offset(Tensor({{-1.0}}), none, test::vec({1.0}), none);
    const Polytope target(Tensor({{1.0}, {-1.0}}), test::vec({2.0, -1.0}));
    for (const char *name : {"backward_ae", "backward_ea"}) {
        const ReachSet<Set> R = offset.reach_backward({.target_set = target, .t_final = 1.0}, name,
                                                      {{"time_step", 0.1}});
        const Interval X = R.time_point[0]->interval();
        check(close(X.infimum(), {std::exp(1.0) * (1 - T)}, 1e-6) &&
                  close(X.supremum(), {std::exp(1.0) * (2 - T)}, 1e-6),
              b + ": " + name + " with an offset");
    }
    // W enters by E: 2 times the unit disturbance is the disturbance of twice the size
    const LinearSys by_E(Tensor({{-1.0}}), none, none, none, none, none, Tensor({{2.0}})),
        direct(Tensor({{-1.0}}));
    const auto width = [&](const LinearSys &s, double w) {
        return s
            .reach_backward(
                {.target_set = target, .disturbance_set = box({-w}, {w}), .t_final = 1.0},
                "backward_ae", {{"time_step", 0.1}})
            .time_point[0]
            ->interval()
            .supremum();
    };
    check(close(width(by_E, 0.1), width(direct, 0.2), 1e-12), b + ": the disturbance by E");
}

void simulations(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{1.0}}), test::vec({1.0}), none, Tensor({{2.0}}),
                        test::vec({5.0}), Tensor({{3.0}}), Tensor({{4.0}}));
    // x -> u + 1 + 3 w = 2.5; y = x + 2 u + 5 + 4 v
    const Trajectory T = sys.simulate({.initial_state = Tensor({{0.0}}),
                                       .input = test::vec({0.0}),
                                       .t_final = 1.0,
                                       .with_output = true,
                                       .disturbance = test::vec({0.5}),
                                       .noise = test::vec({0.25})},
                                      alg::Exact{.time_step = 0.5});
    const double x = 2.5 * (1 - std::exp(-1.0));
    check(close(T.points_at(2), Tensor({{x}}), 1e-12) &&
              close(T.points_at(2, true), Tensor({{x + 6}}), 1e-12),
          b + ": the states and the outputs");
    // the random variants stay in the reachable set
    const ReachProblem<> p{.initial_set = box({0.0}, {1.0}),
                           .input_set = box({-0.1}, {0.1}),
                           .t_final = 1.0,
                           .disturbance_set = box({-0.1}, {0.2})};
    const Interval last =
        sys.reach(p, alg::Standard{.time_step = 0.01}).time_point.back().interval();
    for (const alg::LinearSimulateRandom &alg :
         {alg::LinearSimulateRandom{alg::Exact{}}, alg::LinearSimulateRandom{alg::RandomStandard{}},
          alg::LinearSimulateRandom{alg::RandomRrt{.reach_step = 0.1}}}) {
        const std::vector<Tensor> points = sys.simulate_random(p, alg, 5).points();
        check(last.contains(points.back(), "exact", 1e-9).all(), b + ": simulate_random");
    }
    // what is refused, each by its name
    ReachProblem<> noisy = p;
    noisy.noise_set = p.input_set;
    check(test::raises([&] { (void)sys.simulate_random(noisy, 5); }, Error::not_supported,
                       "noise_set"),
          b + ": a noise of the states");
    check(test::raises(
              [&] {
                  (void)sys.simulate({.initial_state = Tensor({{0.0}}),
                                      .t_final = 1.0,
                                      .noise = test::vec({0.25})});
              },
              Error::wrong_value, "with_output"),
          b + ": a noise without the outputs");
    const NonlinearSys other = LinearSys(Tensor({{-1.0}})).nonlinear_sys();
    check(test::raises(
              [&] {
                  (void)other.simulate({.initial_state = Tensor({{0.0}}),
                                        .t_final = 1.0,
                                        .disturbance = test::vec({0.25})});
              },
              Error::not_supported, "disturbance"),
          b + ": a disturbance of a nonlinear system");
}

/// A set without its matrix, outputs without their sets, an algorithm started by itself.
void refusals(const std::string &b) {
    const LinearSys sys = full(), plain(sys.A(), *sys.B());
    const ReachProblem<> p = problem();
    ReachProblem<> w = p, v = p;
    w.noise_set = std::nullopt;
    v.disturbance_set = std::nullopt;
    const alg::Standard alg{.time_step = 0.1};
    check(test::raises([&] { (void)plain.reach(w, alg); }, Error::wrong_value, "matrix E") &&
              test::raises([&] { (void)plain.reach(v, alg); }, Error::wrong_value, "matrix F"),
          b + ": a set without its matrix");
    check(test::raises([&] { (void)sys.output_set(sys.reach(p, alg)); }, Error::not_supported,
                       "output_set(R, problem)"),
          b + ": the outputs without U and V");
    check(test::raises([&] { (void)alg.start(sys, p); }, Error::not_supported, "sys.reach"),
          b + ": the algorithm by itself");
}

/// x' = -x + 1 from 0 reaches 1/2 at log 2; y = x + u jumps there at once under u = 1.
void falsification(const std::string &b) {
    const auto above = [](double y) {
        return std::vector{Specification::unsafe_set(Polytope(Tensor({{-1.0}}), test::vec({-y})))};
    };
    const FalsifyProblem p{.initial_set = Set(box({0.0}, {0.0})), .t_final = 1.0};
    const LinearSys sys(Tensor({{-1.0}}), none, test::vec({1.0}), none);
    check(falsify(sys, p, above(0.6)).falsified && !falsify(sys, p, above(0.7)).falsified,
          b + ": the offset");
    const LinearSys k(Tensor({{-1.0}}), none, none, none, none, test::vec({1.0}));
    check(falsify(k, p, above(0.9)).falsified && !falsify(k, p, above(1.1)).falsified, b + ": k");
    FalsifyProblem driven = p;
    driven.input_set = Set(box({0.0}, {1.0}));
    const LinearSys D(Tensor({{-1.0}}), none, none, none, Tensor({{1.0}}));
    check(falsify(D, driven, above(0.9)).falsified && !falsify(D, driven, above(1.1)).falsified,
          b + ": the feedthrough");
    const LinearSys E(Tensor({{-1.0}}), none, none, none, none, none, Tensor({{1.0}}));
    check(test::raises([&] { (void)falsify(E, p, above(1.0)); }, Error::not_supported, "[B E]"),
          b + ": a disturbance");
    // the random algorithm on the sampled system reads the same terms
    const FalsifyOptions random{.algorithm = "monte_carlo", .max_time = 1};
    check(falsify(sys, p, above(0.5), random).falsified &&
              !falsify(sys, p, above(0.7), random).falsified,
          b + ": the offset, monte_carlo");
    check(falsify(D, driven, above(0.9), random).falsified &&
              !falsify(D, driven, above(1.1), random).falsified,
          b + ": the feedthrough, monte_carlo");
    check(falsify(k, p, above(0.9), random).falsified, b + ": k, monte_carlo");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_solved(b);
        holds_the_runs(b);
        equals_the_larger_input_matrix(b);
        inner_and_backward(b);
        simulations(b);
        refusals(b);
        falsification(b);
    });
    return test::finish("linear sys terms reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
