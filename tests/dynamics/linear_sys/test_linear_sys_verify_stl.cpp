// test_linear_sys_verify_stl - LinearSys::verify against signal temporal logic (stl_kochdumper)
//
// Formulas whose answer is known by hand, both ways, among them one that sets with shared factors
// would prove although it is violated and one that no state satisfies; the options; and random
// formulas against simulated runs and the model checker of the reachable sets.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m
// PROPERTY: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::LinearSys;
using cora::dynamics::ReachProblem;
using cora::dynamics::VerifyResult;
using cora::sets::Zonotope;
namespace alg = cora::dynamics::alg;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A system x' = A x + B u with the box of X0 and U (each a center and radius per coordinate).
struct Case {
    std::vector<std::vector<double>> A, B;
    std::vector<double> x0, r0, u, ru;
    double t_final = 1;
};

Tensor aux_matrix(const std::vector<std::vector<double>> &M, int64_t rows, int64_t cols) {
    std::vector<double> v;
    for (const auto &row : M) {
        v.insert(v.end(), row.begin(), row.end());
    }
    return Tensor::from_data(v, {rows, cols});
}

// the box around c with the radii r
Zonotope aux_box(const std::vector<double> &c, const std::vector<double> &r) {
    const auto n = int64_t(c.size());
    std::vector<double> G(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = r[std::size_t(i)];
    }
    return {test::vec(c), Tensor::from_data(G, {n, n})};
}

LinearSys aux_system(const Case &c) {
    const auto n = int64_t(c.x0.size()), m = int64_t(c.u.size());
    return m > 0 ? LinearSys(aux_matrix(c.A, n, n), aux_matrix(c.B, n, m))
                 : LinearSys(aux_matrix(c.A, n, n));
}

ReachProblem<> aux_problem(const Case &c) {
    ReachProblem<> p{.initial_set = aux_box(c.x0, c.r0), .t_final = c.t_final};
    if (!c.u.empty()) {
        p.input_set = aux_box(c.u, c.ru);
    }
    return p;
}

VerifyResult aux_verify(const Case &c, const Stl &phi, int max_steps = 1024) {
    return aux_system(c).verify(aux_problem(c), {Specification::logic(phi)},
                                alg::StlKochdumper{.max_steps = max_steps});
}

/// Whether the run of a falsification, simulated with four samples per step, violates phi.
bool aux_run_violates(const Case &c, const Stl &phi, const VerifyResult &res) {
    const auto &f = *res.falsification;
    const auto n = int64_t(c.x0.size()), m = int64_t(c.u.size());
    const double dt = res.time_step / 4;
    const Tensor A = aux_matrix(c.A, n, n);
    // e^{[[A, I], [0, 0]] dt}: e^{A dt} and its integral
    const Tensor eye = Tensor::eye(n);
    const Tensor block =
        (Tensor::concat({Tensor::concat({A, eye}, 1), A.zeros_like({n, 2 * n})}, 0) * dt)
            .expm()
            .slice(0, 0, n);
    const Tensor Phi = block.slice(1, 0, n), T = block.slice(1, n, 2 * n);
    // the states of the run, with the input of the falsification held for four steps
    Tensor x = f.x0;
    std::vector<double> states, times;
    // sample by sample, then the formula on the trace
    const auto steps = int64_t(std::llround(f.time / dt));
    for (int64_t k = 0; k <= steps; ++k) {
        const std::vector<double> v = x.data();
        states.insert(states.end(), v.begin(), v.end());
        times.push_back(double(k) * dt);
        x = Phi.matmul(x);
        if (m > 0) {
            const int64_t step = std::min<int64_t>(k / 4, f.input->shape()[0] - 1);
            const Tensor u = f.input->slice(0, step, step + 1);
            x = x + T.matmul(aux_matrix(c.B, n, m).matmul(u.matrix_transpose()));
        }
    }
    return !phi.model_check_trace(Tensor::from_data(states, {steps + 1, n}), times);
}

void aux_expect(const Case &c, const Stl &phi, bool truth, const std::string &name) {
    const VerifyResult res = aux_verify(c, phi);
    if (truth) {
        check(res.verified && !res.falsification, name + ": verified");
    } else {
        check(!res.verified && res.falsification, name + ": falsified");
        if (res.falsification) {
            check(aux_run_violates(c, phi, res), name + ": the run violates the formula");
        }
    }
}

// x' = u, x(0) = 0, |u| <= 1
Case aux_integrator() { return {{{0}}, {{1}}, {0}, {0}, {0}, {1}, 1}; }

void aux_test_known(const std::string &b) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 1);
    const Case I = aux_integrator();
    const StlInterval all(0, 1);
    aux_expect(I, (x[0] < 1.5).globally(all), true, b + ": G x < 1.5");
    aux_expect(I, (x[0] < 0.5).globally(all), false, b + ": G x < 0.5");
    aux_expect(I, (x[0] < 0.5).finally(all), true, b + ": F x < 0.5");
    aux_expect(I, (x[0] > 0.5).finally(all), false, b + ": F x > 0.5");
    // the two limits cannot both be left within one time unit
    aux_expect(I, (x[0] < 0.6).globally(all) | (x[0] > -0.6).globally(all), true,
               b + ": one of two limits");
    // up and down: sets that share the factors of a step's end point would prove this
    aux_expect(I,
               (x[0] < 0.2).globally(all) | (x[0] > 0.01).globally(StlInterval(0.5, 0.5)) |
                   (x[0] > 0.01).globally(StlInterval(1, 1)),
               false, b + ": up and down");

    // a state between two close thresholds, in either order
    const Case P{{{0}}, {}, {0.200002}, {0}, {}, {}, 1};
    const Stl g1 = (x[0] < 0.200004).globally(all), g2 = (x[0] < 0.200001).globally(all);
    aux_expect(P, g1, true, b + ": below the larger threshold");
    aux_expect(P, g1 & g2, false, b + ": between close thresholds");
    aux_expect(P, g2 & g1, false, b + ": between close thresholds, the other order");

    // x' = -x from [1, 1.1]
    const Case D{{{-1}}, {}, {1.05}, {0.05}, {}, {}, 1};
    aux_expect(D, (x[0] > 0.3).globally(all), true, b + ": decay stays above 0.3");
    aux_expect(D, (x[0] > 0.5).globally(all), false, b + ": decay falls below 0.5");
    // CORA does not stop on a formula that no state satisfies
    aux_expect(D, (x[0] < -10.0).globally(all), false, b + ": never below -10");
    aux_expect(D, (x[0] < 0.5).finally(all), true, b + ": decay reaches 0.5");

    // the rotation x1 = cos t, x2 = -sin t
    const std::vector<StlExpr> y = StlExpr::variables("x", 2);
    const Case R{{{0, 1}, {-1, 0}}, {}, {1, 0}, {0, 0}, {}, {}, 2.5};
    aux_expect(R, (y[0] > -0.5).globally(StlInterval(0, 2)), true, b + ": cos above -0.5 to 2");
    aux_expect(R, (y[0] > -0.5).globally(StlInterval(0, 2.5)), false, b + ": cos below -0.5");
    aux_expect(R, (y[0] > 0.0).until(y[1] < -0.5, StlInterval(0, 1)), true, b + ": until");
    aux_expect(R, (y[0] > 0.9).until(y[1] < -0.5, StlInterval(0, 1)), false, b + ": no until");
    // nested windows
    aux_expect(R, (y[1] < -0.9).finally(StlInterval(0, 1)).globally(StlInterval(0.5, 1)), true,
               b + ": nested");
    // two specifications are both required
    const VerifyResult both =
        aux_system(I).verify(aux_problem(I),
                             {Specification::logic((x[0] < 1.5).globally(all)),
                              Specification::logic((x[0] > 0.5).finally(all))},
                             alg::StlKochdumper{});
    check(!both.verified && both.falsification, b + ": the second specification is violated");
    // too few steps: no verdict (x can leave 1 by little only)
    const VerifyResult none = aux_verify(I, (x[0] < 1.0).globally(all), 8);
    check(!none.verified && !none.falsification && none.num_steps <= 8, b + ": undecided");
}

// PROPERTY: both verdicts agree with runs and with the model checker of the reachable sets
void aux_test_random() {
    Rng rng(5);
    const std::vector<StlExpr> x = StlExpr::variables("x", 2);
    int verified = 0, falsified = 0;
    for (int trial = 0; trial < 24; ++trial) {
        const double a = rng.uniform(-1, 1), w = rng.uniform(0, 2);
        const Case c{{{a, w}, {-w, a}},
                     {{1}, {0.5}},
                     {rng.uniform(-1, 1), rng.uniform(-1, 1)},
                     {0.1, 0.1},
                     {0},
                     {0.2},
                     1};
        const StlExpr &v = x[std::size_t(trial % 2)];
        const double lim = rng.uniform(-1.5, 1.5);
        const Stl p = (v < lim).globally(StlInterval(0, 1));
        const Stl q = (x[std::size_t(1 - trial % 2)] > lim - 1.5).globally(StlInterval(0.25, 0.75));
        const Stl phi = trial % 3 == 0 ? p : (trial % 3 == 1 ? p & q : p | q);
        const VerifyResult res = aux_verify(c, phi, 128);
        const std::string at = "random trial " + std::to_string(trial);
        // the witness violates the formula, and sampled runs satisfy a verified one
        if (res.falsification) {
            ++falsified;
            check(aux_run_violates(c, phi, res), at + ": the run violates the formula");
        }
        if (res.verified) {
            ++verified;
            // runs from corners with constant inputs satisfy it
            for (int s = 0; s < 8; ++s) {
                VerifyResult run;
                run.time_step = 0.25;
                run.falsification = {
                    test::vec({c.x0[0] + (s & 1 ? 0.1 : -0.1), c.x0[1] + (s & 2 ? 0.1 : -0.1)})
                        .expand_dims(-1),
                    1.0};
                const double u = s & 4 ? 0.2 : -0.2;
                run.falsification->input = Tensor::from_data({u, -u, u, u}, {4, 1});
                check(!aux_run_violates(c, phi, run), at + ": a run satisfies the verified one");
            }
        }
        // the model checker of the sets: what it proves is not falsified
        const auto R = aux_system(c).reach(aux_problem(c),
                                           alg::Standard{.time_step = 0.025, .zonotope_order = 20});
        if (phi.model_check_reach_set(R)) {
            check(!res.falsification, at + ": proven by rtl, so not falsified");
        }
    }
    check(verified >= 3 && falsified >= 3, "random: both verdicts occur, " +
                                               std::to_string(verified) + " and " +
                                               std::to_string(falsified));
}

void aux_test_errors() {
    const std::vector<StlExpr> x = StlExpr::variables("x", 1);
    const Case I = aux_integrator();
    const Stl phi = (x[0] < 2.0).globally(StlInterval(0, 1));
    const LinearSys sys = aux_system(I);
    const alg::StlKochdumper kochdumper;
    check(test::raises([&] { sys.verify(aux_problem(I), {Specification::logic(phi)}); },
                       Error::not_supported),
          "the other algorithms take no logic");
    // time windows of a specification are refused
    check(test::raises(
              [&] {
                  sys.verify(aux_problem(I), {Specification::logic(phi).with_time(0, 1)},
                             kochdumper);
              },
              Error::not_supported),
          "a time window");
    check(test::raises([&] { aux_verify(I, (x[0] < 2.0).globally(StlInterval(0, 2))); },
                       Error::wrong_value),
          "a formula past t_final");
    check(test::raises([&] { aux_verify(I, (x[0] * x[0] < 2.0).globally(StlInterval(0, 1))); },
                       Error::not_supported),
          "a nonlinear comparison");
    const std::vector<StlExpr> y = StlExpr::variables("x", 2);
    check(test::raises([&] { aux_verify(I, (y[1] < 2.0).globally(StlInterval(0, 1))); },
                       Error::wrong_value),
          "more variables than outputs");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { aux_test_known(b); });
    aux_test_random();
    aux_test_errors();
    return test::finish("linear_sys verify stl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
