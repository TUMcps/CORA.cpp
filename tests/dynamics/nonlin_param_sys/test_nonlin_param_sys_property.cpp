// test_nonlin_param_sys_property - random parametric systems against integrated runs
//
//   PROPERTY   random quadratic systems with two parameters: at and simulate follow the drawn
//              parameters; the steps of reach hold the integrated runs; the linearization holds
//              the derivatives; the parameters of the runs are found again

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// PROPERTY: contDynamics/@nonlinParamSys/getfcn.m
// PROPERTY: contDynamics/@nonlinParamSys/simulate.m
// PROPERTY: contDynamics/@nonlinParamSys/initReach.m
// PROPERTY: contDynamics/@nonlinParamSys/post.m
// PROPERTY: contDynamics/@nonlinParamSys/linearize.m
// PROPERTY: contDynamics/@nonlinParamSys/estimateParameter.m
// PROPERTY: contDynamics/@nonlinParamSys/display.m
// PROPERTY: contDynamics/@nonlinParamSys/getPrintSystemInfo.m
// CORA: contDynamics/@nonlinParamSys/getfcn.m
// CORA: contDynamics/@nonlinParamSys/simulate.m
// CORA: contDynamics/@nonlinParamSys/initReach.m
// CORA: contDynamics/@nonlinParamSys/post.m
// CORA: contDynamics/@nonlinParamSys/linearize.m
// CORA: contDynamics/@nonlinParamSys/estimateParameter.m
// CORA: contDynamics/@nonlinParamSys/display.m
// CORA: contDynamics/@nonlinParamSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/flow_testing.h"
#include "param_systems.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// x1' = a x2 - p1 x1 + u, x2' = b x1 - p2 x2 + c x1^2 with random a, b, c.
struct Numbers {
    double a, b, c;

    /// The right-hand side at (x, u, p).
    Vector rate(const Vector &x, double u, const Vector &p) const {
        return {a * x[1] - p[0] * x[0] + u, b * x[0] - p[1] * x[1] + c * x[0] * x[0]};
    }

    /// The system of the numbers.
    NonlinParamSys system() const {
        const double as = a, bs = b, cs = c;
        return NonlinParamSys(
            [as, bs, cs](const test::Exprs &x, const test::Exprs &u, const test::Exprs &p) {
                return test::Exprs{as * x[1] - p[0] * x[0] + u[0],
                                   bs * x[0] - p[1] * x[1] + cs * x[0] * x[0]};
            },
            2, 1, 2);
    }
};

/// The ranges of the start, the input and the parameters.
const Vector kStart = {0.5, -0.3}, kRadius = {0.1, 0.05};
constexpr double kInput = 0.2, kInputRadius = 0.1, kStep = 0.02;
const Vector kParameter = {1.0, 0.8}, kSpread = {0.3, 0.2};

/// center + factor * radius per entry.
Vector aux_at(const Vector &center, const Vector &radius, const Vector &factor) {
    Vector out = center;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] += factor[i] * radius[i];
    }
    return out;
}

/// The integrated state after t.
Vector aux_run(const Numbers &N, const Vector &x, double u, const Vector &p, double t) {
    return test::flow([&](const Vector &y, double) { return N.rate(y, u, p); }, x, t, 100);
}

/// at(p) and simulate against the integrated runs.
void aux_runs(const Numbers &N, Rng &rng, const std::string &name) {
    const Vector p = aux_at(kParameter, kSpread, rng.uniform(2, -1.0, 1.0)), x = kStart;
    const double u = kInput;
    const SimulationProblem problem{
        .initial_state = vec(x).expand_dims(0), .input = vec({u}), .t_final = 1};
    const Trajectory at = N.system().at(vec(p)).simulate(problem);
    SimulationProblem given = problem;
    given.parameter = vec(p);
    const Trajectory T = N.system().simulate(given);
    const Vector end = aux_run(N, x, u, p, 1);
    check(close(at.points_at(int64_t(at.t().size()) - 1), end, 1e-5), name + ": at");
    check(close(T.points_at(int64_t(T.t().size()) - 1), end, 1e-5), name + ": simulate");
}

/// Three steps hold the runs of every start, input and parameter, at their ends and between.
void aux_steps(const Numbers &N, Rng &rng, const std::string &name) {
    const Zonotope X0(vec(kStart), Tensor({{kRadius[0], 0.0}, {0.0, kRadius[1]}}));
    const Zonotope U(vec({kInput}), Tensor({{kInputRadius}}));
    const Interval P(vec(aux_at(kParameter, kSpread, {-1, -1})),
                     vec(aux_at(kParameter, kSpread, {1, 1})));
    const alg::ParamLinearization options{.time_step = kStep, .taylor_terms = 4};
    std::vector<ParamStep> steps = {N.system().init_reach(X0, U, P, options)};
    for (int k = 0; k < 2; ++k) {
        steps.push_back(N.system().post(steps.back(), U, P, options));
    }
    // corners and inner points of the start, the input and the parameters
    for (int r = 0; r < 30; ++r) {
        Vector f = rng.uniform(5, -1.0, 1.0);
        for (double &v : f) {
            v = r % 2 == 0 ? (v < 0 ? -1.0 : 1.0) : v;
        }
        const Vector x = aux_at(kStart, kRadius, {f[0], f[1]});
        const Vector p = aux_at(kParameter, kSpread, {f[3], f[4]});
        const double u = kInput + kInputRadius * f[2], inside = rng.uniform(0.0, 1.0);
        for (std::size_t k = 0; k < steps.size(); ++k) {
            const Vector mid = aux_run(N, x, u, p, kStep * (double(k) + inside));
            const Vector end = aux_run(N, x, u, p, kStep * double(k + 1));
            check(steps[k].time_interval.contains(vec(mid), "exact", 1e-10).all() &&
                      steps[k].time_point.contains(vec(end), "exact", 1e-10).all(),
                  name + ": the steps hold the runs");
        }
    }
}

/// f and its derivatives at the expansion point lie in the sets of the linearization.
void aux_linearization(const Numbers &N, Rng &rng, const std::string &name) {
    const Zonotope R(vec(kStart), Tensor({{kRadius[0], 0.0}, {0.0, kRadius[1]}}));
    const Zonotope U(vec({kInput}), Tensor({{kInputRadius}}));
    const Interval P(vec(aux_at(kParameter, kSpread, {-1, -1})),
                     vec(aux_at(kParameter, kSpread, {1, 1})));
    const ParamLinearized L = N.system().linearize(R, U, P, kStep);
    const Vector x = L.x_star.data();
    const double u = L.u_star.data()[0];
    for (int k = 0; k < 20; ++k) {
        const Vector p = aux_at(kParameter, kSpread, rng.uniform(2, -1.0, 1.0));
        const Vector f = N.rate(x, u, p);
        const Vector A = {-p[0], N.a, N.b + 2 * N.c * x[0], -p[1]};
        check(L.f0.contains(vec(f), "exact", 1e-10).all(), name + ": f in f0");
        const Interval IA = L.A.interval(), IB = L.B.interval();
        check(((IA.inf() - vec(A).reshape({2, 2})).max().item() <= 1e-10) &&
                  ((vec(A).reshape({2, 2}) - IA.sup()).max().item() <= 1e-10) &&
                  IB.inf().data()[0] <= 1 + 1e-10 && IB.sup().data()[0] >= 1 - 1e-10,
              name + ": the derivatives");
    }
}

/// The parameters of two runs are found again, and the text shows the numbers of the system.
void aux_estimate(const Numbers &N, Rng &rng, const std::string &name) {
    const Vector p = aux_at(kParameter, kSpread, rng.uniform(2, -1.0, 1.0));
    const Trajectory runs = N.system().at(vec(p)).simulate(
        {.initial_state = Tensor({{2.0, 1.0}, {-1.0, 0.5}}), .input = vec({0.5}), .t_final = 1},
        alg::RungeKutta4{.time_step = 0.05});
    const auto steps = int64_t(runs.t().size());
    const Trajectory data(Tensor::ones({2, steps, 1}) * 0.5, runs.x(), std::nullopt, runs.t());
    check(close(N.system().estimate_parameter(data, {.multi_step = true}), p, 1e-4),
          name + ": the parameters of the runs");
    const std::string text = N.system().display();
    for (const char *part : {"x1'", "x2'", "p1", "p2", "u1", "2 parameters"}) {
        check(text.find(part) != std::string::npos, name + ": the text names " + part);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int seed = 1; seed <= 5; ++seed) {
        const Vector r = rng.uniform(3, -1.0, 1.0);
        const Numbers N{r[0], r[1], r[2]};
        const std::string name = "seed " + std::to_string(seed);
        test::run_case(name, [&] {
            aux_runs(N, rng, name);
            aux_steps(N, rng, name);
            aux_linearization(N, rng, name);
            aux_estimate(N, rng, name);
        });
    }
    return test::finish("nonlin_param_sys property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
