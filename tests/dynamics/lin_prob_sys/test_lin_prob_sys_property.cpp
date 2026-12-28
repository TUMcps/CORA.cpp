// test_lin_prob_sys_property - random linear stochastic systems against integrated moments
//
//   PROPERTY   the mean solves m' = A m + B u and the covariance P' = A P + P A' + C C'; the
//              gamma-sigma ellipse of the law of a run lies in the sets of the steps of reach; the
//              right-hand side is that of the mean; the sampled runs have these moments

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// PROPERTY: contDynamics/@linProbSys/initReach.m
// PROPERTY: contDynamics/@linProbSys/post.m
// PROPERTY: contDynamics/@linProbSys/private/priv_inputSolution.m
// PROPERTY: contDynamics/@linProbSys/private/priv_pexpm.m
// PROPERTY: contDynamics/@linProbSys/private/priv_tie.m
// PROPERTY: contDynamics/@linProbSys/simulate.m
// PROPERTY: contDynamics/@linProbSys/getfcn.m
// PROPERTY: contDynamics/@linProbSys/display.m
// PROPERTY: contDynamics/@linProbSys/getPrintSystemInfo.m
// CORA: contDynamics/@linProbSys/initReach.m
// CORA: contDynamics/@linProbSys/post.m
// CORA: contDynamics/@linProbSys/private/priv_inputSolution.m
// CORA: contDynamics/@linProbSys/private/priv_pexpm.m
// CORA: contDynamics/@linProbSys/private/priv_tie.m
// CORA: contDynamics/@linProbSys/simulate.m
// CORA: contDynamics/@linProbSys/getfcn.m
// CORA: contDynamics/@linProbSys/display.m
// CORA: contDynamics/@linProbSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/display.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/flow_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

constexpr double kGamma = 3, kStep = 0.05;

/// x' = A x + B u + C w of two states, one input and two noises, row-major.
struct Numbers {
    Vector A, B, C;

    /// The system of the numbers.
    LinProbSys system() const {
        return LinProbSys(Tensor::from_data(A, {2, 2}), Tensor::from_data(B, {2, 1}),
                          Tensor::from_data(C, {2, 2}));
    }

    /// The mean (2) and the covariance (4) after t from the mean m and the covariance P.
    Vector moments(const Vector &m, const Vector &P, double u, double t) const {
        const auto rate = [&](const Vector &y, double) {
            Vector out(6, 0.0);
            for (std::size_t i = 0; i < 2; ++i) {
                out[i] = A[2 * i] * y[0] + A[2 * i + 1] * y[1] + B[i] * u;
                for (std::size_t j = 0; j < 2; ++j) {
                    for (std::size_t k = 0; k < 2; ++k) {
                        out[2 + 2 * i + j] += A[2 * i + k] * y[2 + 2 * k + j] +
                                              y[2 + 2 * i + k] * A[2 * j + k] +
                                              C[2 * i + k] * C[2 * j + k];
                    }
                }
            }
            return out;
        };
        return test::flow(rate, {m[0], m[1], P[0], P[1], P[2], P[3]}, t, 100);
    }
};

/// The sets of three steps hold the laws of the runs.
void aux_laws(const Numbers &N, Rng &rng, const std::string &name) {
    const Vector center = rng.uniform(2, -2.0, 2.0);
    const Vector G = rng.uniform(4, -0.3, 0.3);
    const Tensor factor = Tensor::from_data(G, {2, 2});
    const ProbZonotope X0(Zonotope(vec(center), Tensor({{0.1, 0.0}, {0.0, 0.1}})), factor, kGamma);
    const Zonotope U(vec({0.5}), Tensor({{0.2}}));
    const alg::ProbStandard options{.time_step = kStep};
    std::vector<ProbStep> steps = {N.system().init_reach(X0, U, options)};
    for (int k = 0; k < 2; ++k) {
        steps.push_back(N.system().post(steps.back(), U, options));
    }
    const Vector P0 = X0.sigma().data();
    for (int r = 0; r < 40; ++r) {
        Vector f = rng.uniform(3, -1.0, 1.0);
        for (double &v : f) {
            v = r % 2 == 0 ? (v < 0 ? -1.0 : 1.0) : v;
        }
        // a corner or an inner point: the start, the input, the time and a direction
        const Vector x0 = {center[0] + 0.1 * f[0], center[1] + 0.1 * f[1]};
        const double u = 0.5 + 0.2 * f[2], inside = rng.uniform(0.0, 1.0);
        const double phi = rng.uniform(-3.14159, 3.14159);
        const Vector d = {std::cos(phi), std::sin(phi)};
        for (std::size_t k = 0; k < steps.size(); ++k) {
            for (const bool end : {false, true}) {
                const double t = kStep * (double(k) + (end ? 1.0 : inside));
                const Vector y = N.moments(x0, P0, u, t);
                const double variance =
                    d[0] * d[0] * y[2] + d[0] * d[1] * (y[3] + y[4]) + d[1] * d[1] * y[5];
                const double ellipse = d[0] * y[0] + d[1] * y[1] + kGamma * std::sqrt(variance);
                const ProbZonotope &law = end ? steps[k].time_point : steps[k].time_interval;
                const Zonotope set = law.zonotope();
                const double bound = set.support_function(vec(d)).item();
                check(ellipse <= bound + 1e-8, name + ": the law lies in the set");
            }
        }
    }
}

/// The right-hand side, and the moments of 20000 runs within five standard errors.
void aux_runs(const Numbers &N, Rng &rng, const std::string &name) {
    const Vector x = rng.uniform(2, -1.0, 1.0);
    const double u = rng.uniform(-1.0, 1.0);
    const Vector flow = {N.A[0] * x[0] + N.A[1] * x[1] + N.B[0] * u,
                         N.A[2] * x[0] + N.A[3] * x[1] + N.B[1] * u};
    check(close(N.system().dynamics(vec(x), vec({u})), flow, 1e-12), name + ": f");
    const int64_t count = 20000;
    const Tensor starts = vec(x).expand_dims(0) + Tensor::zeros({count, 2});
    const Trajectory T = N.system().simulate(
        {.initial_state = starts, .input = vec({u}), .t_final = 0.5}, {.time_step = 0.25}, rng);
    const Tensor end = T.points_at(int64_t(T.t().size()) - 1);
    // the moments of the sample against those integrated
    const Tensor mean = end.sum(0) * (1.0 / double(count)), off = end - mean;
    const Tensor S = off.matrix_transpose().matmul(off) * (1.0 / double(count));
    const Vector y = N.moments(x, Vector(4, 0.0), u, 0.5);
    for (std::size_t i = 0; i < 2; ++i) {
        const double sigma = std::sqrt(y[2 + 3 * i]);
        check(std::abs(mean.data()[i] - y[i]) <= 5 * sigma / std::sqrt(double(count)) + 1e-9,
              name + ": the mean of the runs");
        check(std::abs(S.data()[3 * i] - y[2 + 3 * i]) <=
                  5 * y[2 + 3 * i] * std::sqrt(2.0 / double(count)) + 1e-9,
              name + ": the variance of the runs");
    }
}

/// The numbers of the JSON text are those of A, B and C.
void aux_text(const Numbers &N, const std::string &name) {
    const std::string json = to_json(N.system());
    Vector read;
    for (std::size_t at = json.find("\"fields\""); at < json.size();) {
        const char c = json[at];
        if (c == '"') {
            at = json.find('"', at + 1) + 1;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            char *end = nullptr;
            read.push_back(std::strtod(json.c_str() + at, &end));
            at = std::size_t(end - json.c_str());
        } else {
            ++at;
        }
    }
    Vector data = N.A;
    data.insert(data.end(), N.B.begin(), N.B.end());
    data.insert(data.end(), N.C.begin(), N.C.end());
    check(read == data, name + ": the numbers of the text");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int seed = 1; seed <= 5; ++seed) {
        const Numbers N{rng.uniform(4, -2.0, 2.0), rng.uniform(2, -1.0, 1.0),
                        rng.uniform(4, -0.6, 0.6)};
        const std::string name = "seed " + std::to_string(seed);
        test::run_case(name, [&] {
            aux_laws(N, rng, name);
            aux_runs(N, rng, name);
            aux_text(N, name);
        });
    }
    return test::finish("lin_prob_sys property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
