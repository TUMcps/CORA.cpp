// test_linear_sys_reach_enclosure - linear_sys reach encloses: the true trajectories, both time
//
// points of a step, and a known 1-D flow tightly

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reach.m
// CORA: contDynamics/@linearSys/private/priv_curvatureInput.m
// CORA: contDynamics/@linearSys/private/priv_curvatureState.m
// PROPERTY: contDynamics/@linearSys/private/priv_curvatureInput.m
// PROPERTY: contDynamics/@linearSys/private/priv_curvatureState.m
// PROPERTY: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h" // IWYU pragma: keep
#include "cora/global/rng.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_testing.h"
#include "dynamics/linear_sys/matlab_reference.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using namespace test::lin;
using matlab_reference::System;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

struct Case {
    Eigen::MatrixXd A;
    double dt;
    std::string what;
};

/// Points of the initial set pushed along the flow, at times inside every step, lie under the
/// support function of the step's enclosure in every sampled direction.
void encloses_the_trajectories(const std::string &b) {
    cora::Rng rng(3);
    const int n = 3, m = 4;
    Eigen::MatrixXd gentle(n, n), rotation = Eigen::MatrixXd::Zero(n, n);
    gentle << -0.3, 1.0, 0.0, -1.0, -0.2, 0.4, 0.0, -0.5, -0.1;
    rotation(0, 1) = 3.0;
    rotation(1, 0) = -3.0;
    rotation(2, 2) = -0.5;

    for (const Case &tc : {Case{gentle, 0.1, "gentle"}, Case{rotation, 0.3, "fast rotation"}}) {
        const Zonotope X0 = Zonotope::generate_random(rng, n, std::nullopt, m);
        const Eigen::MatrixXd c0 = host_matrix(X0.center().data(), n, 1),
                              g0 = host_matrix(X0.generators().matrix_transpose().data(), n, m);
        const Tensor A = tensor_of(tc.A);
        for (const std::string &algorithm : kAlgorithms) {
            const ReachSet<> r = LinearSys(A).reach({.initial_set = X0, .t_final = 2.0},
                                                    test::lin::algorithm(algorithm, tc.dt, 10));
            const std::string what = b + ": " + tc.what + ": " + name(algorithm);

            const int samples = 300;
            Eigen::MatrixXd beta(m, samples), dirs(n, samples), times(1, samples);
            rng.uniform(beta.data(), beta.size(), -1.0, 1.0);
            // samples of the generators, directions and times
            rng.normal(dirs.data(), dirs.size(), 1.0);
            rng.uniform(times.data(), times.size(), 0.0, 1.0);
            double worst = 1e9;
            for (std::size_t k = 0; k < r.time_interval.size(); ++k) {
                for (int i = 0; i < samples; ++i) {
                    const Eigen::MatrixXd flow = (tc.A * (double(k) + times(i)) * tc.dt).exp();
                    const Eigen::VectorXd x = flow * (c0 + g0 * beta.col(i));
                    const Eigen::VectorXd d = dirs.col(i);
                    worst = std::min(worst, (support(r.time_interval[k], d) - d.dot(x)) / d.norm());
                }
            }
            check(worst >= -1e-9,
                  what + ": a trajectory left its enclosure by " + std::to_string(-worst));
        }
    }
}

/// Each enclosure contains the time point at either end of its step.
void encloses_both_time_points(const std::string &b) {
    cora::Rng rng(7);
    const System &s = matlab_reference::three_dimensional();
    const Zonotope X0 = Zonotope::generate_random(rng, 3, std::nullopt, 4);
    Eigen::MatrixXd dirs(3, 40);
    rng.normal(dirs.data(), dirs.size(), 1.0);
    for (const std::string &algorithm : kAlgorithms) {
        const ReachSet<> r = LinearSys(system_matrix(s))
                                 .reach({.initial_set = X0, .t_final = 1.0},
                                        test::lin::algorithm(algorithm, 0.2, 6));
        double worst = 1e9;
        for (std::size_t k = 0; k < r.time_interval.size(); ++k) {
            for (int i = 0; i < 40; ++i) {
                const Eigen::VectorXd d = dirs.col(i);
                const double hull = support(r.time_interval[k], d);
                worst = std::min({worst, hull - support(r.time_point[k], d),
                                  hull - support(r.time_point[k + 1], d)});
            }
        }
        // the time points stay inside their enclosures
        check(worst >= -1e-9, b + ": " + name(algorithm) + ": a time point left its enclosure");
    }
}

/// `x' = -x` on `[1, 3]`: the upper bound of a step is the start's `3 e^{-t}`, tight to `dt²`;
/// `linear_combination` builds a symmetric zonotope and gives away up to `dt` below.
void is_tight_in_one_dimension(const std::string &b) {
    const System &s = matlab_reference::scalar();
    const double dt = s.time_step;
    for (const std::string &algorithm : kAlgorithms) {
        const ReachSet<> r = LinearSys(system_matrix(s))
                                 .reach({.initial_set = set_of(s), .t_final = 1.0},
                                        test::lin::algorithm(algorithm, dt, 8));
        for (std::size_t k = 0; k < r.time_interval.size(); ++k) {
            const double t0 = double(k) * dt;
            const double hi = support(r.time_interval[k], Eigen::VectorXd::Ones(1));
            const double lo = -support(r.time_interval[k], -Eigen::VectorXd::Ones(1));
            const std::string what = b + ": " + name(algorithm) + ": step " + std::to_string(k);
            check(hi >= 3 * std::exp(-t0) - 1e-12 && hi <= 3 * std::exp(-t0) + 1e-9 + 3 * dt * dt,
                  what + ": upper bound");
            check(lo <= std::exp(-t0 - dt) + 1e-12 &&
                      lo >= std::exp(-t0 - dt) - 3 * dt * std::exp(-t0),
                  what + ": lower bound");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        encloses_the_trajectories(b);
        encloses_both_time_points(b);
        is_tight_in_one_dimension(b);
    });
    return test::finish("linear_sys reach (enclosure)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
