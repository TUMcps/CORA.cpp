// test_lin_prob_sys_reach - the laws of the states
//
//   HAND       x' = a x + w, a > 0, < 0 and 0: the covariance at the steps is exact
//   STATED PROPERTY  at random times the gamma-sigma ellipse of the law of every run, for every
//              initial mean and constant input, lies in the confidence set over the step
//   HAND       the choice by name, the times
//   ERROR      an input set of another dimension, a noise set, no step size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The covariances at the steps of x' = a x + w from the variance 0.01.
void aux_scalar(double a) {
    const ProbZonotope X0(Zonotope(vec({1.0}), Tensor({{0.1}})), Tensor({{0.1}}));
    const ReachSet<ProbZonotope> R =
        LinProbSys(Tensor({{a}}))
            .reach({.initial_set = X0, .t_final = 1}, alg::ProbStandard{.time_step = 0.25});
    check(R.time_point.size() == 5 && R.time_interval.size() == 4, "the steps");
    for (int k = 0; k <= 4; ++k) {
        const double t = 0.25 * k, noise = a == 0 ? t : (std::exp(2 * a * t) - 1) / (2 * a);
        check(close(R.time_point[std::size_t(k)].sigma().item(), std::exp(2 * a * t) * 0.01 + noise,
                    1e-12),
              "the covariance is exact");
    }
}

/// A spiral with inputs and noise, whose laws at random times are in the sets over the steps.
void aux_laws_over_the_steps() {
    const Tensor A({{-1.0, -4.0}, {4.0, -1.0}}), G({{0.3, 0.0}, {0.1, 0.2}});
    const LinProbSys sys(A, Tensor({{1.0}, {0.5}}), Tensor({{0.7, 0.0}, {0.0, 0.3}}));
    const double gamma = 3, dt = 0.05;
    const Zonotope means(vec({3.0, 3.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const ProbZonotope X0(means, G, gamma);
    const ReachSet<ProbZonotope> R = sys.reach(
        {.initial_set = X0, .input_set = Zonotope(vec({0.0}), Tensor({{0.2}})), .t_final = 0.5},
        alg::ProbStandard{.time_step = dt});
    Rng rng(4);
    for (int k = 0; k < 60; ++k) {
        // an initial mean, a constant input and a time within a step
        const std::vector<double> r = rng.uniform(5, -1.0, 1.0);
        const auto step = std::size_t(k % 10);
        const double t = dt * (double(step) + 0.5 * (r[3] + 1)), u = 0.2 * r[2];
        const Tensor x0 = vec({3 + 0.1 * r[0], 3 + 0.1 * r[1]});
        const Tensor mean =
            sys.linear_sys()
                .simulate({.initial_state = x0.expand_dims(0), .input = vec({u}), .t_final = t},
                          alg::Exact{.time_step = t})
                .points_at(1)
                .squeeze(0);
        const Tensor F = (A * t).expm();
        const Tensor S =
            F.matmul(X0.sigma()).matmul(F.matrix_transpose()) + sys.noise_covariance(t);
        // the support of the gamma-sigma ellipse in a direction, against that of the set
        const double phi = 3.14159 * r[4];
        const Tensor d({{std::cos(phi)}, {std::sin(phi)}}), row = d.matrix_transpose();
        const double ellipse = row.matmul(mean.expand_dims(-1)).item() +
                               gamma * std::sqrt(row.matmul(S.matmul(d)).item());
        const Zonotope set = R.time_interval[step].zonotope();
        const double bound = row.matmul(set.center().expand_dims(-1)).item() +
                             set.generators().matmul(d).abs().sum().item();
        check(ellipse <= bound + 1e-9, "the law within a step is in its confidence set");
    }
    // the sets are not wide: at the end the enclosing factor of the covariance is below 1.6
    const double wide = R.time_interval.back().interval().ball_radius().item();
    check(wide < 1.6 * R.time_point.back().interval().ball_radius().item(), "not wide");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const double a : {1.0, -1.0, 0.0}) {
        aux_scalar(a);
    }
    aux_laws_over_the_steps();
    // by name, and the laws keep gamma
    const LinProbSys sys(Tensor({{-1.0}}), Tensor({{1.0}}));
    const ProbZonotope X0(Zonotope(vec({1.0}), Tensor::zeros({0, 1})), Tensor({{0.1}}), 3);
    const ReachProblem<ProbZonotope> problem{.initial_set = X0, .t_final = 1};
    const ReachSet<ProbZonotope> R = sys.reach(problem, "prob_standard", {{"time_step", 0.5}});
    check(R.time_interval.size() == 2 && R.time_step == 0.5 && R.time_interval[0].gamma() == 3,
          "by name");
    // errors
    ReachProblem<ProbZonotope> wide = problem, noisy = problem;
    wide.input_set = Zonotope(vec({0.0, 0.0}), Tensor({{0.1, 0.1}}));
    noisy.noise_set = Zonotope(vec({0.0}), Tensor({{0.1}}));
    const alg::ProbStandard alg{.time_step = 0.5};
    check(test::raises([&] { sys.reach(wide, alg); }, Error::dimension_mismatch) &&
              test::raises([&] { sys.reach(noisy, alg); }, Error::not_supported) &&
              test::raises([&] { sys.reach(problem, alg::ProbStandard{}); }, Error::wrong_value),
          "refused: two inputs, a noise set, no step size");
    ChecksScope off(false);
    check(sys.reach(problem, alg).time_point.size() == 3, "valid with checks off");
    return test::finish("lin_prob_sys reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
