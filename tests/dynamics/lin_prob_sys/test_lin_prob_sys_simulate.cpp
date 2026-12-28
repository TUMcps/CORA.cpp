// test_lin_prob_sys_simulate - runs with noise
//
//   HAND       without noise the runs are those of the linear system, with the input times B
//   PROPERTY   mean and covariance of 20000 runs are those of the law, for a singular A too
//   HAND       the sampling step, equal seeds give equal runs
//   ERROR      an input or a start point of another dimension, no samples

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The states at the last time point.
Tensor aux_last(const Trajectory &T) { return T.points_at(int64_t(T.t().size()) - 1); }

/// The mean and the covariance of the ends of many runs of the double integrator.
void aux_statistics() {
    Rng rng(4);
    const LinProbSys sys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{0.0}, {1.0}}),
                         Tensor({{0.0}, {1.0}}));
    const int64_t N = 20000;
    const Trajectory T =
        sys.simulate({.initial_state = Tensor::zeros({N, 2}), .input = vec({1.0}), .t_final = 1},
                     {.time_step = 0.25}, rng);
    const Tensor x = aux_last(T), mean = x.sum(0) * (1.0 / double(N)), d = x - mean;
    const Tensor S = d.matrix_transpose().matmul(d) * (1.0 / double(N));
    // the means of 20000 samples are within 5 standard errors, sqrt(1 / 20000) = 0.007
    check(close(mean, {0.5, 1.0}, 0.035), "the mean");
    check(close(S, {1.0 / 3, 0.5, 0.5, 1.0}, 0.05), "the covariance");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // x' = -x + 2 u without noise and u = 1 ends near 2
    const LinProbSys quiet(Tensor({{-1.0}}), Tensor({{2.0}}), Tensor({{0.0}}));
    const Trajectory T = quiet.simulate(
        {.initial_state = Tensor({{0.0}, {4.0}}), .input = vec({1.0}), .t_final = 3});
    check(close(aux_last(T), {2 - 2 * std::exp(-3), 2 + 2 * std::exp(-3)}) && T.t().size() == 101,
          "without noise: the linear system, a hundred steps");
    aux_statistics();
    // random runs: reproducible, and in the confidence set for a large gamma
    const LinProbSys sys(Tensor({{-1.0}}), Tensor({{1.0}}));
    const ReachProblem<ProbZonotope> problem{
        .initial_set = ProbZonotope(Zonotope(vec({1.0}), Tensor({{0.1}})), Tensor({{0.2}}), 6),
        .input_set = Zonotope(vec({0.0}), Tensor({{0.2}})),
        .t_final = 1};
    const Tensor ends = aux_last(sys.simulate_random(problem, 100, {.time_step = 0.5}));
    check(close(ends, aux_last(sys.simulate_random(problem, 100, {.time_step = 0.5}))),
          "equal seeds, equal runs");
    const ReachSet<ProbZonotope> R = sys.reach(problem, alg::ProbStandard{.time_step = 0.1});
    const Interval last = R.time_point.back().interval();
    check(ends.max().item() <= last.sup().item() && ends.min().item() >= last.inf().item(),
          "within six standard deviations");
    // errors
    check(test::raises([&] { sys.simulate({.initial_state = Tensor({{1.0, 2.0}}), .t_final = 1}); },
                       Error::dimension_mismatch) &&
              test::raises(
                  [&] {
                      sys.simulate({.initial_state = Tensor({{1.0}}),
                                    .input = vec({1.0, 1.0}),
                                    .t_final = 1});
                  },
                  Error::dimension_mismatch) &&
              test::raises([&] { sys.simulate_random(problem, 0); }, Error::wrong_value),
          "refused: two states, two inputs, no samples");
    ChecksScope off(false);
    check(sys.simulate_random(problem, 2).points_at(0).size(0) == 2, "valid with checks off");
    return test::finish("lin_prob_sys simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
