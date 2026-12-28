// test_markov_chain_simulate - the probabilities over time
//
//   HAND       a step with two inputs, with and without limits; limits per step
//   STATED PROPERTY  the probabilities add up to 1 at every time, also at the last one and
//              for small probabilities (CORA cuts them)
//   ERROR      no probabilities, limits that leave no input, a cell without transitions

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDist.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_inputDistOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 2]: input 0 holds the state, input 1 moves it one cell up, evenly over
/// the step.
MarkovChain aux_line() {
    const auto sparse = [](const Tensor &M) { return SparseMatrix::from_dense(M); };
    const Tensor hold({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}});
    const Tensor move({{1.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}});
    const Tensor over({{1.0, 0.0, 0.5}, {0.0, 0.5, 0.0}, {0.0, 0.5, 0.5}});
    return {Partition(Tensor({{0.0, 2.0}}), {2}),
            {sparse(hold), sparse(move)},
            {sparse(hold), sparse(over)}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain = aux_line();
    MarkovProblem problem{.initial_probability = Tensor({0.0, 1.0, 0.0}),
                          .initial_inputs = Tensor({0.5, 0.5}),
                          .gamma = 1,
                          .steps = 1};
    // cell 0: input 0 stays, input 1 moves to cell 1; then a third of each input changes
    MarkovDistributions P = chain.simulate(problem);
    check(close(P.time_interval[0], {0.0, 0.0, 0.5, 0.25, 0.0, 0.25}) &&
              close(P.time_point[1], {0.0, 0.0, 1.0 / 3, 1.0 / 6, 1.0 / 6, 1.0 / 3}),
          "a step");
    // no input 1 in cell 1: its share goes to input 0
    const Tensor limits({{1.0, 1.0}, {1.0, 1.0}, {1.0, 0.0}});
    problem.input_limits = limits;
    P = chain.simulate(problem);
    check(close(P.time_point[1], {0.0, 0.0, 1.0 / 3, 1.0 / 6, 0.5, 0.0}), "a limit");
    // a preference for input 0: weights 0.8 and 0.2 on (2/3, 1/3) and (1/3, 2/3)
    problem.input_limits = std::nullopt;
    problem.free_inputs = Tensor({0.8, 0.2});
    P = chain.simulate(problem);
    check(close(P.time_point[1].slice(0, 1, 2), {0.5 * 8 / 9, 0.5 / 9}), "free_inputs");
    // ten steps with limits in the second one only
    problem.steps = 10;
    problem.input_limits =
        Tensor::ones({10, 3, 2}).slice(0, 0, 1).multiply(Tensor::ones({10, 1, 1}));
    P = chain.simulate(problem);
    check(P.time_point.size() == 11 && P.time_interval.size() == 10, "the times");
    check(close(P.time_point.back().sum(0).sum().item(), 1.0), "the distribution of the inputs");
    for (const Tensor &p : P.time_point) {
        check(close(p.sum().item(), 1.0), "the sum is 1");
    }
    // errors
    MarkovProblem none = problem, blocked = problem;
    none.initial_probability = Tensor({0.0, 0.5, 0.0});
    blocked.input_limits = Tensor::zeros({3, 2});
    MarkovChain open(chain.field());
    open.build(Tensor({{1.5}}), Tensor({{0.5}}), 1, 0);
    check(test::raises([&] { chain.simulate(none); }, Error::wrong_value) &&
              test::raises([&] { chain.simulate(blocked); }, Error::wrong_value) &&
              test::raises([&] { open.simulate(problem); }, Error::wrong_value),
          "refused: the sum 0.5, no input allowed, no transitions");
    ChecksScope off(false);
    check(chain.simulate(problem).time_point.size() == 11, "valid with checks off");
    return test::finish("markov_chain simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
