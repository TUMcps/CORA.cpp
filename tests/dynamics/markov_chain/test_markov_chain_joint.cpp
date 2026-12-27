// test_markov_chain_joint - the chain of the pairs of state and input
//
//   HAND       the entries of T, gamma and projection of two inputs
//   STATED PROPERTY  a step of the joint chain is a step of simulate
//   ERROR      gamma = 0, a chain without inputs

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/convertTransitionMatrix.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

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
    const JointChain J = chain.joint(1);
    const Tensor T = J.T.dense(), G = J.gamma.dense();
    // the pair of cell 0 (state 1) and input 1 is 3; it goes to cell 1 (state 2), so to 5
    check(T.data()[33] == 1 && T.data()[14] == 1 && T.data()[26] == 0, "the pairs");
    check(close(G.slice(0, 2, 4).slice(1, 2, 4), {2.0 / 3, 1.0 / 3, 1.0 / 3, 2.0 / 3}) &&
              G.data()[2] == 0,
          "the change of the inputs within a state");
    // a step from cell 0 with both inputs
    const Tensor p({0.0, 1.0, 0.0}), u({0.5, 0.5});
    const MarkovDistributions P =
        chain.simulate({.initial_probability = p, .initial_inputs = u, .gamma = 1, .steps = 1});
    const Tensor pairs = P.time_point[0].reshape({6, 1});
    check(close(P.time_point[1].reshape({6, 1}), G.matmul(T.matmul(pairs))) &&
              close(P.time_interval[0].reshape({6, 1}), J.OT.dense().matmul(pairs)) &&
              close(J.projection.dense().matmul(pairs).squeeze(1), p),
          "a step of simulate");
    check(test::raises([&] { chain.joint(0); }, Error::wrong_value) &&
              test::raises([&] { MarkovChain(chain.field()).joint(1); }, Error::wrong_value),
          "refused: gamma = 0, no inputs");
    ChecksScope off(false);
    check(chain.joint(1).T.rows() == 6, "valid with checks off");
    return test::finish("markov_chain joint");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
