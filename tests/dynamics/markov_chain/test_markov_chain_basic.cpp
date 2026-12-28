// test_markov_chain_basic - the transition matrices of a Markov chain
//
//   HAND       the matrices of both inputs
//   ERROR      an input that is not there

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/get.m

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
    check(close(chain.T(0).dense(), {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}) &&
              close(chain.T(1).dense(), {1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}),
          "T of both inputs");
    check(test::raises([&] { chain.T(2); }, Error::out_of_domain) &&
              test::raises([&] { chain.OT(-1); }, Error::out_of_domain),
          "refused: inputs 2 and -1");
    ChecksScope off(false);
    check(chain.OT(0).nnz() == 3, "valid with checks off");
    return test::finish("markov_chain basic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
