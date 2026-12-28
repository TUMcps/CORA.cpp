// test_markov_chain_markov_chain - the constructors of a Markov chain
//
//   HAND       the sizes and the matrices given
//   ERROR      matrices of another size, columns that are no probabilities, T without OT

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/markovchain.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <vector>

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
    check(chain.nr_of_states() == 3 && chain.nr_of_inputs() == 2 && chain.field().dim() == 1,
          "the sizes");
    check(close(chain.OT(1).dense(), {1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.5, 0.5}), "OT");
    check(MarkovChain(chain.field()).nr_of_inputs() == 0, "without transitions");
    // errors
    const auto build = [&](const Tensor &M, int count) {
        const std::vector<SparseMatrix> T(1, SparseMatrix::from_dense(M));
        return test::raises(
            [&] {
                MarkovChain(chain.field(), T,
                            std::vector<SparseMatrix>(std::size_t(count), T.front()));
            },
            Error::wrong_input_in_constructor);
    };
    check(build(Tensor({{1.0, 0.0}, {0.0, 1.0}}), 1) && build(Tensor::ones({3, 3}), 1) &&
              build(chain.T(0).dense(), 2),
          "refused: two states, columns of the sum 3, two OT for one T");
    ChecksScope off(false);
    check(aux_line().nr_of_inputs() == 2, "valid with checks off");
    return test::finish("markov_chain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
