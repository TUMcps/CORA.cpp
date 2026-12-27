// test_markov_chain_stretch - a longer step
//
//   HAND       two steps, as CORA's stretch gives them; one step is the chain itself
//   STATED PROPERTY  six steps are three of the chain of two
//   ERROR      the factor 0, a cell without transitions on the way

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/stretch.m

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


// ===========================================  MAIN  =========================================== //

int main() {
    const SparseMatrix M =
        SparseMatrix::from_dense(Tensor({{1.0, 0.1, 0.0}, {0.0, 0.5, 0.5}, {0.0, 0.4, 0.5}}));
    const MarkovChain chain(Partition(Tensor({{0.0, 2.0}}), {2}), {M}, {M});
    const MarkovChain two = chain.stretch(2);
    check(close(two.T(0).dense(), {1.0, 0.15, 0.05, 0.0, 0.45, 0.5, 0.0, 0.4, 0.45}) &&
              close(two.OT(0).dense(), {1.0, 0.125, 0.025, 0.0, 0.475, 0.5, 0.0, 0.4, 0.475}),
          "two steps");
    check(close(chain.stretch(1).T(0).dense(), M.dense()), "one step");
    check(close(two.stretch(3).OT(0).dense(), chain.stretch(6).OT(0).dense()), "six steps");
    // cell 0 goes to cell 1, which has no transitions
    MarkovChain open(chain.field());
    open.build(Tensor({{1.5}}), Tensor({{0.5}}), 0, 0);
    check(test::raises([&] { chain.stretch(0); }, Error::wrong_value) &&
              test::raises([&] { open.stretch(2); }, Error::wrong_value),
          "refused: no step, no transitions");
    ChecksScope off(false);
    check(chain.stretch(2).nr_of_inputs() == 1, "valid with checks off");
    return test::finish("markov_chain stretch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
