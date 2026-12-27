// test_markov_chain_marginal - the probability of the segments of a dimension
//
//   HAND       both dimensions of four cells, the outside left out; the sum over the inputs
//   ERROR      a vector of another size, a dimension that is not there

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells of [0, 2] x [1, 3], cut at 1 and at 2.
MarkovChain aux_chain() { return MarkovChain(Partition(Tensor({{0.0, 2.0}, {1.0, 3.0}}), {2, 2})); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain = aux_chain();
    const Tensor p({0.1, 0.2, 0.3, 0.4, 0.0});
    check(close(chain.marginal(p, 0), {0.6, 0.3}) && close(chain.marginal(p, 1), {0.5, 0.4}),
          "both dimensions");
    const Tensor pairs = p.expand_dims(1).matmul(Tensor({{0.25, 0.75}}));
    check(close(chain.marginal(pairs, 0), {0.6, 0.3}), "summed over the inputs");
    check(test::raises([&] { chain.marginal(Tensor({1.0}), 0); }, Error::dimension_mismatch) &&
              test::raises([&] { chain.marginal(p, 2); }, Error::out_of_domain),
          "refused: one state, dimension 2");
    ChecksScope off(false);
    check(close(chain.marginal(p, 0), {0.6, 0.3}), "valid with checks off");
    return test::finish("markov_chain marginal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
