// test_markov_chain_initial_probability - the probability of the states of a set
//
//   HAND       a box over two cells and the outside
//   ERROR      a set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/initialProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using namespace cora::sets;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 2] in both dimensions.
Partition aux_field() { return Partition(Tensor({{0.0, 2.0}, {0.0, 2.0}}), {2, 2}); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain(aux_field());
    // a quarter each outside and in cell 0, half in cell 1
    const Interval box(vec({-0.5, 0.0}), vec({1.5, 1.0}));
    check(close(chain.initial_probability(box), {0.25, 0.5, 0.25, 0.0, 0.0}), "the shares");
    check(test::raises([&] { chain.initial_probability(Interval(vec({0.0}), vec({1.0}))); },
                       Error::dimension_mismatch),
          "refused: a set of one dimension");
    ChecksScope off(false);
    check(chain.initial_probability(box).size(0) == 5, "valid with checks off");
    return test::finish("markov_chain initial_probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
