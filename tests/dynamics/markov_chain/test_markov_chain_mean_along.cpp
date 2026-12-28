// test_markov_chain_mean_along - the mean of a dimension in the segments of another
//
//   HAND       the mean velocity at two positions, with velocities from 1 to 3 (CORA's
//              priv_avgVelocityOnPath counts them from 0); 0 where nothing is; several times
//   ERROR      no probabilities, a dimension that is not there

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_avgVelocityOnPath.m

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
    // position 0: velocities 1.5 with 0.25 and 2.5 with 0.75
    const Tensor p({0.0, 0.25, 0.0, 0.75, 0.0}), q({0.5, 0.0, 0.5, 0.0, 0.0});
    check(close(chain.mean_along({p}, 1, 0), {2.25, 0.0}), "by the centers, from the bound 1");
    check(close(chain.mean_along({p, q}, 1, 0), {2.25, 1.5}), "over two times");
    check(test::raises([&] { chain.mean_along({}, 1, 0); }, Error::dimension_mismatch) &&
              test::raises([&] { chain.mean_along({p}, 2, 0); }, Error::out_of_domain),
          "refused: no probabilities, dimension 2");
    ChecksScope off(false);
    check(close(chain.mean_along({p}, 1, 0), {2.25, 0.0}), "valid with checks off");
    return test::finish("markov_chain mean_along");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
