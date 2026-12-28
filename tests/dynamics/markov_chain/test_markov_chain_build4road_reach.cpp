// test_markov_chain_build4road_reach - the columns from reachable sets copied along a road
//
//   PROPERTY   every copied column against build_reach with the sets moved by the length of the
//              segments, random boxes
//   ERROR      a cell that is not in the first position

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build4road_reach.m
// CORA: discrDynamics/@markovchain/private/priv_transitionFraction.m
// PROPERTY: discrDynamics/@markovchain/build4road_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <vector>


using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random box in the first position cell of the velocity, moved `shift` cells along.
std::vector<ReachSet<>> aux_sets(uint64_t seed, double shift) {
    Rng rng(4);
    for (uint64_t k = 0; k < seed * 200; ++k) {
        rng.uniform(0.0, 1.0);
    }
    ReachSet<> R;
    for (int k = 0; k < 3; ++k) {
        const Tensor c =
            Tensor::from_data({rng.uniform(1.0, 8.0) + 3.0 * shift, rng.uniform(0.5, 2.5)}, {2});
        const Tensor G =
            Tensor::from_data({rng.uniform(0.2, 1.0), 0.0, 0.0, rng.uniform(0.1, 0.4)}, {2, 2});
        R.time_interval.emplace_back(c, G);
    }
    R.time_point = {R.time_interval.back()};
    return {R};
}

/// Five positions of 3 m and three velocities.
Partition aux_field() { return Partition(Tensor({{0.0, 15.0}, {0.0, 3.0}}), {5, 3}); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (uint64_t seed = 1; seed <= 4; ++seed) {
        MarkovChain chain(aux_field());
        const int64_t first = 5 * int64_t(seed % 3);
        chain.build4road_reach(aux_sets(seed, 0), 0, first);
        for (int64_t shift = 0; shift < 5; ++shift) {
            MarkovChain moved(aux_field());
            moved.build_reach(aux_sets(seed, double(shift)), 0, first + shift);
            check(close(chain.T(0).dense().slice(1, first + shift + 1, first + shift + 2),
                        moved.T(0).dense().slice(1, first + shift + 1, first + shift + 2), 1e-9),
                  "T of a moved column");
            check(close(chain.OT(0).dense().slice(1, first + shift + 1, first + shift + 2),
                        moved.OT(0).dense().slice(1, first + shift + 1, first + shift + 2), 1e-9),
                  "OT of a moved column");
        }
    }
    // refused: a cell of the second position
    MarkovChain chain(aux_field());
    check(raises([&] { chain.build4road_reach(aux_sets(1, 0), 0, 1); }, Error::out_of_domain),
          "second position");
    ChecksScope off(false);
    chain.build4road_reach(aux_sets(1, 0), 0, 0);
    check(close(chain.T(0).dense().slice(1, 1, 2).sum().item(), 1.0, 1e-9), "checks off");
    return test::finish("markov_chain build4road_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
