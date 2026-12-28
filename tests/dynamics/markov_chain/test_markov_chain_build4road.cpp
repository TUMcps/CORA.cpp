// test_markov_chain_build4road - the columns of a cell copied along the positions of a road
//
//   PROPERTY   every copied column against build with the points moved by the length of the
//              segments, random points
//   ERROR      a cell that is not in the first position, segments of two widths

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build4road.m
// CORA: discrDynamics/@markovchain/private/priv_roadTransitionCopying.m
// PROPERTY: discrDynamics/@markovchain/build4road.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

/// 40 random points from the first position cell of the velocity, moved `shift` cells along.
Tensor aux_points(uint64_t seed, double shift) {
    Rng rng(4);
    for (uint64_t k = 0; k < seed * 200; ++k) {
        rng.uniform(0.0, 1.0);
    }
    std::vector<double> x;
    for (int k = 0; k < 40; ++k) {
        x.push_back(rng.uniform(0.0, 12.0) + 3.0 * shift);
        x.push_back(rng.uniform(0.0, 3.0));
    }
    return Tensor::from_data(x, {40, 2});
}

/// Five positions of 3 m and three velocities.
Partition aux_field() { return Partition(Tensor({{0.0, 15.0}, {0.0, 3.0}}), {5, 3}); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (uint64_t seed = 1; seed <= 4; ++seed) {
        MarkovChain chain(aux_field());
        const int64_t first = 5 * int64_t(seed % 3);
        chain.build4road(aux_points(seed, 0), aux_points(seed + 10, 0), 0, first);
        for (int64_t shift = 0; shift < 5; ++shift) {
            MarkovChain moved(aux_field());
            moved.build(aux_points(seed, double(shift)), aux_points(seed + 10, double(shift)), 0,
                        first + shift);
            check(close(chain.T(0).dense().slice(1, first + shift + 1, first + shift + 2),
                        moved.T(0).dense().slice(1, first + shift + 1, first + shift + 2), 1e-12),
                  "T of a moved column");
            check(close(chain.OT(0).dense().slice(1, first + shift + 1, first + shift + 2),
                        moved.OT(0).dense().slice(1, first + shift + 1, first + shift + 2), 1e-12),
                  "OT of a moved column");
        }
    }
    // refused: a cell of the second position, segments of two widths
    const Tensor p({{0.5, 0.5}});
    MarkovChain chain(aux_field());
    check(raises([&] { chain.build4road(p, p, 0, 1); }, Error::out_of_domain), "second position");
    MarkovChain uneven(Partition(std::vector<std::vector<double>>{{0, 1, 3}, {0, 1}}));
    check(raises([&] { uneven.build4road(p, p, 0, 0); }, Error::not_supported), "two widths");
    ChecksScope off(false);
    chain.build4road(p, p, 0, 0);
    check(chain.T(0).dense().data()[2 * 16 + 2] == 1, "valid with checks off");
    return test::finish("markov_chain build4road");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
