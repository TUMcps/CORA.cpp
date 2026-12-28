// test_markov_chain_build - the transitions from a cell by points
//
//   HAND       the matrices of 4 cells, as CORA's build gives them: points inside, on a border and
//              outside
//   ERROR      points of another dimension, no points, a cell that is not there

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/build.m
// CORA: discrDynamics/@markovchain/private/priv_transitionProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 2] in both dimensions.
Partition aux_field() { return Partition(Tensor({{0.0, 2.0}, {0.0, 2.0}}), {2, 2}); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    MarkovChain chain(aux_field());
    // the center, its two reflections, and a point on the border of two cells
    for (int64_t c = 0; c < 4; ++c) {
        const double x = c % 2 == 0 ? 0.5 : 1.5, y = c < 2 ? 0.5 : 1.5;
        chain.build(Tensor({{x, y}, {2 - x, y}, {2 - x, 2 - y}, {1.0, y}}),
                    Tensor({{x, y}, {1.5, y}}), 1, c);
    }
    check(chain.nr_of_inputs() == 2, "input 0 is there, without transitions");
    // by MATLAB with the same points
    check(
        close(chain.T(1).dense(), {1,    0, 0, 0, 0,    0,   0.5, 0.5, 0,    0.25, 0,    0.25, 0.25,
                                   0.25, 0, 0, 0, 0.25, 0.5, 0.5, 0,   0.25, 0,    0.25, 0.25}),
        "at the end of the step");
    check(close(chain.OT(1).dense(), {1, 0, 0, 0, 0, 0,   0.5, 0, 0, 0, 0,   0.5, 1,
                                      0, 0, 0, 0, 0, 0.5, 0,   0, 0, 0, 0.5, 1}),
          "over the step");
    // a point outside of all cells
    chain.build(Tensor({{3.0, 0.5}, {0.5, 0.5}}), Tensor({{0.5, 0.5}}), 0, 0);
    check(close(chain.T(0).dense().slice(1, 1, 2), {0.5, 0.5, 0.0, 0.0, 0.0}), "the outside");
    // errors
    const Tensor p({{0.5, 0.5}});
    check(test::raises([&] { chain.build(Tensor({{0.5}}), p, 0, 0); }, Error::dimension_mismatch) &&
              test::raises([&] { chain.build(p, Tensor::zeros({0, 2}), 0, 0); },
                           Error::dimension_mismatch) &&
              test::raises([&] { chain.build(p, p, 0, 4); }, Error::out_of_domain),
          "refused: one dimension, no points, cell 4");
    ChecksScope off(false);
    chain.build(p, p, 0, 0);
    check(chain.T(0).dense().slice(1, 1, 2).max().item() == 1, "valid with checks off");
    return test::finish("markov_chain build");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
