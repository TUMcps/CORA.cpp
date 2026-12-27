// test_plot_markov_chain - the plots of a Markov chain
//
//   HAND       the shades of two cells, over a plane of three dimensions summed up; the three
//   figures
//              of the transitions
//   ERROR      one dimension, a vector of another size, a cell that is not there

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/plotP.m
// CORA: discrDynamics/@markovchain/plot.m
// CORA: discrDynamics/@markovchain/plot_reach.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using namespace cora::plotting;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    MarkovChain chain(Partition(Tensor({{0.0, 2.0}, {0.0, 2.0}, {0.0, 2.0}}), {2, 2, 2}));
    // 0.2 in cell 0 and in cell 4 above it, 0.2 in cell 1, the rest outside
    const Tensor p({0.4, 0.2, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0});
    Figure fig;
    plot_probability(fig, chain, p, {0, 1}, {.color = "CORA:blue"});
    check(fig.layers().size() == 2 && fig.layers()[0].face.r > fig.layers()[1].face.r &&
              fig.layers()[1].polygons.front()[0][0] == 0,
          "two shades, the darker one at the cells 0 and 4");
    // the transitions from cell 0
    chain.build(Tensor({{1.5, 0.5, 0.5}}), Tensor({{0.5, 0.5, 0.5}, {1.5, 0.5, 0.5}}), 0, 0);
    const FigureGrid grid = plot_transitions(chain, 0, 0);
    check(grid.cols() == 3 && !grid.at(0, 0).layers().empty() && !grid.at(0, 2).layers().empty(),
          "three figures");
    check(test::raises([&] { plot_probability(fig, chain, p, {0}); }, Error::wrong_value) &&
              test::raises([&] { plot_probability(fig, chain, Tensor({1.0})); },
                           Error::dimension_mismatch) &&
              test::raises([&] { plot_transitions(chain, 0, 8); }, Error::out_of_domain),
          "refused: one dimension, one state, cell 8");
    ChecksScope off(false);
    Figure other;
    plot_probability(other, chain, p);
    check(!other.layers().empty(), "valid with checks off");
    return test::finish("plot markov_chain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
