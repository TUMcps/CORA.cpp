// test_plot_histogram - the layers of the histograms of a partition
//
// The steps and bars of two cells by hand, the refused inputs, and random cell probabilities.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/plotHisto.m
// CORA: discrDynamics/ProbOccupancyPrediction/plotHistobars.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/plotHisto.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/plotHistobars.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/road.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 3].
Partition aux_cells() { return Partition(std::vector<std::vector<double>>{{0.0, 1.0, 3.0}}); }

/// The steps go along the dividers, the bars rise from 0; random heights.
void aux_heights() {
    Rng rng(23);
    for (int run = 0; run < 10; ++run) {
        const double a = rng.uniform(0.0, 1.0), b = rng.uniform(0.0, 1.0);
        const Tensor p = test::vec({a, b});
        plotting::Figure steps;
        plotting::plot_histogram(steps, aux_cells(), p);
        const auto &line = steps.layers()[0].polygons[0];
        check(line.size() == 4 && close(line[1][0], 1.0) && close(line[1][1], a) &&
                  close(line[2][1], b),
              "steps");
        plotting::Figure bars;
        plotting::plot_histogram_bars(bars, aux_cells(), p);
        check(bars.layers().size() == 2 && close(bars.layers()[1].polygons[0][2][1], b), "bars");
    }
}

/// A partition of one dimension and one probability per cell.
void aux_refused() {
    plotting::Figure fig;
    const Partition square(std::vector<std::vector<double>>{{0.0, 1.0}, {0.0, 1.0}});
    check(
        raises([&] { plotting::plot_histogram(fig, square, Tensor({1.0})); }, Error::not_supported),
        "two dimensions");
    check(raises([&] { plotting::plot_histogram_bars(fig, aux_cells(), Tensor({1.0})); },
                 Error::dimension_mismatch),
          "one per cell");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_heights();
        aux_refused();
    });
    ChecksScope off(false);
    check(aux_cells().nr_of_cells() == 2, "the same with the checks off");
    return test::finish("plot histogram");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
