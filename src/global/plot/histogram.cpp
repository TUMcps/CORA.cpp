// histogram - the probabilities of the cells of a partition of dimension 1
//
// Syntax:
//           plot_histogram(fig, C, p, options);
//           plot_histogram_bars(fig, C, p, options);
//
// Inputs:
//           fig - the figure
//           C - a partition of dimension 1 with N cells
//           p - the probability of every cell (N)
//           options - color and label; default: black steps, gray bars
//
// Outputs:
//           fig - the figure with one layer of steps, or one bar per cell

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/plotHisto.m
// CORA: discrDynamics/ProbOccupancyPrediction/plotHistobars.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/plot/road.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises unless the partition has dimension 1 and p one entry per cell.
void aux_check_inputs(const dynamics::Partition &C, const Tensor &p) {
    if (C.dim() != 1) {
        CORA_FAIL(Error::not_supported, "a histogram is over a partition of dimension 1");
    }
    if (!(p.ndim() == 1 && p.size(0) == C.nr_of_cells())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per cell");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot_histogram(Figure &fig, const dynamics::Partition &C, const Tensor &p,
                    const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(C, p);
    }

    // 1. a level step over every cell
    const std::vector<double> d = C.dividers()[0];
    const std::vector<double> values = p.data();
    std::vector<Point> line;
    // 2. two points per cell
    for (std::size_t i = 0; i < values.size(); ++i) {
        line.push_back({d[i], values[i]});
        line.push_back({d[i + 1], values[i]});
    }
    // 3. drawn black unless a color is given
    fig.add_polyline(std::move(line), options.color.value_or(Color()),
                     options.line_width.value_or(1.0), options.label);
}

void plot_histogram_bars(Figure &fig, const dynamics::Partition &C, const Tensor &p,
                         const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(C, p);
    }

    // 1. a bar from 0 to the probability over every cell
    const std::vector<double> d = C.dividers()[0];
    const std::vector<double> values = p.data();
    const Color gray = options.color.value_or(cora_color("CORA:muted"));
    // 2. one rectangle per cell
    for (std::size_t i = 0; i < values.size(); ++i) {
        const Outline bar{{d[i], 0.0}, {d[i + 1], 0.0}, {d[i + 1], values[i]}, {d[i], values[i]}};
        fig.add_polygons({bar}, Color(), gray, 1.0, i == 0 ? options.label : "", false);
    }
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
