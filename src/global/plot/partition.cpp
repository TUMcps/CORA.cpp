// partition - the cells of a partition as boxes
//
// Every cell given on two dimensions, light gray unless a color is given.
//
// Syntax:
//           plotting::plot(fig, C);
//           plotting::plot(fig, C, dims);
//           plotting::plot(fig, C, dims, options);
//           plotting::plot(fig, C, dims, options, cells);
//
// Inputs:
//           fig - the figure
//           C - a partition of dimension at least 2
//           dims - the two dimensions drawn; optional, default: the first two
//           options - the plot options
//           cells - cell numbers; optional, default: all
//
// Outputs:
//           -
//
// See also: Partition::cell_intervals

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options with light gray where no color is given.
PlotOptions aux_options(const PlotOptions &options) {
    PlotOptions drawn = options;
    if (!drawn.color) {
        drawn.color = cora_color("CORA:muted:light", 1, 1, 0.65);
    }
    return drawn;
}

/// One layer per box.
void aux_draw(Figure &fig, const std::vector<Interval> &boxes, const PlotDims &dims,
              const PlotOptions &options) {
    for (const Interval &box : boxes) {
        plot(fig, box, dims, options);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the partition cannot be drawn.
void aux_check_inputs(int64_t dim) {
    if (!(dim >= 2)) {
        CORA_FAIL(Error::not_supported, std::string("a partition of at least 2 dimensions"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot(Figure &fig, const dynamics::Partition &C, const PlotDims &dims,
          const PlotOptions &options, const std::optional<std::vector<int64_t>> &cells) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(C.dim());
    }

    // 1. light gray unless a color is given
    const PlotOptions drawn = aux_options(options);
    // 2. one box per cell
    aux_draw(fig, C.cell_intervals(cells), dims, drawn);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
