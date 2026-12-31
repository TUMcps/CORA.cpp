// halfspaces - the halfspaces of a polytope, one region each
//
// Every inequality of the polytope as its own region, faint, so that overlaps add up. A row whose
// normal has entries outside the dimensions drawn projects to the whole plane and is left out.
//
// Syntax:
//           plot_halfspaces(fig, P, dims, options);
//
// Inputs:
//           P - a polytope
//           dims - two dimensions
//
// Outputs:
//           fig - the figure with one region layer per halfspace
//
// See also: plot

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polytope/plotHalfspaces.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/plot/private/priv_plot.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using cora::sets::Polytope;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A region for every row of A x <= b that the two dimensions can show.
void aux_add_rows(Figure &fig, const std::vector<double> &A, const std::vector<double> &b,
                  const PlotDims &dims, const PlotOptions &options) {
    const std::size_t n = A.size() / std::max<std::size_t>(b.size(), 1);
    const auto x = std::size_t(dims[0]), y = std::size_t(dims[1]);
    const SetColors colors = priv_set_colors(fig, options);
    for (std::size_t i = 0; i < b.size(); ++i) {
        bool outside = false;
        for (std::size_t d = 0; d < n; ++d) {
            outside = outside || (d != x && d != y && A[i * n + d] != 0);
        }
        // a row with other entries projects to the whole plane
        if (!outside) {
            Figure::Layer &region = fig.add_region({{{A[i * n + x], A[i * n + y]}, b[i]}},
                                                   colors.edge, colors.face, options.label);
            region.face_alpha = options.face_alpha.value_or(0.2 / double(b.size()));
            region.band_width = priv_band_width(options);
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless dims names two dimensions of P.
void aux_check_inputs(const Polytope &P, const PlotDims &dims) {
    const int64_t n = P.dim();
    if (dims.size() != 2 || dims[0] < 0 || dims[0] >= n || dims[1] < 0 || dims[1] >= n) {
        CORA_FAIL(Error::wrong_value, std::string("two dimensions of the polytope are needed"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot_halfspaces(Figure &fig, const Polytope &P, const PlotDims &dims,
                     const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(P, dims);
    }

    // 1. the inequalities
    const Polytope::Constraints C = P.constraints();
    const std::vector<double> A = C.A.data(), b = C.b.data();
    // 2. nothing to plot without one
    if (b.empty()) {
        warn(Warning::fallback, "the polytope has no halfspaces: nothing to plot");
    }
    // 3. a region each
    aux_add_rows(fig, A, b, dims, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
