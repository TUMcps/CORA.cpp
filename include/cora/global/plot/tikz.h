// tikz - what the TikZ export of a figure offers
//
// Syntax:
//           figure().save_tikz("reach.tikz", {.standalone = true});
//
// See also: cora/global/plot/figure.h, experiments/paper/latex/cora-macs.sty (CORA's colors)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include <string>

namespace cora::plotting {

/// How a figure is written as pgfplots code. The text is the same for every call: numbers have a
/// fixed number of decimals, layers keep their order, and nothing depends on the machine.
struct TikzOptions {
    /// A complete LaTeX document (article class, pgfplots, the colors and styles it uses), so that
    /// the file compiles alone; else a tikzpicture to \input into a document.
    bool standalone = false;

    /// Colors of CORA by their names in cora-macs (CORAcolorReachSet, ...) and its `plot filled`
    /// style; a standalone file defines them itself. Without it, colors are written as RGB values.
    bool coramacs = true;

    /// Whether to remove vertices that lie within `thin_tolerance` of the line through their
    /// neighbors, as matlab2tikz's cleanfigure does; the tolerance is a fraction of the axis range.
    bool thin = true;
    /// The tolerance below which points of a path are thinned out.
    double thin_tolerance = numerics::kThinTolerance;

    /// Whether the coordinates go to files that the .tikz file reads: tables `<stem>_<k>.dat` for a
    /// figure, one `<stem>_<row>_<col>.tex` of \addplot commands per cell of a grid, which the
    /// group \inputs; styles, axes and legend stay in the .tikz file. Only save_tikz writes them.
    bool external_data = false;

    /// The size of each axes: a TeX length, e.g. "6cm" or "0.9\\linewidth"; empty is pgfplots's
    /// (in a group plot 5cm by 4cm).
    std::string width = "", height = "";

    /// The space between the axes of a group: TeX lengths.
    std::string horizontal_sep = "1.6cm", vertical_sep = "1.6cm";

    /// A font command at the start of the picture, e.g. "\\scriptsize"; empty keeps the document's.
    std::string font = "";

    /// pgfplots keys added to every axes, insets included, e.g. "rounded axis" of cora-macs.
    std::string axis_options = "";

    /// pgfplots keys of the legend's style, e.g. "inner sep=1pt, font=\\scriptsize".
    std::string legend_options = "";

    /// Where the top centre of a group's joint legend stands, a TikZ coordinate such as
    /// "group c2r1.outer south"; empty centres it below the labels of the last row.
    std::string legend_at = "";

    /// Whether the frame, the ticks and their labels lie above the layers; without it, opaque sets
    /// cover the tick marks, as pgfplots draws by default.
    bool axis_on_top = true;

    /// Whether paths are cut to the axes (with a small margin) before they are thinned: pgfplots
    /// shows only what lies within, so the file keeps no far-away points.
    bool clip = true;
};

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
