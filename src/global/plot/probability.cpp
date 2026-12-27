// probability - the plot of a probabilistic zonotope as the surface of its density
//
// The enclosing density (ProbZonotope::enclosing_probability) on its grid, one quadrilateral per
// cell; unfilled (options.filled false) it is a mesh. plot_single_gen draws the density along the
// longest probabilistic generator: a line over the state in one dimension; in more dimensions a
// line in space over the generator, with a curtain below it ("solid") or a flat grid ("mesh").
//
// Syntax:
//           plot(fig, P, dims, options);
//           plot_single_gen(fig, P, type, m, options);
//
// Inputs:
//           P - a probabilistic zonotope
//           dims - two dimensions
//           type - "solid" (default) or "mesh"
//           m - the m of the m-sigma range; optional, default P.gamma()
//
// Outputs:
//           fig - the figure with the layers of the surface or the line
//
// See also: enclosing_probability

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/plot.m
// CORA: contSet/@probZonotope/singleGenPlot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/plot/private/priv_plot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::sets::ProbZonotope;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points along the generator.
constexpr int kSamples = 200;

/// The quadrilaterals of a grid of points (rows, columns).
std::vector<std::vector<Point3>> aux_quads(const std::vector<double> &X,
                                           const std::vector<double> &Y,
                                           const std::vector<double> &Z, std::size_t columns) {
    std::vector<std::vector<Point3>> faces;
    const auto at = [&](std::size_t i) { return Point3{X[i], Y[i], Z[i]}; };
    for (std::size_t i = 0; i + columns + 1 < X.size(); ++i) {
        if (i % columns + 1 < columns) {
            faces.push_back({at(i), at(i + 1), at(i + columns + 1), at(i + columns)});
        }
    }
    return faces;
}

/// The density at distance t of a normal law of variance s^2.
double aux_density(double t, double s) {
    return std::exp(-0.5 * t * t / (s * s)) / (s * std::sqrt(2 * std::numbers::pi));
}

/// Points of the line through c along g with the density over them, m standard deviations wide.
struct Ridge {
    std::vector<Point3> floor, line;
};

/// The longest of the probabilistic generators: of a set with one, that one.
std::vector<double> aux_generator(const ProbZonotope &P) {
    const std::vector<double> G = P.generators().data();
    const auto n = std::size_t(P.dim());
    std::vector<double> best(n, 0.0);
    double length = 0;
    for (std::size_t k = 0; k + n <= G.size(); k += n) {
        const std::vector<double> g(G.begin() + std::ptrdiff_t(k),
                                    G.begin() + std::ptrdiff_t(k + n));
        const double norm = std::sqrt(std::inner_product(g.begin(), g.end(), g.begin(), 0.0));
        if (norm > length) {
            length = norm;
            best = g;
        }
    }
    return best;
}

/// The ridge of that generator, in the first two dimensions.
Ridge aux_ridge(const ProbZonotope &P, double m) {
    const std::vector<double> c = P.center().data(), g = aux_generator(P);
    const double length = std::sqrt(std::inner_product(g.begin(), g.end(), g.begin(), 0.0));
    Ridge r;
    for (int i = 0; i < kSamples; ++i) {
        const double l = m * (2.0 * i / (kSamples - 1) - 1);
        const Point3 at = {c[0] + g[0] * l, c[1] + g[1] * l, 0.0};
        r.floor.push_back(at);
        r.line.push_back({at[0], at[1], aux_density(length * l, length)});
    }
    return r;
}

/// The line over the state of a one-dimensional set: the density beyond the zonotope of the means.
std::vector<Point> aux_line(const ProbZonotope &P, double m) {
    const double c = P.center().data()[0], s = std::sqrt(P.sigma().data()[0]);
    double spread = 0;
    for (const double g : P.mean().generators().data()) {
        spread += std::fabs(g);
    }
    std::vector<Point> line;
    for (int i = 0; i < kSamples; ++i) {
        const double x = (m * s + spread) * (2.0 * i / (kSamples - 1) - 1);
        line.push_back({c + x, aux_density(std::max(std::fabs(x) - spread, 0.0), s)});
    }
    return line;
}


// Layers ------------------------------------------------------------------------------------------

/// The faces as a surface in the colors of the options.
void aux_add_surface(Figure &fig, std::vector<std::vector<Point3>> faces,
                     const PlotOptions &options) {
    const SetColors colors = priv_set_colors(fig, options);
    const std::optional<Color> fill =
        options.filled ? std::optional<Color>(colors.face) : std::nullopt;
    fig.add_surface(std::move(faces), colors.edge, fill, options.line_width.value_or(1.0),
                    options.label)
        .face_alpha = colors.alpha;
}

/// The line in space as faces of two points and, if solid, the curtain below it.
void aux_add_ridge(Figure &fig, const Ridge &r, bool solid, const PlotOptions &options) {
    const SetColors colors = priv_set_colors(fig, options);
    const double width = options.line_width.value_or(1.0);
    std::vector<std::vector<Point3>> line, below;
    for (std::size_t i = 0; i + 1 < r.line.size(); ++i) {
        line.push_back({r.line[i], r.line[i + 1]});
        below.push_back({r.floor[i], r.floor[i + 1], r.line[i + 1], r.line[i]});
    }
    fig.dimension = 3;
    fig.add_surface(std::move(line), colors.edge, std::nullopt, width, options.label);
    if (solid) {
        fig.add_surface(std::move(below), colors.edge, colors.face, 0.0, "").face_alpha =
            colors.alpha;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the density can be drawn into the figure in these dimensions.
void aux_check_figure(const Figure &fig, const PlotDims &dims) {
    if (dims.size() != 2 || (fig.dimension != 3 && !fig.layers().empty())) {
        CORA_FAIL(Error::wrong_value, std::string("the density of a probabilistic zonotope needs "
                                                  "two dimensions and a figure of its own"));
    }
}

/// Raises if the inputs of plot_single_gen are wrong.
void aux_check_inputs(const ProbZonotope &P, const std::string &type, double m) {
    if (!(type == "solid" || type == "mesh")) {
        CORA_FAIL(Error::wrong_value, "the type must be 'solid' or 'mesh', got '" + type + "'");
    }
    const std::vector<double> Sigma = P.sigma().data();
    const bool random = std::any_of(Sigma.begin(), Sigma.end(), [](double x) { return x != 0; });
    if (!(m > 0 && std::isfinite(m) && random)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("m positive and a set with a probabilistic generator"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot(Figure &fig, const ProbZonotope &P, const PlotDims &dims, const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_figure(fig, dims);
    }

    // 1. a figure in space
    fig.dimension = 3;
    // 2. the density on its grid
    const auto [X, Y, Z] = P.enclosing_probability(P.gamma(), {dims[0], dims[1]});
    // 3. as quadrilaterals
    aux_add_surface(fig, aux_quads(X.data(), Y.data(), Z.data(), std::size_t(X.size(1))), options);
}

void plot_single_gen(Figure &fig, const ProbZonotope &P, const std::string &type,
                     std::optional<double> m, const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(P, type, m.value_or(P.gamma()));
    }

    // 1. the range in standard deviations
    const double range = m.value_or(P.gamma());
    // 2. one dimension: a line in the plane, else a line in space
    if (P.dim() == 1) {
        fig.add_polyline(aux_line(P, range), priv_set_colors(fig, options).edge,
                         options.line_width.value_or(1.0), options.label);
    } else {
        aux_add_ridge(fig, aux_ridge(P, range), type == "solid", options);
    }
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
