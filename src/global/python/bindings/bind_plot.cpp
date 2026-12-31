// bind_plot - the Python binding of plot
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/options.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/plot/road.h"
#include "cora/global/plot/tikz.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "global/python/bindings/bindings.h"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::plotting;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The plotting logic is C++ (plot/plot.h): a Figure collects layers, Python draws them.
/// A color from Python: a CORA identifier ("CORA:red") or an RGB triple.
Color color_of(const py::handle &value) {
    if (py::isinstance<py::str>(value)) {
        return Color(py::cast<std::string>(value));
    }
    const std::vector<double> rgb = py::cast<std::vector<double>>(value);
    if (rgb.size() != 3) {
        CORA_FAIL(Error::wrong_value, "a color is a CORA identifier such as "
                                      "'CORA:red' or an (r, g, b) triple");
    }
    return Color(rgb[0], rgb[1], rgb[2]);
}

/// The plot options given as keyword arguments, named as in PlotOptions.
PlotOptions options_of(const py::kwargs &kwargs) {
    PlotOptions o;
    const std::vector<std::string> known = {
        "label",      "color",  "face_color",   "edge_color", "face_alpha",  "line_width",
        "unify",      "filled", "edge_overlay", "set",        "time_points", "step",
        "num_colors", "cidx",   "zorder",       "band_width"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of a layer, by keyword
        if (key == "label") {
            o.label = py::cast<std::string>(item.second);
        } else if (key == "color") {
            o.color = color_of(item.second);
        } else if (key == "face_color") {
            o.face_color = color_of(item.second);
        } else if (key == "edge_color") {
            o.edge_color = color_of(item.second);
        } else if (key == "face_alpha") {
            o.face_alpha = py::cast<double>(item.second);
        } else if (key == "line_width") {
            o.line_width = py::cast<double>(item.second);
        } else if (key == "unify") {
            o.unify = py::cast<bool>(item.second);
        } else if (key == "filled") {
            o.filled = py::cast<bool>(item.second);
        }
        // the edge as a layer of its own above all others
        else if (key == "edge_overlay") {
            o.edge_overlay = py::cast<bool>(item.second);
        } else if (key == "set") {
            o.set = py::cast<std::string>(item.second);
        } else if (key == "time_points") {
            o.time_points = py::cast<bool>(item.second);
        }
        // how the sets are drawn over time and in color
        else if (key == "step") {
            o.step = py::cast<int>(item.second);
        } else if (key == "num_colors") {
            o.num_colors = py::cast<int>(item.second);
        } else if (key == "cidx") {
            o.cidx = py::cast<int>(item.second);
        } else if (key == "zorder") {
            o.zorder = py::cast<int>(item.second);
        } else if (key == "band_width") {
            o.band_width = py::cast<double>(item.second);
        } else {
            CORA_FAIL(Error::redundant_name_value_pair,
                      "unknown option '" + key + "'" + did_you_mean(key, known));
        }
    }
    return o;
}

/// The TikZ options given as keyword arguments, named as in TikzOptions.
TikzOptions tikz_options_of(const py::kwargs &kwargs) {
    TikzOptions o;
    const std::vector<std::string> known = {
        "standalone",   "coramacs",       "thin",           "thin_tolerance", "external_data",
        "width",        "height",         "horizontal_sep", "vertical_sep",   "font",
        "axis_options", "legend_options", "legend_at",      "axis_on_top",    "clip"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of the TikZ output, by keyword
        if (key == "standalone") {
            o.standalone = py::cast<bool>(item.second);
        } else if (key == "coramacs") {
            o.coramacs = py::cast<bool>(item.second);
        } else if (key == "thin") {
            o.thin = py::cast<bool>(item.second);
        } else if (key == "thin_tolerance") {
            o.thin_tolerance = py::cast<double>(item.second);
        } else if (key == "external_data") {
            o.external_data = py::cast<bool>(item.second);
        } else if (key == "width") {
            o.width = py::cast<std::string>(item.second);
        } else if (key == "height") {
            o.height = py::cast<std::string>(item.second);
        } else if (key == "horizontal_sep") {
            o.horizontal_sep = py::cast<std::string>(item.second);
        } else if (key == "vertical_sep") {
            o.vertical_sep = py::cast<std::string>(item.second);
        }
        // the keys of the axes and the legend, as pgfplots reads them
        else if (key == "font") {
            o.font = py::cast<std::string>(item.second);
        } else if (key == "axis_options") {
            o.axis_options = py::cast<std::string>(item.second);
        } else if (key == "legend_options") {
            o.legend_options = py::cast<std::string>(item.second);
        } else if (key == "legend_at") {
            o.legend_at = py::cast<std::string>(item.second);
        } else if (key == "axis_on_top") {
            o.axis_on_top = py::cast<bool>(item.second);
        } else if (key == "clip") {
            o.clip = py::cast<bool>(item.second);
        } else {
            CORA_FAIL(Error::redundant_name_value_pair,
                      "unknown option '" + key + "'" + did_you_mean(key, known));
        }
    }
    return o;
}

/// A corner from Python: "lower right" or "lower_right", "best", ....
Corner corner_of(std::string name) {
    for (char &c : name) {
        c = c == ' ' || c == '-' ? '_' : c;
    }
    const std::vector<std::pair<std::string, Corner>> all = {{"best", Corner::best},
                                                             {"upper_left", Corner::upper_left},
                                                             {"upper_right", Corner::upper_right},
                                                             {"lower_left", Corner::lower_left},
                                                             {"lower_right", Corner::lower_right}};
    std::vector<std::string> known;
    for (const auto &[key, corner] : all) {
        if (key == name) {
            return corner;
        }
        known.push_back(key);
    }
    CORA_FAIL(Error::wrong_value, "at is one of 'best', 'upper left', "
                                  "'upper right', 'lower left', 'lower right', not '" +
                                      name + "'" + did_you_mean(name, known));
}

// the colors as triples
py::tuple rgb(const Color &c) { return py::make_tuple(c.r, c.g, c.b); }

/// A layer of a figure as a dict, for the code that draws it.
py::dict layer_dict(const Figure::Layer &l) {
    py::dict d;
    // the kind by name
    switch (l.kind) {
    case Figure::Kind::polygons:
        d["kind"] = "polygons";
        break;
    case Figure::Kind::polyline:
        d["kind"] = "polyline";
        break;
    case Figure::Kind::points:
        d["kind"] = "points";
        break;
    case Figure::Kind::region:
        d["kind"] = "region";
        break;
    case Figure::Kind::region_edge:
        d["kind"] = "region_edge";
        break;
    case Figure::Kind::surface:
        d["kind"] = "surface";
        break;
    }
    py::list polygons, faces;
    // the polygons and faces of a layer as arrays
    for (const Outline &p : l.polygons) {
        polygons.append(polygon_array(p));
    }
    for (const std::vector<Point3> &f : l.faces) {
        faces.append(points3_array(f));
    }
    d["polygons"] = polygons;
    d["faces"] = faces;
    d["edge"] = rgb(l.edge);
    d["face"] = l.filled || l.kind == Figure::Kind::region || l.kind == Figure::Kind::region_edge
                    ? py::object(rgb(l.face))
                    : py::none();
    d["unify"] = l.unify;
    d["face_alpha"] = l.face_alpha;
    d["dashed"] = l.dashed;
    d["line_width"] = l.line_width;
    d["radius"] = l.radius;
    // the rows of a region as an array (rows, 3): the normal and the offset
    py::array_t<double> rows({static_cast<py::ssize_t>(l.rows.size()), py::ssize_t(3)});
    auto row_values = rows.mutable_unchecked<2>();
    for (std::size_t i = 0; i < l.rows.size(); ++i) {
        const py::ssize_t k = static_cast<py::ssize_t>(i);
        row_values(k, 0) = l.rows[i].a[0];
        row_values(k, 1) = l.rows[i].a[1];
        row_values(k, 2) = l.rows[i].b;
    }
    d["rows"] = rows;
    d["band_width"] = l.band_width;
    d["cut"] = l.cut ? py::cast(*l.cut) : py::object(py::none());
    d["anchored"] = !l.anchors.empty();
    d["style"] = l.style;
    d["label"] = l.label;
    d["zorder"] = l.zorder;
    return d;
}

/// The face and the edge of the region of the rows (a0, a1, b), or of banded polygons, in a box,
/// as two lists of arrays; a closed edge repeats its first point.
py::tuple
region_shape_arrays(const py::array_t<double, py::array::c_style | py::array::forcecast> &rows,
                    double x0, double x1, double y0, double y1, double band_width,
                    const std::vector<Outline> &polygons, std::optional<std::array<double, 4>> cut,
                    std::optional<std::array<double, 2>> band_box, bool unify) {
    // the region of the rows, or the polygons
    Figure::Layer region{polygons.empty() ? Figure::Kind::region : Figure::Kind::polygons,
                         polygons,
                         {},
                         Color(),
                         Color()};
    region.cut = cut;
    region.band_box = band_box;
    region.unify = unify;
    auto view = rows.unchecked<2>();
    for (py::ssize_t i = 0; i < view.shape(0); ++i) {
        region.rows.push_back({{view(i, 0), view(i, 1)}, view(i, 2)});
    }
    region.band_width = band_width;
    // the face and the edge in the box
    const Figure::RegionShape shape = Figure::region_shape(region, x0, x1, y0, y1);
    py::list faces, edges;
    for (const Outline &p : shape.faces) {
        faces.append(polygon_array(p));
    }
    // the open pieces of the edge, then the closed ones with their first point repeated
    for (const Outline &p : shape.lines) {
        edges.append(polygon_array(p));
    }
    for (Outline p : shape.loops) {
        p.push_back(p.front());
        edges.append(polygon_array(p));
    }
    return py::make_tuple(faces, edges);
}

/// Figure `plot` for Python.
auto aux_figure_plot_set(Figure &fig, const ContSet &S, const std::vector<int64_t> &dims,
                         const py::kwargs &kwargs) {
    plot(fig, S, dims, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_reach_set(Figure &fig, const ReachSet<> &R, const std::vector<int64_t> &dims,
                               const py::kwargs &kwargs) {
    plot(fig, R, dims, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_specification(Figure &fig, const Specification &spec,
                                   const std::vector<int64_t> &dims, const py::kwargs &kwargs) {
    plot(fig, spec, dims, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_trajectory(Figure &fig, const Trajectory &T, const std::vector<int64_t> &dims,
                                const py::kwargs &kwargs) {
    plot(fig, T, dims, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_partition(Figure &fig, const Partition &C, const std::vector<int64_t> &dims,
                               const py::kwargs &kwargs) {
    // the keyword cells picks the cells, the others are plot options
    py::kwargs options = py::reinterpret_borrow<py::kwargs>(kwargs.attr("copy")());
    std::optional<std::vector<int64_t>> cells;
    if (options.contains("cells")) {
        cells = py::cast<std::optional<std::vector<int64_t>>>(options.attr("pop")("cells"));
    }
    plot(fig, C, dims, options_of(options), cells);
}

/// Figure `plot` for Python.
auto aux_figure_plot_taylm(Figure &fig, const std::vector<Taylm> &T,
                           const std::vector<int64_t> &dims, const py::kwargs &kwargs) {
    plot(fig, T, dims, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_probability(Figure &fig, const ProbZonotope &P,
                                 const std::vector<int64_t> &dims, const py::kwargs &kwargs) {
    plot(fig, P, dims, options_of(kwargs));
}

/// Figure `plot_halfspaces` for Python.
auto aux_figure_plot_halfspaces(Figure &fig, const Polytope &P, const std::vector<int64_t> &dims,
                                const py::kwargs &kwargs) {
    plot_halfspaces(fig, P, dims, options_of(kwargs));
}

/// Figure `plot_road` for Python: the shaded deviation segments.
auto aux_figure_plot_road(Figure &fig, const Road &R, const py::object &p,
                          const std::optional<py::object> &dev, std::optional<double> normalization,
                          const std::optional<std::vector<int64_t>> &segments,
                          const py::kwargs &kwargs) {
    std::optional<Tensor> deviations;
    if (dev && !dev->is_none()) {
        deviations = tensor_of(*dev, "dev");
    }
    plot(fig, R, tensor_of(p, "p"), deviations, {options_of(kwargs), normalization, segments});
}

/// Figure `plot_path` for Python.
auto aux_figure_plot_path(Figure &fig, const Road &R,
                          const std::optional<std::vector<int64_t>> &segments,
                          const py::kwargs &kwargs) {
    plot_path(fig, R, segments, options_of(kwargs));
}

/// Figure `plot_vehicle` for Python.
auto aux_figure_plot_vehicle(Figure &fig, const Road &R, int64_t segment, int64_t deviation,
                             const ContSet &body, const py::kwargs &kwargs) {
    plot_vehicle(fig, R, segment, deviation, body, options_of(kwargs));
}

/// Figure `plot_histogram` for Python.
auto aux_figure_plot_histogram(Figure &fig, const Partition &C, const py::object &p,
                               const py::kwargs &kwargs) {
    plot_histogram(fig, C, tensor_of(p, "p"), options_of(kwargs));
}

/// Figure `plot_histogram_bars` for Python.
auto aux_figure_plot_histogram_bars(Figure &fig, const Partition &C, const py::object &p,
                                    const py::kwargs &kwargs) {
    plot_histogram_bars(fig, C, tensor_of(p, "p"), options_of(kwargs));
}

/// Figure `plot_zono` for Python.
auto aux_figure_plot_zono(Figure &fig, const ConZonotope &cz, const std::vector<int64_t> &dims,
                          const py::kwargs &kwargs) {
    plot_zono(fig, cz, dims, {.filled = false}, options_of(kwargs));
}

/// Figure `plot_splits` for Python.
template <class S>
auto aux_figure_plot_splits(Figure &fig, const S &set, int splits, const std::vector<int64_t> &dims,
                            const py::kwargs &kwargs) {
    plot_splits(fig, set, splits, dims, options_of(kwargs));
}

/// Figure `plot_single_gen` for Python.
auto aux_figure_plot_single_gen(Figure &fig, const ProbZonotope &P, const std::string &type,
                                std::optional<double> m, const py::kwargs &kwargs) {
    plot_single_gen(fig, P, type, m, options_of(kwargs));
}

/// Figure `plot` for Python.
auto aux_figure_plot_points(Figure &fig, const py::object &data, const std::vector<int64_t> &dims,
                            const py::kwargs &kwargs) {
    // points (N, n)
    plot(fig, tensor_of(data, "the points"), dims, options_of(kwargs));
}

/// Figure `plot_density` for Python.
auto aux_figure_plot_density(Figure &fig, const ReachSet<ProbZonotope> &R,
                             const std::vector<int64_t> &dims, double m, const py::kwargs &kwargs) {
    plot_density(fig, R, dims, options_of(kwargs), m);
}

/// Figure `plot_probability` for Python.
auto aux_figure_plot_cells(Figure &fig, const MarkovChain &chain, const py::object &p,
                           const std::vector<int64_t> &dims, const py::kwargs &kwargs) {
    plot_probability(fig, chain, tensor_of(p, "p"), dims, options_of(kwargs));
}

/// Figure `plot_over_time` for Python.
auto aux_figure_plot_over_time_reach_set(Figure &fig, const ReachSet<> &R, int64_t dim,
                                         const py::kwargs &kwargs) {
    plot_over_time(fig, R, dim, options_of(kwargs));
}

/// Figure `plot_over_time` for Python.
auto aux_figure_plot_over_time_trajectory(Figure &fig, const Trajectory &T, int64_t dim,
                                          const py::kwargs &kwargs) {
    // a dimension of the trajectories over their times
    plot_over_time(fig, T, dim, options_of(kwargs));
}

/// Figure `plot_rand_point` for Python.
auto aux_figure_plot_rand_point(Figure &fig, const ContSet &S, const std::vector<int64_t> &dims,
                                int64_t N, std::optional<std::reference_wrapper<Rng>> rng,
                                const py::kwargs &kwargs) {
    // without a generator the points are those of a fresh Rng(kSeed)
    if (rng) {
        plot_rand_point(fig, S, dims, N, rng->get(), options_of(kwargs));
    } else {
        plot_rand_point(fig, S, dims, N, options_of(kwargs));
    }
}

/// Figure `layers` for Python.
auto aux_figure_layers(const Figure &fig) {
    py::list layers;
    for (const Figure::Layer &l : fig.layers()) {
        layers.append(layer_dict(l));
    }
    return layers;
}

/// Figure `take_layers` for Python.
auto aux_figure_take_layers(Figure &fig) {
    py::list layers;
    for (const Figure::Layer &l : fig.take_layers()) {
        layers.append(layer_dict(l));
    }
    return layers;
}

/// Figure `limits` for Python.
auto aux_figure_limits(const Figure &fig, double pw, double ph) {
    const Figure::Limits l = fig.limits(pw, ph);
    return py::make_tuple(l.x0, l.x1, l.y0, l.y1, l.z0, l.z1);
}

/// Figure `zoom` for Python.
auto aux_figure_zoom(Figure &fig, std::array<double, 2> x, std::array<double, 2> y,
                     const std::string &at, std::array<double, 2> size,
                     std::optional<std::array<double, 4>> box, bool tick_labels,
                     std::optional<std::vector<double>> xticks,
                     std::optional<std::vector<double>> yticks, bool scale_bands) {
    // the inset of the region x times y
    fig.zoom({.x = x,
              .y = y,
              .at = corner_of(at),
              .size = size,
              .box = box,
              .tick_labels = tick_labels,
              .scale_bands = scale_bands,
              .xticks = std::move(xticks),
              .yticks = std::move(yticks)});
}

/// Figure `zoom_layout` for Python.
auto aux_figure_zoom_layout(const Figure &fig, double x0, double x1, double y0, double y1) {
    // where the zoom stands, in fractions of axes with these limits
    const Figure::ZoomLayout l = fig.zoom_layout({x0, x1, y0, y1, 0, 0});
    py::list links;
    for (const std::array<int, 2> &link : l.links) {
        links.append(py::make_tuple(link[0], link[1]));
    }
    return py::make_tuple(l.rect, l.inset, links);
}

/// Figure `zoom_ticks` for Python.
py::object aux_figure_zoom_ticks(const Figure &fig) {
    // the ticks of the inset (xticks, yticks), each None if chosen from its limits
    if (!fig.zoomed()) {
        return py::none();
    }
    return py::make_tuple(fig.zoomed()->xticks, fig.zoomed()->yticks);
}

/// Figure `zoom_limits` for Python.
py::object aux_figure_zoom_limits(const Figure &fig) {
    // the limits of the zoomed region (x0, x1, y0, y1), or None
    if (!fig.zoomed()) {
        return py::none();
    }
    const Figure::Zoom &z = *fig.zoomed();
    return py::make_tuple(z.x[0], z.x[1], z.y[0], z.y[1]);
}

/// Figure `tikz` for Python.
auto aux_figure_tikz(const Figure &fig, const py::kwargs &kwargs) {
    // the figure as pgfplots code
    return fig.tikz(tikz_options_of(kwargs));
}

/// Figure `save_tikz` for Python.
auto aux_figure_save_tikz(const Figure &fig, const std::string &path, const py::kwargs &kwargs) {
    fig.save_tikz(path, tikz_options_of(kwargs));
}

/// FigureGrid `tikz` for Python.
auto aux_figure_grid_tikz(const FigureGrid &g, const py::kwargs &kwargs) {
    return g.tikz(tikz_options_of(kwargs));
}

/// FigureGrid `save_tikz` for Python.
auto aux_figure_grid_save_tikz(const FigureGrid &g, const std::string &path,
                               const py::kwargs &kwargs) {
    g.save_tikz(path, tikz_options_of(kwargs));
}

/// The Python function `cora_color`.
auto aux_cora_color(const std::string &identifier, int num_colors, int cidx, double alpha) {
    return rgb(cora_color(identifier, num_colors, cidx, alpha));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_plot(py::module_ &m) {
    // Figure --------------------------------------------------------------------------------------

    py::class_<Figure>(m, "Figure", docs::Figure)
        .def(py::init<>())
        .def_readwrite("title", &Figure::title, docs::Figure_title)
        .def_readwrite("legend_on", &Figure::legend_on, docs::Figure_legend_on)
        .def_readwrite("xlabel", &Figure::xlabel, docs::Figure_xlabel)
        .def_readwrite("ylabel", &Figure::ylabel, docs::Figure_ylabel)
        .def_readwrite("zlabel", &Figure::zlabel, docs::Figure_zlabel)
        .def_readwrite("equal_axes", &Figure::equal_axes, docs::Figure_equal_axes)
        .def_readwrite("azimuth", &Figure::azimuth, docs::Figure_azimuth)
        .def_readwrite("elevation", &Figure::elevation, docs::Figure_elevation)
        .def_readwrite("xlim", &Figure::xlim, docs::Figure_xlim)
        .def_readwrite("ylim", &Figure::ylim, docs::Figure_ylim)
        .def_readwrite("zlim", &Figure::zlim, docs::Figure_zlim)
        .def_readwrite("xticks", &Figure::xticks, docs::Figure_xticks)
        .def_readwrite("yticks", &Figure::yticks, docs::Figure_yticks)
        .def_readonly("dimension", &Figure::dimension, docs::Figure_dimension)
        .def("plot", &aux_figure_plot_set, py::arg("obj"), py::arg("dims"),
             "Draws a set, projected onto the one, two or three dimensions dims")
        .def("plot", &aux_figure_plot_reach_set, py::arg("obj"), py::arg("dims"),
             "Draws the reachable sets, projected onto dims")
        .def("plot", &aux_figure_plot_specification, py::arg("obj"), py::arg("dims"),
             "Draws the halfspaces of a specification onto dims")
        .def("plot", &aux_figure_plot_trajectory, py::arg("obj"), py::arg("dims"),
             "Draws the trajectories of simulate")
        .def("plot", &aux_figure_plot_partition, py::arg("obj"), py::arg("dims"),
             "Draws the cells of a partition; cells picks them")
        .def("plot", &aux_figure_plot_taylm, py::arg("obj"), py::arg("dims"),
             "Draws the set of Taylor models, one per coordinate")
        .def("plot", &aux_figure_plot_probability, py::arg("obj"), py::arg("dims"),
             "Draws the density of a probabilistic zonotope as a surface")
        .def("plot_halfspaces", &aux_figure_plot_halfspaces, py::arg("obj"), py::arg("dims"),
             "Draws every inequality of a polytope as its own region")
        .def("plot_road", &aux_figure_plot_road, py::arg("road"), py::arg("p"),
             py::arg("dev") = py::none(), py::arg("normalization") = py::none(),
             py::arg("segments") = py::none(),
             "Shades the deviation segments of a road by their probabilities")
        .def("plot_path", &aux_figure_plot_path, py::arg("road"), py::arg("segments") = py::none(),
             "Draws the line through the segments of a road")
        .def("plot_lanes", &plot_lanes, py::arg("road"), py::arg("count"),
             "Draws the borders of three lanes")
        .def("plot_crossing", &plot_crossing, py::arg("road"), py::arg("first"), py::arg("second"),
             "Draws the borders of a road with a crossing")
        .def("plot_vehicle", &aux_figure_plot_vehicle, py::arg("road"), py::arg("segment"),
             py::arg("deviation"), py::arg("body"), "Draws the body of a vehicle on a road")
        .def("plot_histogram", &aux_figure_plot_histogram, py::arg("partition"), py::arg("p"),
             "Draws the probabilities of the cells of a partition as steps")
        .def("plot_histogram_bars", &aux_figure_plot_histogram_bars, py::arg("partition"),
             py::arg("p"), "Draws the probabilities of the cells of a partition as bars")
        .def("plot_zono", &aux_figure_plot_zono, py::arg("obj"), py::arg("dims"),
             "Draws a constrained zonotope and the zonotope without its constraints")
        .def("plot_splits", &aux_figure_plot_splits<PolyZonotope>, py::arg("obj"),
             py::arg("splits"), py::arg("dims"), "Draws the zonotopes of the split pieces")
        .def("plot_splits", &aux_figure_plot_splits<ConPolyZono>, py::arg("obj"), py::arg("splits"),
             py::arg("dims"), "Draws the zonotopes of the split pieces")
        .def("plot_splits", &aux_figure_plot_splits<ConZonotope>, py::arg("obj"), py::arg("splits"),
             py::arg("dims"), "Draws the zonotopes of the split pieces")
        .def("plot_single_gen", &aux_figure_plot_single_gen, py::arg("obj"),
             py::arg("type") = "solid", py::arg("m") = py::none(),
             "Draws the density along the longest probabilistic generator")
        .def("plot", &aux_figure_plot_points, py::arg("obj"), py::arg("dims"),
             "Draws points (N, n)")
        .def("plot_density", &aux_figure_plot_density, py::arg("obj"), py::arg("dims"),
             py::arg("m") = 2.5, "Shades the density of reachable laws")
        .def("plot_probability", &aux_figure_plot_cells, py::arg("obj"), py::arg("p"),
             py::arg("dims"), "Shades the probability of the cells of a Markov chain")
        .def("plot_over_time", &aux_figure_plot_over_time_reach_set, py::arg("obj"), py::arg("dim"),
             "Draws a dimension of a reachable set over time")
        .def("plot_over_time", &aux_figure_plot_over_time_trajectory, py::arg("obj"),
             py::arg("dim"), "Draws a dimension of trajectories over time")
        .def("plot_rand_point", &aux_figure_plot_rand_point, py::arg("obj"), py::arg("dims"),
             py::arg("num_points"), py::arg("rng") = py::none(),
             "Draws random points of a set as dots")
        .def("layers", &aux_figure_layers, docs::Figure_layers)
        .def("take_layers", &aux_figure_take_layers, docs::Figure_take_layers)
        .def("limits", &aux_figure_limits, py::arg("pw") = 0.0, py::arg("ph") = 0.0,
             docs::Figure_limits)
        .def("zoom", &aux_figure_zoom, py::arg("x"), py::arg("y"), py::arg("at") = "best",
             py::arg("size") = std::array<double, 2>{0.35, 0.3}, py::arg("box") = py::none(),
             py::arg("tick_labels") = false, py::arg("xticks") = py::none(),
             py::arg("yticks") = py::none(), py::arg("scale_bands") = true, docs::Figure_zoom)
        .def("zoom_layout", &aux_figure_zoom_layout, py::arg("x0"), py::arg("x1"), py::arg("y0"),
             py::arg("y1"), docs::Figure_zoom_layout)
        .def_property_readonly(
            "zoomed", [](const Figure &fig) { return fig.zoomed().has_value(); },
            docs::Figure_zoomed)
        .def_property_readonly(
            "zoom_tick_labels",
            [](const Figure &fig) { return fig.zoomed() && fig.zoomed()->tick_labels; },
            "Whether the ticks of the inset carry numbers")
        .def_property_readonly(
            "zoom_scale_bands",
            [](const Figure &fig) { return fig.zoomed() && fig.zoomed()->scale_bands; },
            "Whether a band in the inset covers the same data range as in the axes")
        .def_property_readonly(
            "zoom_ticks", &aux_figure_zoom_ticks,
            "The ticks of the inset (xticks, yticks), each None if chosen from its limits")
        .def_property_readonly("zoom_limits", &aux_figure_zoom_limits,
                               "The limits of the zoomed region (x0, x1, y0, y1), or None")
        .def("svg", &Figure::svg, docs::Figure_svg)
        .def("save", &Figure::save, py::arg("path"), docs::Figure_save)
        .def("tikz", &aux_figure_tikz, docs::Figure_tikz)
        .def("save_tikz", &aux_figure_save_tikz, py::arg("path"), docs::Figure_save_tikz)
        .def_static("region_shape", &region_shape_arrays, py::arg("rows"), py::arg("x0"),
                    py::arg("x1"), py::arg("y0"), py::arg("y1"),
                    py::arg("band_width") = std::numeric_limits<double>::infinity(),
                    py::arg("polygons") = std::vector<Outline>{}, py::arg("cut") = py::none(),
                    py::arg("band_box") = py::none(), py::arg("unify") = true,
                    docs::Figure_region_shape);


    // FigureGrid ----------------------------------------------------------------------------------

    py::class_<FigureGrid>(m, "FigureGrid", docs::FigureGrid)
        .def(py::init<int, int>(), py::arg("rows"), py::arg("cols"))
        .def_static("plot_transitions", &plot_transitions, py::arg("chain"), py::arg("input"),
                    py::arg("cell"), py::arg("runs") = std::vector<Trajectory>{},
                    py::arg("R") = std::vector<ReachSet<>>{},
                    "The runs and the transitions of a Markov chain from a cell, side by side")
        .def_readwrite("joint_legend", &FigureGrid::joint_legend, docs::FigureGrid_joint_legend)
        .def_readwrite("legend_ncols", &FigureGrid::legend_ncols, docs::FigureGrid_legend_ncols)
        .def_static("legend_columns", &FigureGrid::legend_columns, py::arg("labels"),
                    py::arg("width_cm"), docs::FigureGrid_legend_columns)
        .def_readwrite("share_x", &FigureGrid::share_x, docs::FigureGrid_share_x)
        .def_readwrite("share_y", &FigureGrid::share_y, docs::FigureGrid_share_y)
        .def_readwrite("width", &FigureGrid::width, docs::FigureGrid_width)
        .def_readwrite("height", &FigureGrid::height, docs::FigureGrid_height)
        .def_property_readonly("rows", &FigureGrid::rows, docs::FigureGrid_rows)
        .def_property_readonly("cols", &FigureGrid::cols, docs::FigureGrid_cols)
        .def(
            "at", [](FigureGrid &g, int row, int col) -> Figure & { return g.at(row, col); },
            py::arg("row"), py::arg("col"), py::return_value_policy::reference_internal,
            docs::FigureGrid_at_int_int)
        .def(
            "set", [](FigureGrid &g, int row, int col, const Figure &f) { g.at(row, col) = f; },
            py::arg("row"), py::arg("col"), py::arg("figure"),
            "Puts a copy of a figure into a cell")
        .def("svg", &FigureGrid::svg, docs::FigureGrid_svg)
        .def("save", &FigureGrid::save, py::arg("path"), docs::FigureGrid_save)
        .def("tikz", &aux_figure_grid_tikz, docs::FigureGrid_tikz)
        .def("save_tikz", &aux_figure_grid_save_tikz, py::arg("path"), docs::FigureGrid_save_tikz);


    m.def("plot_transitions", &plot_transitions, py::arg("chain"), py::arg("input"),
          py::arg("cell"), py::arg("runs") = std::vector<Trajectory>{},
          py::arg("R") = std::vector<ReachSet<>>{}, docs::plot_transitions);


    // Colors --------------------------------------------------------------------------------------

    m.def("use_cora_colors", &use_cora_colors, py::arg("scheme"), docs::use_cora_colors);
    m.def("cora_color", &aux_cora_color, py::arg("identifier"), py::arg("num_colors") = 1,
          py::arg("cidx") = 1, py::arg("alpha") = 0.2, docs::cora_color);
    m.def(
        "cora_color",
        [](int number) { return rgb(cora_color("CORA:color" + std::to_string(number))); },
        py::arg("number"), docs::cora_color);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
