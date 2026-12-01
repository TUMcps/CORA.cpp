// bind_plot - the Python binding of plot
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The plotting logic is C++ (plot/plot.h): a Figure collects layers, Python draws them.
/// A color from Python: a CORA identifier ("CORA:red") or an RGB triple.
Color color_of(const py::handle &value) {
    if (py::isinstance<py::str>(value)) return Color(py::cast<std::string>(value));
    const std::vector<double> rgb = py::cast<std::vector<double>>(value);
    if (rgb.size() != 3)
        CORA_FAIL(Error::wrong_value, "cora.plot: a color is a CORA identifier such as "
                                      "'CORA:red' or an (r, g, b) triple");
    return Color(rgb[0], rgb[1], rgb[2]);
}

/// The plot options given as keyword arguments, named as in PlotOptions.
PlotOptions options_of(const py::kwargs &kwargs) {
    PlotOptions o;
    const std::vector<std::string> known = {
        "label",  "color", "face_color",  "edge_color", "face_alpha", "line_width", "unify",
        "filled", "set",   "time_points", "step",       "num_colors", "cidx"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of a layer, by keyword
        if (key == "label")
            o.label = py::cast<std::string>(item.second);
        else if (key == "color")
            o.color = color_of(item.second);
        else if (key == "face_color")
            o.face_color = color_of(item.second);
        else if (key == "edge_color")
            o.edge_color = color_of(item.second);
        else if (key == "face_alpha")
            o.face_alpha = py::cast<double>(item.second);
        else if (key == "line_width")
            o.line_width = py::cast<double>(item.second);
        else if (key == "unify")
            o.unify = py::cast<bool>(item.second);
        else if (key == "filled")
            o.filled = py::cast<bool>(item.second);
        else if (key == "set")
            o.set = py::cast<std::string>(item.second);
        else if (key == "time_points")
            o.time_points = py::cast<bool>(item.second);
        // how the sets are drawn over time and in color
        else if (key == "step")
            o.step = py::cast<int>(item.second);
        else if (key == "num_colors")
            o.num_colors = py::cast<int>(item.second);
        else if (key == "cidx")
            o.cidx = py::cast<int>(item.second);
        else
            CORA_FAIL(Error::redundant_name_value_pair,
                      "cora.plot: unknown option '" + key + "'" + did_you_mean(key, known));
    }
    return o;
}

/// The TikZ options given as keyword arguments, named as in TikzOptions.
TikzOptions tikz_options_of(const py::kwargs &kwargs) {
    TikzOptions o;
    const std::vector<std::string> known = {"standalone",    "coramacs", "thin",  "thin_tolerance",
                                            "external_data", "width",    "height"};
    for (const auto &item : kwargs) {
        const std::string key = py::cast<std::string>(item.first);
        // the options of the TikZ output, by keyword
        if (key == "standalone")
            o.standalone = py::cast<bool>(item.second);
        else if (key == "coramacs")
            o.coramacs = py::cast<bool>(item.second);
        else if (key == "thin")
            o.thin = py::cast<bool>(item.second);
        else if (key == "thin_tolerance")
            o.thin_tolerance = py::cast<double>(item.second);
        else if (key == "external_data")
            o.external_data = py::cast<bool>(item.second);
        else if (key == "width")
            o.width = py::cast<std::string>(item.second);
        else if (key == "height")
            o.height = py::cast<std::string>(item.second);
        else
            CORA_FAIL(Error::redundant_name_value_pair,
                      "save_tikz: unknown option '" + key + "'" + did_you_mean(key, known));
    }
    return o;
}

// the colors as triples
py::tuple rgb(const Color &c) { return py::make_tuple(c.r, c.g, c.b); }

/// A layer of a figure as a dict, for the code that draws it.
py::dict layer_dict(const Figure::Layer &l) {
    py::dict d;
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
    case Figure::Kind::surface:
        d["kind"] = "surface";
        break;
    }
    py::list polygons, faces;
    // the polygons and faces of a layer as arrays
    for (const Outline &p : l.polygons) polygons.append(polygon_array(p));
    for (const std::vector<Point3> &f : l.faces) faces.append(points3_array(f));
    d["polygons"] = polygons;
    d["faces"] = faces;
    d["edge"] = rgb(l.edge);
    d["face"] = l.filled || l.kind == Figure::Kind::region ? py::object(rgb(l.face)) : py::none();
    d["unify"] = l.unify;
    d["face_alpha"] = l.face_alpha;
    d["dashed"] = l.dashed;
    d["line_width"] = l.line_width;
    d["radius"] = l.radius;
    d["a"] = py::make_tuple(l.a[0], l.a[1]);
    d["b"] = l.b;
    d["sign"] = l.sign;
    d["label"] = l.label;
    d["zorder"] = l.zorder;
    return d;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_plot(py::module_ &m) {
    // the figure holds the layers and the axes settings
    py::class_<Figure>(m, "Figure",
                       "The layers that plot puts into one axes, with every choice made.")
        .def(py::init<>())
        .def_readwrite("title", &Figure::title, "The title of the axes")
        .def_readwrite("legend_on", &Figure::legend_on, "Whether the labelled layers get a legend")
        .def_readwrite("xlabel", &Figure::xlabel, "The label of the x axis")
        .def_readwrite("ylabel", &Figure::ylabel, "The label of the y axis")
        .def_readwrite("zlabel", &Figure::zlabel, "The label of the z axis")
        .def_readwrite("equal_axes", &Figure::equal_axes,
                       "Whether one unit is as long on every axis")
        .def_readwrite("azimuth", &Figure::azimuth, "The azimuth of a 3-D view in degrees")
        .def_readwrite("elevation", &Figure::elevation, "The elevation of a 3-D view in degrees")
        .def_readwrite("xlim", &Figure::xlim, "The limits of the x axis, or None to fit the layers")
        .def_readwrite("ylim", &Figure::ylim, "The limits of the y axis, or None to fit the layers")
        .def_readwrite("zlim", &Figure::zlim, "The limits of the z axis, or None to fit the layers")
        .def_readonly("dimension", &Figure::dimension, "2, or 3 once a surface is drawn")
        // plot a set in the dims
        .def(
            "plot",
            [](Figure &fig, const ContSet &S, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, S, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"),
            "Draws a set, projected onto the one, two or three dimensions dims")
        .def(
            "plot",
            [](Figure &fig, const ReachSet<> &R, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, R, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"), "Draws the reachable sets, projected onto dims")
        .def(
            "plot",
            [](Figure &fig, const Specification &spec, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) { plot(fig, spec, dims, options_of(kwargs)); },
            py::arg("obj"), py::arg("dims"), "Draws the halfspaces of a specification onto dims")
        .def(
            "plot",
            [](Figure &fig, const py::object &data, const std::vector<int64_t> &dims,
               const py::kwargs &kwargs) {
                // Points (N, n) or the time points of a simulation (steps, N, n).
                const py::ssize_t ndim = py::hasattr(data, "ndim")
                                             ? py::cast<py::ssize_t>(data.attr("ndim"))
                                             : py::cast<py::ssize_t>(data.attr("dim")());
                if (ndim == 3)
                    plot(fig, trajectories(data), dims, options_of(kwargs));
                else
                    plot(fig, tensor_of(data, "the points"), dims, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dims"), "Draws points (N, n) or simulations (steps, N, n)")
        .def(
            "plot_over_time",
            [](Figure &fig, const ReachSet<> &R, int64_t dim, const py::kwargs &kwargs) {
                plot_over_time(fig, R, dim, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dim"), "Draws a dimension of a reachable set over time")
        .def(
            "plot_over_time",
            [](Figure &fig, const py::object &x, int64_t dim, double time_step,
               const py::kwargs &kwargs) {
                // a dimension of simulations over time
                plot_over_time(fig, trajectories(x), dim, time_step, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dim"), py::arg("time_step"),
            "Draws a dimension of simulations (steps, N, n) over time")
        .def(
            "plot_rand_point",
            [](Figure &fig, const ContSet &S, const std::vector<int64_t> &dims, int64_t N, Rng &rng,
               const py::kwargs &kwargs) {
                plot_rand_point(fig, S, dims, N, rng, options_of(kwargs));
            },
            py::arg("obj"), py::arg("dims"), py::arg("num_points"), py::arg("rng"),
            "Draws random points of a set as dots")
        .def(
            "layers",
            [](const Figure &fig) {
                py::list layers;
                for (const Figure::Layer &l : fig.layers()) layers.append(layer_dict(l));
                return layers;
            },
            "All layers drawn, as dicts")
        // the layers are taken out of the figure
        .def(
            "take_layers",
            [](Figure &fig) {
                py::list layers;
                for (const Figure::Layer &l : fig.take_layers()) layers.append(layer_dict(l));
                return layers;
            },
            "The layers drawn since the last call, as dicts, and forgets them")
        .def(
            "limits",
            [](const Figure &fig, double pw, double ph) {
                const Figure::Limits l = fig.limits(pw, ph);
                return py::make_tuple(l.x0, l.x1, l.y0, l.y1, l.z0, l.z1);
            },
            py::arg("pw") = 0.0, py::arg("ph") = 0.0, "The axis limits (x0, x1, y0, y1, z0, z1)")
        .def("svg", &Figure::svg, "The figure as SVG text")
        .def("save", &Figure::save, py::arg("path"), "Writes the figure as an SVG file")
        .def(
            "tikz",
            [](const Figure &fig, const py::kwargs &kwargs) {
                // the figure as pgfplots code
                return fig.tikz(tikz_options_of(kwargs));
            },
            "The figure as pgfplots code")
        .def(
            "save_tikz",
            [](const Figure &fig, const std::string &path, const py::kwargs &kwargs) {
                fig.save_tikz(path, tikz_options_of(kwargs));
            },
            py::arg("path"), "Writes the figure as pgfplots code (and tables) to path")
        .def_static(
            "clip_region",
            [](const py::array_t<double, py::array::c_style | py::array::forcecast> &polygon,
               const std::array<double, 2> &a, double b, double sign) {
                Outline corners;
                auto view = polygon.unchecked<2>();
                for (py::ssize_t i = 0; i < view.shape(0); ++i)
                    corners.push_back({view(i, 0), view(i, 1)});
                // clip a polygon by a half-plane
                return polygon_array(Figure::clip_region(corners, a, b, sign));
            },
            py::arg("polygon"), py::arg("a"), py::arg("b"), py::arg("sign"),
            "The part of a polygon where sign * (a.x - b) >= 0");

    py::class_<FigureGrid>(m, "FigureGrid",
                           "Figures in rows and columns: SVG cells or a groupplot.")
        .def(py::init<int, int>(), py::arg("rows"), py::arg("cols"))
        .def_readwrite("share_x", &FigureGrid::share_x,
                       "Whether the cells of a column share their x axis")
        .def_readwrite("share_y", &FigureGrid::share_y,
                       "Whether the cells of a row share their y axis")
        .def_readwrite("width", &FigureGrid::width, "The width of the grid in pixels")
        .def_readwrite("height", &FigureGrid::height, "The height of the grid in pixels")
        .def_property_readonly("rows", &FigureGrid::rows, "The number of rows")
        .def_property_readonly("cols", &FigureGrid::cols, "The number of columns")
        .def(
            "at", [](FigureGrid &g, int row, int col) -> Figure & { return g.at(row, col); },
            py::arg("row"), py::arg("col"), py::return_value_policy::reference_internal,
            "The figure in a cell")
        // cells of a grid of figures
        .def(
            "set", [](FigureGrid &g, int row, int col, const Figure &f) { g.at(row, col) = f; },
            py::arg("row"), py::arg("col"), py::arg("figure"),
            "Puts a copy of a figure into a cell")
        .def("svg", &FigureGrid::svg, "The grid as SVG text")
        .def("save", &FigureGrid::save, py::arg("path"), "Writes the grid as an SVG file")
        .def(
            "tikz",
            [](const FigureGrid &g, const py::kwargs &kwargs) {
                return g.tikz(tikz_options_of(kwargs));
            },
            "The grid as one pgfplots groupplot")
        .def(
            "save_tikz",
            [](const FigureGrid &g, const std::string &path, const py::kwargs &kwargs) {
                g.save_tikz(path, tikz_options_of(kwargs));
            },
            py::arg("path"), "Writes the grid as pgfplots code (and tables) to path");

    m.def("use_cora_colors", &use_cora_colors, py::arg("scheme"),
          "'CORA:default' (the next color of CORA's order for every set) or 'CORA:contDynamics'");
    // the CORA colors
    m.def(
        "cora_color",
        [](const std::string &identifier, int num_colors, int cidx, double alpha) {
            return rgb(cora_color(identifier, num_colors, cidx, alpha));
        },
        py::arg("identifier"), py::arg("num_colors") = 1, py::arg("cidx") = 1,
        py::arg("alpha") = 0.2, "The RGB triple of a CORA color such as 'CORA:reachSet'");
    m.def(
        "cora_color",
        [](int number) { return rgb(cora_color("CORA:color" + std::to_string(number))); },
        py::arg("number"), "The RGB triple of the number-th color of CORA's palette");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
