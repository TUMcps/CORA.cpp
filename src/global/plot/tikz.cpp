// tikz - a figure, or a grid of figures, written as pgfplots code
//
// A grid gives a groupplot. The styles of the regions (specifications) come right after
// \begin{tikzpicture}, one named style per region, which its face and its edge both use; the face
// is cut well beyond the axes, so that pgfplots clips it, and the edge lies on the rows only. With
// edge_overlay a dashed copy of the edge is a plot of its own at the end (forget plot). Paths are
// cut to the axes with a margin (clip), then thinned. With
// external_data a single figure writes tables of its coordinates, and a grid one file per cell
// with the \addplot commands, which the groupplot \inputs; its legend entries follow the \input.
//
// Syntax:
//           std::string text = figure().tikz({.standalone = true});
//           figure().save_tikz("a.tikz");
//
// Inputs:
//           layers - the layers of the figure, stacked by their zorder
//           options - the TikzOptions
//
// Outputs:
//           text - a tikzpicture with one \addplot per layer, or a LaTeX document around it
//
// See also: cora/global/plot/tikz.h, cora/global/plot/figure.h, src/global/plot/svg.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: pgfplots output has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/plot/tikz.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/geometry.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <source_location>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Colors ------------------------------------------------------------------------------------------

// The colors cora-macs names, by their cora_color value, so that screen, SVG and TikZ agree.
struct NamedColor {
    std::string macro;
    Color value;
};

const std::vector<NamedColor> &aux_named_colors() {
    static const std::vector<NamedColor> all = [] {
        std::istringstream table(
            "ReachSet reachSet\n InitialSet initialSet\n FinalSet finalSet\n"
            "Simulations simulations\n Unsafe unsafe\n UnsafeLight unsafeLight\n Safe safe\n"
            "SafeLight safeLight\n Blue blue\n Red red\n Yellow yellow\n Purple purple\n"
            "Green green\n LightBlue light-blue\n DarkRed dark-red\n Highlight1 highlight1\n"
            "Highlight2 highlight2\n");
        // Each row is read into a color, with the names of CORA's and cora-macs's spelling.
        std::vector<NamedColor> colors;
        std::string macro, identifier;
        while (table >> macro >> identifier) {
            colors.push_back({"CORAcolor" + macro, cora_color("CORA:" + identifier)});
        }
        // the lighter of two reachable sets (cora_color("CORA:reachSet", 2, 1))
        colors.push_back({"CORAcolorReachSet2", cora_color("CORA:reachSet", 2, 1)});
        return colors;
    }();
    return all;
}

bool aux_same_color(const Color &a, const Color &b) {
    return std::abs(a.r - b.r) < numerics::kColorEqual &&
           std::abs(a.g - b.g) < numerics::kColorEqual &&
           std::abs(a.b - b.b) < numerics::kColorEqual;
}


// Numbers -----------------------------------------------------------------------------------------

// A number with the decimals given, without trailing zeros (so 0.50 is 0.5 and -0.0 is 0).
std::string aux_fixed(double v, int decimals) {
    char out[64];
    std::snprintf(out, sizeof out, "%.*f", decimals, v);
    std::string s = out;
    if (s.find('.') != std::string::npos) {
        s.erase(s.find_last_not_of('0') + 1);
        if (s.back() == '.') {
            s.pop_back();
        }
    }
    return s == "-0" ? "0" : s;
}

// What is shared while one figure is written: the options, the colors used, the tables written.
struct Writer {
    const TikzOptions &options;
    std::map<std::string, Color> used; // the cora-macs colors the text names, for \definecolor
    std::string table_prefix;          // external data: the path of the tables without ".dat"
    std::vector<std::pair<std::string, std::string>> *tables;
    int plots = 0;                             // the \addplot commands with a table so far
    bool legend = false;                       // whether the figure being written shows its legend
    bool table_per_plot = false;               // whether each \addplot reads a .dat table
    std::map<std::string, int> style_counts{}; // the styles of each name so far, for unique names
    bool joint = false;                        // whether the legend entries of all cells are joined
    std::vector<std::pair<std::string, std::string>> joint_entries{}; // (image options, label)
    std::vector<std::string> joint_looks{}; // the look of each, which decides whether they merge
    std::set<std::string> warned{};         // the labels that stand for several looks
    bool split = false;                     // whether a cell is a file of its own (legend aside)
    std::ostringstream entries{};           // the legend entries of that cell, for the group file
    std::ostringstream styles{};            // the \pgfplotsset entries of all regions

    // The name of a new style of the region layer, which the styles block defines.
    std::string style(const Figure::Layer &l) {
        const std::string name = l.style + std::to_string(++style_counts[l.style]);
        const std::string fill = l.face_alpha > 0 ? color(l.face) : "none";
        const std::string opacity = l.face_alpha > 0 && l.face_alpha < 1
                                        ? ", fill opacity=" + aux_fixed(l.face_alpha, 4)
                                        : "";
        styles << "  " << name << "/.style={draw=" << color(l.edge) << ", fill=" << fill << opacity
               << ", line width=" << aux_fixed(0.4 * l.line_width, 3) << "pt},\n";
        return name;
    }

    // A legend entry: bound to the plot before it, or an image of its own (in a split cell).
    void entry(std::ostringstream &out, const std::string &image, const std::string &look,
               const std::string &label, bool bound) {
        if (joint) {
            add_joint(image, look, label);
        } else if (!split && bound) {
            out << "  \\addlegendentry{" << label << "}\n";
        } else {
            (split ? entries : out)
                << "  \\addlegendimage{" << image << "}\n  \\addlegendentry{" << label << "}\n";
        }
    }

    // A joint entry: merged if label and look are the same; else a second one, warned about once.
    void add_joint(const std::string &image, const std::string &look, const std::string &label) {
        bool other_look = false;
        for (std::size_t i = 0; i < joint_entries.size(); ++i) {
            if (joint_entries[i].second == label) {
                other_look = other_look || joint_looks[i] != look;
                if (joint_looks[i] == look) {
                    return;
                }
            }
        }
        joint_entries.emplace_back(image, label);
        joint_looks.push_back(look);
        if (other_look && warned.insert(label).second) {
            warn(Warning::ambiguous_label, "the label '" + label +
                                               "' stands for different looks; give "
                                               "them different labels");
        }
    }

    // A color as pgfplots reads it: its name in cora-macs, or its RGB value.
    std::string color(const Color &c) {
        if (options.coramacs) {
            for (const NamedColor &named : aux_named_colors()) {
                if (aux_same_color(c, named.value)) {
                    used[named.macro] = named.value;
                    return named.macro;
                }
            }
        }
        return "{rgb,1:red," + aux_fixed(c.r, 4) + ";green," + aux_fixed(c.g, 4) + ";blue," +
               aux_fixed(c.b, 4) + "}";
    }
};

// The decimals that give a hundred-thousandth of the range of an axis.
int aux_decimals(double lo, double hi) {
    const double range = std::max(hi - lo, numerics::kTiny);
    return std::clamp(static_cast<int>(std::ceil(-std::log10(range))) + 5, 0, 15);
}

// The limits of the axes and the decimals that its numbers are written with.
struct Axes {
    Figure::Limits lim;
    int dx, dy, dz;
    // the widths that a band is a fraction of, if not those of these axes (an inset)
    std::optional<std::array<double, 2>> band_box = std::nullopt;
};

Axes aux_axes(const Figure::Limits &lim) {
    return {lim, aux_decimals(lim.x0, lim.x1), aux_decimals(lim.y0, lim.y1),
            aux_decimals(lim.z0, lim.z1)};
}


// Layers ------------------------------------------------------------------------------------------

using Path = std::vector<std::array<double, 3>>;

// The options of a layer that is drawn as a filled or open shape.
std::string aux_style(Writer &w, const Figure::Layer &l) {
    std::vector<std::string> o;
    const bool cora_fill = w.options.coramacs && l.filled && aux_same_color(l.edge, l.face) &&
                           std::abs(l.face_alpha - 0.2) < numerics::kPlotEqual;
    if (cora_fill) {
        o.push_back("plot filled=" + w.color(l.face));
    } else {
        o.push_back("draw=" + w.color(l.edge));
        if (l.filled) {
            o.push_back("fill=" + w.color(l.face));
            if (l.face_alpha < 1) {
                o.push_back("fill opacity=" + aux_fixed(l.face_alpha, 4));
            }
            if (!l.label.empty()) {
                o.emplace_back("area legend");
            }
        }
    }
    // the line width and the dash pattern
    if (std::abs(l.line_width - 1) > numerics::kPlotEqual) {
        o.push_back("line width=" + aux_fixed(0.4 * l.line_width, 3) + "pt");
    }
    if (l.dashed) {
        o.emplace_back("dashed");
    }
    std::string text;
    for (std::size_t i = 0; i < o.size(); ++i) {
        text += (i ? ", " : "") + o[i];
    }
    // the pgfplots option list, as the options in order
    return text;
}


// Clipping ----------------------------------------------------------------------------------------

// The box of the axes, widened by a twentieth of each range: the edges cut there lie outside.
struct ClipBox {
    double x0, x1, y0, y1;
    bool contains(const Point &v) const {
        return v[0] >= x0 && v[0] <= x1 && v[1] >= y0 && v[1] <= y1;
    }
};

ClipBox aux_clip_box(const Axes &a) {
    const double margin = 0.05;
    const double mx = margin * (a.lim.x1 - a.lim.x0), my = margin * (a.lim.y1 - a.lim.y0);
    return {a.lim.x0 - mx, a.lim.x1 + mx, a.lim.y0 - my, a.lim.y1 + my};
}

// A closed polygon cut to the box, side by side (unchanged if it lies within).
Outline aux_clip_polygon(const Outline &p, const ClipBox &box) {
    if (std::all_of(p.begin(), p.end(), [&](const Point &v) { return box.contains(v); })) {
        return p;
    }
    Outline cut = Figure::clip_region(p, {1, 0}, box.x0, 1);
    cut = Figure::clip_region(cut, {1, 0}, box.x1, -1);
    cut = Figure::clip_region(cut, {0, 1}, box.y0, 1);
    return Figure::clip_region(cut, {0, 1}, box.y1, -1);
}

// The pieces of an open path that may show: the runs of segments whose bounding box meets the box.
std::vector<Outline> aux_clip_line(const Outline &p, const ClipBox &box) {
    auto meets = [&](const Point &u, const Point &v) {
        return std::max(u[0], v[0]) >= box.x0 && std::min(u[0], v[0]) <= box.x1 &&
               std::max(u[1], v[1]) >= box.y0 && std::min(u[1], v[1]) <= box.y1;
    };
    std::vector<Outline> pieces;
    Outline piece;
    for (std::size_t i = 0; i + 1 < p.size(); ++i) {
        if (meets(p[i], p[i + 1])) {
            if (piece.empty()) {
                piece.push_back(p[i]);
            }
            piece.push_back(p[i + 1]);
        } else if (!piece.empty()) {
            pieces.push_back(std::move(piece));
            piece.clear();
        }
    }
    if (!piece.empty()) {
        pieces.push_back(std::move(piece));
    }
    return pieces;
}

// The paths of a polygon as shown: cut to the axes (a line may fall apart), thinned, closed.
std::vector<Path> aux_paths(const Outline &p, bool closed, const Axes &a, const TikzOptions &o) {
    std::vector<Outline> parts = {p};
    if (o.clip && a.lim.x1 > a.lim.x0 && a.lim.y1 > a.lim.y0) {
        parts = closed ? std::vector<Outline>{aux_clip_polygon(p, aux_clip_box(a))}
                       : aux_clip_line(p, aux_clip_box(a));
    }
    // each piece thinned at the tolerance relative to the axes, then as a path
    std::vector<Path> paths;
    for (const Outline &part : parts) {
        if (part.empty()) {
            continue;
        }
        const Outline shown = o.thin ? thin_polygon(part,
                                                    {o.thin_tolerance * (a.lim.x1 - a.lim.x0),
                                                     o.thin_tolerance * (a.lim.y1 - a.lim.y0)},
                                                    closed)
                                     : part;
        Path path;
        for (const Point &v : shown) {
            path.push_back({v[0], v[1], 0});
        }
        if (closed && shown.size() >= 3) {
            path.push_back(path.front());
        }
        paths.push_back(std::move(path));
    }
    return paths;
}

// Appends the paths of a polygon to `paths`.
void aux_add_paths(std::vector<Path> &paths, const Outline &p, bool closed, const Axes &a,
                   const TikzOptions &o) {
    for (Path &path : aux_paths(p, closed, a, o)) {
        paths.push_back(std::move(path));
    }
}

// The points of a scatter layer as they are: thinning is for paths, it would drop marks.
Path aux_marks(const Outline &p) {
    Path path;
    path.reserve(p.size());
    for (const Point &v : p) {
        path.push_back({v[0], v[1], 0});
    }
    return path;
}

// The numbers of a point with `sep` between them: a space in a table, a comma in coordinates.
std::string aux_coordinate(const std::array<double, 3> &p, bool three, const Axes &a,
                           const char *sep) {
    return aux_fixed(p[0], a.dx) + sep + aux_fixed(p[1], a.dy) +
           (three ? sep + aux_fixed(p[2], a.dz) : "");
}

// The \addplot of the paths (a jump separates them): inline for one path, else a table or file.
void aux_addplot(std::ostringstream &out, Writer &w, const std::string &options,
                 const std::vector<Path> &paths, bool three, const Axes &a,
                 const std::string &label) {
    // everything cut away: only the legend entry, as an image of its own
    if (paths.empty()) {
        if (w.legend && !label.empty()) {
            w.entry(out, options, options, label, false);
        }
        return;
    }
    const std::string cmd = three ? "\\addplot3" : "\\addplot";
    const std::string names = three ? "x y z" : "x y";
    const std::string jump = paths.size() > 1 ? ", unbounded coords=jump" : "";
    // pgfplots matches legend entries to plots by position: a plot without an entry is left out
    const std::string opts =
        options + (w.legend && (label.empty() || w.split || w.joint) ? ", forget plot" : "");
    auto rows = [&](const std::string &separator) { // all coordinates, a jump between paths
        std::string text;
        for (std::size_t k = 0; k < paths.size(); ++k) {
            if (k) {
                text += (three ? "nan nan nan" : "nan nan") + separator;
            }
            for (const auto &p : paths[k]) {
                text += aux_coordinate(p, three, a, " ") + separator;
            }
        }
        return text;
    };
    // With external data the table goes to a file and the picture reads it.
    if (w.table_per_plot) {
        const std::string file = w.table_prefix + "_" + std::to_string(++w.plots) + ".dat";
        if (w.tables) {
            w.tables->emplace_back(file, names + "\n" + rows("\n"));
        }
        out << "  " << cmd << "[" << opts << jump << "] table[x=x, y=y" << (three ? ", z=z" : "")
            << "] {" << file << "};\n";
    } else if (paths.size() == 1) {
        // One path: inline coordinates, four to a line.
        out << "  " << cmd << "[" << opts << "] coordinates {";
        for (std::size_t i = 0; i < paths[0].size(); ++i) {
            if (i % 4 == 0) {
                out << "\n    ";
            }
            out << (i % 4 ? " " : "") << "(" << aux_coordinate(paths[0][i], three, a, ",") << ")";
        }
        out << "\n  };\n";
    } else {
        // Several paths: an inline table, with a jump between them.
        out << "  " << cmd << "[" << opts << jump << "] table[row sep=crcr] {\n    " << names
            << "\\\\\n";
        std::string text = rows("\\\\\n    ");
        out << "    " << text.substr(0, text.size() - 4) << "  };\n";
    }
    if (w.legend && !label.empty()) {
        w.entry(out, options, options, label, true);
    }
}


// Kinds of layer ----------------------------------------------------------------------------------

// A polygon layer: its loops (and its segments) as one path, its points as marks.
void aux_polygon_layer(std::ostringstream &out, Writer &w, const Figure::Layer &l, const Axes &a,
                       const std::string &options) {
    std::vector<Path> paths;
    std::vector<Path> dots;
    for (const Outline &p : l.polygons) {
        if (p.size() == 1) {
            dots.push_back(aux_marks(p));
        } else {
            aux_add_paths(paths, p, p.size() >= 3, a, w.options);
        }
    }
    if (!paths.empty()) {
        aux_addplot(out, w, options, paths, false, a, l.label);
    }
    if (dots.empty()) {
        return;
    }
    Path all;
    for (const Path &d : dots) {
        all.push_back(d[0]);
    }
    aux_addplot(out, w, "only marks, mark=*, mark size=0.5pt, color=" + w.color(l.edge), {all},
                false, a, paths.empty() ? l.label : "");
}

// The faces of a surface, far ones first, each its own \addplot3 (the legend names the layer once).
void aux_surface_layer(std::ostringstream &out, Writer &w, const Figure &fig,
                       const Figure::Layer &l, const Axes &a, const std::string &options) {
    // Each face with its mean depth, far ones first.
    std::vector<std::pair<double, const std::vector<Point3> *>> faces;
    for (const std::vector<Point3> &face : l.faces) {
        double depth = 0;
        for (const Point3 &p : face) {
            double d = 0;
            fig.view(p, &d);
            depth += d / static_cast<double>(face.size());
        }
        faces.emplace_back(depth, &face);
    }
    std::stable_sort(faces.begin(), faces.end(),
                     [](const auto &p, const auto &q) { return p.first < q.first; });
    // A face is a closed path; only the first carries the legend entry.
    bool first = true;
    for (const auto &entry : faces) {
        const std::vector<Point3> *face = entry.second;
        Path path;
        for (const Point3 &p : *face) {
            path.push_back(p);
        }
        if (face->size() >= 3) {
            path.push_back(path.front());
        }
        aux_addplot(out, w, options, {path}, true, a, first ? l.label : "");
        first = false;
    }
}

// The shape of a region cut well beyond the axes: pgfplots clips it, and the limits can change.
Figure::RegionShape aux_region_shape(const Figure::Layer &l, const Axes &a) {
    const double beyond = 5;
    const double wx = a.lim.x1 - a.lim.x0, wy = a.lim.y1 - a.lim.y0;
    // the band is a fraction of the axes, not of the wider box
    Figure::Layer region = l;
    region.band_box = a.band_box.value_or(std::array<double, 2>{wx, wy});
    return Figure::region_shape(region, a.lim.x0 - beyond * wx, a.lim.x1 + beyond * wx,
                                a.lim.y0 - beyond * wy, a.lim.y1 + beyond * wy);
}

// The edge of a region as paths: the open pieces, then the closed ones.
std::vector<Path> aux_edge_paths(const Figure::RegionShape &shape, const Axes &a, const Writer &w) {
    std::vector<Path> edges;
    edges.reserve(shape.lines.size() + shape.loops.size());
    for (const Outline &p : shape.lines) {
        aux_add_paths(edges, p, false, a, w.options);
    }
    for (const Outline &p : shape.loops) {
        aux_add_paths(edges, p, true, a, w.options);
    }
    return edges;
}

// A region: face without edge, edge without fill, and the legend entry, in its named style.
void aux_region_layer(std::ostringstream &out, Writer &w, const Figure::Layer &l, const Axes &a) {
    const Figure::RegionShape shape = aux_region_shape(l, a);
    // the style, which the face, the edge and the legend entry use
    const std::string name = w.style(l);
    std::vector<Path> faces;
    faces.reserve(shape.faces.size());
    for (const Outline &p : shape.faces) {
        aux_add_paths(faces, p, true, a, w.options);
    }
    const std::vector<Path> edges = aux_edge_paths(shape, a, w);
    // the face has no edge, the edge no fill
    if (!faces.empty()) {
        aux_addplot(out, w, name + ", draw=none", faces, false, a, "");
    }
    if (!edges.empty()) {
        aux_addplot(out, w, name + ", fill=none", edges, false, a, "");
    }
    if (w.legend && !l.label.empty()) {
        w.entry(out, name + ", area legend",
                "region " + w.color(l.edge) + " " + w.color(l.face) + " " +
                    aux_fixed(l.line_width, 3),
                l.label, false);
    }
}

// The dashed copy of the edge of a region (edge_overlay): no fill, no legend entry (forget plot).
void aux_region_edge_layer(std::ostringstream &out, Writer &w, const Figure::Layer &l,
                           const Axes &a) {
    const std::vector<Path> edges = aux_edge_paths(aux_region_shape(l, a), a, w);
    if (!edges.empty()) {
        aux_addplot(out, w,
                    "draw=" + w.color(l.edge) + ", line width=" + aux_fixed(0.4 * l.line_width, 3) +
                        "pt, dashed, fill=none",
                    edges, false, a, "");
    }
}

// All layers of a figure, stacked by zorder.
void aux_layers(std::ostringstream &out, Writer &w, const Figure &fig, const Axes &a,
                bool legend = true) {
    w.legend = legend && (fig.legend_on || w.joint);
    std::vector<const Figure::Layer *> stacked;
    for (const Figure::Layer &l : fig.layers()) {
        stacked.push_back(&l);
    }
    std::stable_sort(
        stacked.begin(), stacked.end(),
        [](const Figure::Layer *p, const Figure::Layer *q) { return p->zorder < q->zorder; });
    for (const Figure::Layer *layer : stacked) {
        const Figure::Layer &l = *layer;
        switch (l.kind) {
        case Figure::Kind::region:
            aux_region_layer(out, w, l, a);
            break;
        case Figure::Kind::region_edge:
            aux_region_edge_layer(out, w, l, a);
            break;
        // The other kinds know their own way to be drawn.
        case Figure::Kind::polygons:
            if (l.banded()) {
                aux_region_layer(out, w, l, a);
                break;
            }
            aux_polygon_layer(out, w, l, a, aux_style(w, l));
            break;
        case Figure::Kind::surface:
            aux_surface_layer(out, w, fig, l, a, aux_style(w, l));
            break;
        // Lines and dots take the color of the layer's edge.
        case Figure::Kind::polyline:
            aux_addplot(out, w,
                        "draw=" + w.color(l.edge) +
                            (std::abs(l.line_width - 1) > numerics::kPlotEqual
                                 ? ", line width=" + aux_fixed(0.4 * l.line_width, 3) + "pt"
                                 : ""),
                        aux_paths(l.polygons[0], false, a, w.options), false, a, l.label);
            break;
        case Figure::Kind::points:
            aux_addplot(out, w,
                        "only marks, mark=*, mark size=" + aux_fixed(0.5 * l.radius, 2) +
                            "pt, color=" + w.color(l.edge),
                        {aux_marks(l.polygons[0])}, false, a, l.label);
            break;
        default:
            CORA_FAIL(Error::report_to_dev, "unknown layer kind; this is a bug in Figure");
        }
    }
}


// Axes --------------------------------------------------------------------------------------------

// The legend's corner of a two-dimensional axes (legend_corner, a legend of about 30% width).
std::string aux_legend_pos(const Figure &fig, const Axes &a) {
    std::vector<std::vector<Outline>> layers;
    std::size_t rows = 0;
    for (const Figure::Layer &l : fig.layers()) {
        rows += l.label.empty() ? 0 : 1;
        layers.push_back(l.polygons);
    }
    layers.push_back(fig.zoom_area(a.lim)); // the legend keeps off the inset
    if (fig.dimension == 3 || rows == 0 || !fig.legend_on) {
        return "";
    }
    const double h = std::min(0.9, 0.08 * static_cast<double>(rows) + 0.04);
    const int k = legend_corner(unit_boxes(layers, a.lim.x0, a.lim.x1, a.lim.y0, a.lim.y1), 0.3, h);
    static const char *const names[4] = {"", "north west", "south west", "south east"};
    return k == 0 ? "" : std::string("legend pos=") + names[k];
}

// The positions of ticks as pgfplots reads them: {t1, t2, ...}.
std::string aux_ticks(const std::vector<double> &ticks, int decimals) {
    std::string text;
    for (std::size_t i = 0; i < ticks.size(); ++i) {
        text += (i ? ", " : "") + aux_fixed(ticks[i], decimals);
    }
    return "{" + text + "}";
}

// The style of a legend, if the options give one.
std::string aux_legend_style(const TikzOptions &options) {
    return options.legend_options.empty() ? "" : "legend style={" + options.legend_options + "}";
}

// The options of one axes: its texts, its limits and ticks, and what a group shares.
std::string aux_axis_options(const Figure &fig, const Axes &a, bool x_label, bool y_label,
                             bool joint, const std::string &legend_options,
                             const TikzOptions &options) {
    std::vector<std::string> o;
    if (!fig.title.empty()) {
        o.push_back("title={" + fig.title + "}");
    }
    if (x_label && !fig.xlabel.empty()) {
        o.push_back("xlabel={" + fig.xlabel + "}");
    }
    if (y_label && !fig.ylabel.empty()) {
        o.push_back("ylabel={" + fig.ylabel + "}");
    }
    if (fig.dimension == 3 && !fig.zlabel.empty()) {
        o.push_back("zlabel={" + fig.zlabel + "}");
    }
    o.push_back("xmin=" + aux_fixed(a.lim.x0, a.dx) + ", xmax=" + aux_fixed(a.lim.x1, a.dx));
    o.push_back("ymin=" + aux_fixed(a.lim.y0, a.dy) + ", ymax=" + aux_fixed(a.lim.y1, a.dy));
    if (fig.xticks) {
        o.push_back("xtick=" + aux_ticks(*fig.xticks, a.dx));
    }
    if (fig.yticks) {
        o.push_back("ytick=" + aux_ticks(*fig.yticks, a.dy));
    }
    // the frame, the ticks and their labels lie above the layers (regions reach the frame)
    if (options.axis_on_top) {
        o.emplace_back("axis on top");
    }
    if (fig.dimension == 3) {
        o.push_back("zmin=" + aux_fixed(a.lim.z0, a.dz) + ", zmax=" + aux_fixed(a.lim.z1, a.dz));
        o.push_back("view={" + aux_fixed(fig.azimuth, 2) + "}{" + aux_fixed(fig.elevation, 2) +
                    "}");
    } else if (fig.equal_axes) {
        o.emplace_back("axis equal image");
    }
    // the legend of the axes in a free corner, unless the group has a joint one
    if (const std::string pos = aux_legend_pos(fig, a); !pos.empty() && !joint) {
        o.push_back(pos);
    }
    // labels left-aligned, as matplotlib and the SVG export do (pgfplots centres them)
    if (fig.legend_on && !joint) {
        o.emplace_back("legend cell align=left");
        if (!options.legend_options.empty()) {
            o.push_back(aux_legend_style(options));
        }
    }
    if (!legend_options.empty()) {
        o.push_back(legend_options);
    }
    std::string text;
    for (const std::string &s : o) {
        text += "  " + s + ",\n";
    }
    return text;
}


// Zoom --------------------------------------------------------------------------------------------

// The pgf names of the corners 0 to 3 of a box (lower left, lower right, upper right, upper left).
const char *aux_corner_name(int corner) {
    static const char *const names[4] = {"SW", "SE", "NE", "NW"};
    return names[corner];
}

// What the axes carry for the zoom: the marked region and the coordinates of the inset.
std::string aux_zoom_marks(const Figure &fig, const Axes &a, const std::string &tag) {
    const Figure::Zoom &z = *fig.zoomed();
    const Figure::ZoomLayout lay = fig.zoom_layout(a.lim);
    std::ostringstream out;
    auto num = [&](double v, int d) { return aux_fixed(v, d); };
    auto xy = [&](double x, double y) {
        return "(axis cs:" + num(x, a.dx) + "," + num(y, a.dy) + ")";
    };
    auto rel = [&](double fx, double fy) {
        return "(rel axis cs:" + num(fx, 4) + "," + num(fy, 4) + ")";
    };
    out << "  \\draw[black, very thin] " << xy(z.x[0], z.y[0]) << " rectangle "
        << xy(z.x[1], z.y[1]) << ";\n";
    for (int c = 0; c < 4; ++c) {
        const Point p = Figure::box_corner({z.x[0], z.y[0], z.x[1], z.y[1]}, c);
        out << "  \\coordinate (zoom" << tag << aux_corner_name(c) << ") at " << xy(p[0], p[1])
            << ";\n";
    }
    out << "  \\coordinate (zoomAt" << tag << ") at " << rel(lay.inset[0], lay.inset[1])
        << ";\n  \\coordinate (zoomTo" << tag << ") at " << rel(lay.inset[2], lay.inset[3])
        << ";\n";
    return out.str();
}

// The inset: an axes of its own at the inset's corners with the layers again, and the lines to it.
std::string aux_zoom_inset(Writer &w, const Figure &fig, const Axes &main, const std::string &tag) {
    const Figure::Zoom &z = *fig.zoomed();
    const Figure::ZoomLayout lay = fig.zoom_layout(main.lim);
    Axes a = aux_axes({z.x[0], z.x[1], z.y[0], z.y[1], 0, 0});
    if (z.scale_bands) {
        a.band_box = {main.lim.x1 - main.lim.x0, main.lim.y1 - main.lim.y0};
    }
    const TikzOptions &o = w.options;
    // the keys of every axes, and the ticks if they are given
    std::string extra = o.axis_on_top ? ", axis on top" : "";
    extra += z.xticks ? ", xtick=" + aux_ticks(*z.xticks, a.dx) : "";
    extra += z.yticks ? ", ytick=" + aux_ticks(*z.yticks, a.dy) : "";
    extra += o.axis_options.empty() ? "" : ",\n  " + o.axis_options;
    std::ostringstream out;
    // the size of the inset is the distance of its two corners in the main axes
    out << "\\pgfpointdiff{\\pgfpointanchor{zoomAt" << tag << "}{center}}{\\pgfpointanchor{zoomTo"
        << tag << "}{center}}\\pgfgetlastxy{\\coraZoomW}{\\coraZoomH}\n";
    out << "\\begin{axis}[at={(zoomAt" << tag << ")}, anchor=south west, scale only axis,\n"
        << "  width=\\coraZoomW, height=\\coraZoomH, axis background/.style={fill=white}" << extra
        << ",\n"
        << "  xmin=" << aux_fixed(z.x[0], a.dx) << ", xmax=" << aux_fixed(z.x[1], a.dx)
        << ", ymin=" << aux_fixed(z.y[0], a.dy) << ", ymax=" << aux_fixed(z.y[1], a.dy)
        << ", scaled ticks=false"
        << (z.tick_labels ? ", tick label style={font=\\tiny}" : ", xticklabels={}, yticklabels={}")
        << "]\n";
    aux_layers(out, w, fig, a, false);
    out << "  \\coordinate (zoomIn" << tag << "SW) at (rel axis cs:0,0);\n"
        << "  \\coordinate (zoomIn" << tag << "SE) at (rel axis cs:1,0);\n"
        << "  \\coordinate (zoomIn" << tag << "NE) at (rel axis cs:1,1);\n"
        << "  \\coordinate (zoomIn" << tag << "NW) at (rel axis cs:0,1);\n"
        << "\\end{axis}\n";
    for (const std::array<int, 2> &link : lay.links) {
        out << "\\draw[black, very thin] (zoom" << tag << aux_corner_name(link[0]) << ") -- (zoomIn"
            << tag << aux_corner_name(link[1]) << ");\n";
    }
    return out.str();
}

// The preamble of a standalone document: what the code needs, defined as cora-macs does.
std::string aux_preamble(const Writer &w, bool groups) {
    std::ostringstream out;
    out << "\\documentclass{article}\n\\usepackage[margin=1cm]{geometry}\n\\usepackage{pgfplots}\n";
    if (groups) {
        out << "\\usepgfplotslibrary{groupplots}\n";
    }
    out << "\\pgfplotsset{compat=1.18}\n\\pagestyle{empty}\n";
    for (const auto &[name, c] : w.used) {
        out << "\\definecolor{" << name << "}{rgb}{" << aux_fixed(c.r, 4) << ","
            << aux_fixed(c.g, 4) << "," << aux_fixed(c.b, 4) << "}\n";
    }
    if (w.options.coramacs) {
        out << "\\pgfplotsset{plot filled/.style={area legend, draw=#1, fill=#1, fill "
               "opacity=0.2}}\n";
    }
    return out.str() + "\\begin{document}\n";
}


// Documents ---------------------------------------------------------------------------------------

// Legends -----------------------------------------------------------------------------------------

// The name of the joint legend of a group: letters and digits of the file's name, then "legend".
std::string aux_legend_name(const std::string &prefix) {
    std::string name;
    for (char ch : prefix.substr(prefix.find_last_of("/\\") + 1)) {
        if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
            name += ch;
        }
    }
    return name + "legend";
}

// The width of a group in cm: a cell is as wide as asked in cm, else 5cm.
double aux_group_width(const std::string &width, int cols) {
    const bool cm = width.size() > 2 && width.compare(width.size() - 2, 2, "cm") == 0;
    return (cm ? std::strtod(width.c_str(), nullptr) : 5.0) * cols;
}

// A grid of figures (or one) as a tikzpicture, and as a document if asked.
std::string aux_tikz(const std::vector<const Figure *> &figures, int rows, int cols, bool share_x,
                     bool share_y, bool joint_legend, int legend_ncols, const TikzOptions &options,
                     const std::string &table_prefix,
                     std::vector<std::pair<std::string, std::string>> *tables) {
    if (options.external_data && !tables) {
        CORA_FAIL(Error::wrong_value, "external_data writes tables, so use save_tikz; tikz "
                                      "returns the text only");
    }
    Writer w{options, {}, table_prefix, tables};
    const bool group = rows * cols > 1;
    w.table_per_plot = options.external_data && !group;
    // The limits of the cells; a shared axis has the union of the limits of all of them.
    std::vector<Figure::Limits> limits;
    limits.reserve(figures.size());
    for (const Figure *f : figures) {
        limits.push_back(f->limits());
    }
    for (Figure::Limits &l : limits) {
        for (const Figure::Limits &o : limits) {
            if (share_x) {
                l.x0 = std::min(l.x0, o.x0);
                l.x1 = std::max(l.x1, o.x1);
            }
            if (share_y) {
                l.y0 = std::min(l.y0, o.y0);
                l.y1 = std::max(l.y1, o.y1);
            }
        }
    }
    std::ostringstream body;
    // The size of every axes: as asked, else pgfplots's (in a group 5cm by 4cm).
    std::string size;
    if (!options.width.empty() || group) {
        size += "  width=" + (options.width.empty() ? std::string("5cm") : options.width) + ",\n";
    }
    if (!options.height.empty() || group) {
        size +=
            "  height=" + (options.height.empty() ? std::string("4cm") : options.height) + ",\n";
    }
    // the keys that every axes takes, after the size
    if (!options.axis_options.empty()) {
        size += "  " + options.axis_options + ",\n";
    }
    if (group) {
        body << "\\begin{groupplot}[\n  group style={\n    group size=" << cols << " by " << rows
             << ",\n    horizontal sep=" << options.horizontal_sep
             << ", vertical sep=" << options.vertical_sep;
        if (share_x) {
            body << ",\n    x descriptions at=edge bottom";
        }
        if (share_y) {
            body << ",\n    y descriptions at=edge left";
        }
        body << "\n  },\n";
        body << size << "]\n";
    }
    // The layers of each cell, with the legend entries that the group file takes over.
    w.joint =
        group && joint_legend &&
        std::any_of(figures.begin(), figures.end(), [](const Figure *f) { return f->legend_on; });
    std::vector<std::string> cells, entries;
    for (std::size_t k = 0; k < figures.size(); ++k) {
        std::ostringstream cell;
        w.split = group && options.external_data;
        aux_layers(cell, w, *figures[k], aux_axes(limits[k]));
        cells.push_back(cell.str());
        entries.push_back(w.entries.str());
        w.entries.str("");
    }
    // The joint legend, named after the file, with the first axes of the group holding it.
    const std::string legend_name = aux_legend_name(table_prefix);
    std::vector<std::string> labels;
    labels.reserve(w.joint_entries.size());
    for (const auto &entry : w.joint_entries) {
        labels.push_back(entry.second);
    }
    const int columns =
        !w.joint ? 0
        : legend_ncols > 0
            ? legend_ncols
            : FigureGrid::legend_columns(labels, aux_group_width(options.width, cols));
    std::string legend_options = "  legend to name=" + legend_name +
                                 ", legend columns=" + std::to_string(columns) +
                                 ", legend cell align=left";
    if (!options.legend_options.empty()) {
        legend_options += ",\n  " + aux_legend_style(options);
    }
    // Each figure is an axes of a single picture, or the next one of the group.
    for (std::size_t k = 0; k < figures.size(); ++k) {
        const Figure &fig = *figures[k];
        const int r = static_cast<int>(k) / cols, c = static_cast<int>(k) % cols;
        const Axes a = aux_axes(limits[k]);
        const bool holds_legend = w.joint && k == 0;
        const std::string opts =
            aux_axis_options(fig, a, !share_x || r == rows - 1, !share_y || c == 0, w.joint,
                             holds_legend ? legend_options : "", options);
        if (group) {
            body << "\\nextgroupplot[\n" << opts << "]\n";
        } else {
            body << "\\begin{axis}[\n" << size << opts << "]\n";
        }
        // A cell of a group with external data is a file of its own, which the group inputs.
        if (group && options.external_data) {
            const std::string file =
                table_prefix + "_" + std::to_string(r) + "_" + std::to_string(c) + ".tex";
            tables->emplace_back(file, cells[k]);
            body << "  \\input{" << file << "}\n" << entries[k];
        } else {
            body << cells[k];
        }
        // the zoom: the marked region and the coordinates of the inset
        if (fig.zoomed()) {
            body << aux_zoom_marks(fig, a, group ? std::to_string(k + 1) : "");
        }
        // the entries of the joint legend stand in the axes that holds it
        for (const auto &[image, label] : w.joint_entries) {
            if (holds_legend) {
                body << "  \\addlegendimage{" << image << "}\n  \\addlegendentry{" << label
                     << "}\n";
            }
        }
    }
    body << (group ? "\\end{groupplot}\n" : "\\end{axis}\n");
    // the insets of the zoomed figures, each after the axes it zooms
    for (std::size_t k = 0; k < figures.size(); ++k) {
        if (figures[k]->zoomed()) {
            body << aux_zoom_inset(w, *figures[k], aux_axes(limits[k]),
                                   group ? std::to_string(k + 1) : "");
        }
    }
    // the joint legend: a node centred below the group, under the labels of its last row
    if (w.joint) {
        const std::string last = "group c" + std::to_string(cols) + "r" + std::to_string(rows);
        if (options.legend_at.empty()) {
            body << "\\path (group c1r" << rows << ".outer south west) -- (" << last
                 << ".outer south east) coordinate[midway] (jointlegend);\n";
        } else {
            body << "\\coordinate (jointlegend) at (" << options.legend_at << ");\n";
        }
        body << "\\node[anchor=north] at (jointlegend) {\\pgfplotslegendfromname{" << legend_name
             << "}};\n";
    }
    // the % keeps the end of the line from adding a space where the file is \input
    body << "\\end{tikzpicture}%\n";
    // The picture opens with the styles of all its regions, in one block.
    const std::string styles = w.styles.str();
    std::string picture = "\\begin{tikzpicture}\n";
    if (!styles.empty()) {
        picture += "\\pgfplotsset{\n" + styles + "}\n";
    }
    if (!options.font.empty()) {
        picture += options.font + "\n";
    }
    picture += body.str();
    if (options.standalone) {
        return aux_preamble(w, group) + picture + "\\end{document}\n";
    }
    return std::string("% pgfplots") + (group ? " with \\usepgfplotslibrary{groupplots}" : "") +
           "; CORA's colors and `plot filled` are those of cora-macs\n" + picture;
}

// The path without its extension, where the tables go.
std::string aux_stem(const std::string &path) {
    const std::size_t dot = path.find_last_of('.'), slash = path.find_last_of("/\\");
    return dot != std::string::npos && (slash == std::string::npos || dot > slash)
               ? path.substr(0, dot)
               : path;
}

// Writes the text and the tables of an export.
void aux_save(const std::string &path, const std::string &text,
              const std::vector<std::pair<std::string, std::string>> &tables,
              const std::source_location &where = std::source_location::current()) {
    write_text_file(path, text, where);
    for (const auto &[file, content] : tables) {
        write_text_file(file, content, where);
    }
}

// The cells as pointers.
std::vector<const Figure *> aux_pointers(const std::vector<Figure> &cells) {
    std::vector<const Figure *> figures;
    figures.reserve(cells.size());
    for (const Figure &f : cells) {
        figures.push_back(&f);
    }
    return figures;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// One figure is a picture of one axes.
std::string Figure::tikz(const TikzOptions &options) const {
    // 1. the picture
    return aux_tikz({this}, 1, 1, false, false, false, 0, options, "", nullptr);
}

// With the tables of its coordinates if the options ask for them.
void Figure::save_tikz(const std::string &path, const TikzOptions &options) const {
    // 1. the tables of the coordinates
    std::vector<std::pair<std::string, std::string>> tables;
    // 2. the picture, which refers to the tables
    const std::string text =
        aux_tikz({this}, 1, 1, false, false, false, 0, options, aux_stem(path), &tables);
    // 3. the files
    aux_save(path, text, tables);
}

// A grid of several figures is one groupplot.
std::string FigureGrid::tikz(const TikzOptions &options) const {
    // 1. the cells
    const std::vector<const Figure *> figures = aux_pointers(cells_);
    // 2. the picture
    return aux_tikz(figures, rows_, cols_, share_x, share_y, joint_legend, legend_ncols, options,
                    "", nullptr);
}

// The same with the tables.
void FigureGrid::save_tikz(const std::string &path, const TikzOptions &options) const {
    // 1. the cells
    const std::vector<const Figure *> figures = aux_pointers(cells_);
    // 2. the tables of the coordinates
    std::vector<std::pair<std::string, std::string>> tables;
    // 3. the picture, which refers to the tables
    const std::string text = aux_tikz(figures, rows_, cols_, share_x, share_y, joint_legend,
                                      legend_ncols, options, aux_stem(path), &tables);
    // 4. the files
    aux_save(path, text, tables);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
