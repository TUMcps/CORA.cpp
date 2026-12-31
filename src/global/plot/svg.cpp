// svg - a figure, or a grid of figures, written as SVG
//
// Syntax:
//           std::string text = figure().svg();
//           figure().save("figure.svg");
//
// Inputs:
//           layers - the layers of the figure, stacked by their zorder
//
// Outputs:
//           text - the SVG text, or the file
//
// See also: cora/global/plot/figure.h, src/global/plot/figure.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: SVG output has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Text and Ticks ----------------------------------------------------------------------------------

// A number with up to four significant digits and no trailing zeros.
std::string aux_num(double v) {
    char out[32];
    std::snprintf(out, sizeof out, "%.4g", std::abs(v) < numerics::kPrintZero ? 0.0 : v);
    return out;
}

std::string aux_escape(const std::string &s) {
    std::string out;
    for (char c : s) {
        if (c == '&') {
            out += "&amp;";
        } else if (c == '<') {
            out += "&lt;";
        } else if (c == '>') {
            out += "&gt;";
        } else {
            out += c;
        }
    }
    return out;
}

// One character, {group} or \command of a LaTeX label at i, escaped; Greek letters as Unicode.
std::string aux_token(const std::string &s, size_t &i) {
    static const std::map<std::string, std::string> greek = {
        {"alpha", "α"}, {"beta", "β"},   {"gamma", "γ"}, {"delta", "δ"}, {"epsilon", "ε"},
        {"theta", "θ"}, {"lambda", "λ"}, {"mu", "μ"},    {"pi", "π"},    {"sigma", "σ"},
        {"tau", "τ"},   {"phi", "φ"},    {"omega", "ω"}, {"Delta", "Δ"}};
    if (i >= s.size()) {
        return "";
    }
    if (s[i] == '{') {
        std::string group;
        for (++i; i < s.size() && s[i] != '}';) {
            group += aux_token(s, i);
        }
        ++i;
        return group;
    }
    if (s[i] == '\\') {
        size_t j = i + 1;
        while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j])) != 0) {
            ++j;
        }
        const std::string name = s.substr(i + 1, j - i - 1);
        i = j;
        // a font command (\mathcal{I}) keeps only its argument; SVG text has no such fonts
        static const std::set<std::string> fonts = {"mathcal", "mathrm", "mathbf",      "mathit",
                                                    "mathbb",  "text",   "operatorname"};
        if (fonts.count(name) != 0) {
            return aux_token(s, i);
        }
        const auto g = greek.find(name);
        return g != greek.end() ? g->second : aux_escape(name);
    }
    return aux_escape(std::string(1, s[i++]));
}

// The SVG text of a LaTeX label: $...$ in italics, _ and ^ as sub- and superscript tspans.
std::string aux_text(const std::string &s) {
    std::string out;
    bool math = false;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '$') {
            math = !math;
            out += math ? "<tspan font-style=\"italic\">" : "</tspan>";
            ++i;
        } else if (math && (s[i] == '_' || s[i] == '^')) {
            const std::string shift = s[i] == '_' ? "sub" : "super";
            ++i;
            out += "<tspan baseline-shift=\"" + shift +
                   "\" font-size=\"70%\" font-style=\"normal\">" + aux_token(s, i) + "</tspan>";
        } else {
            out += aux_token(s, i);
        }
    }
    if (math) {
        out += "</tspan>";
    }
    return out;
}

// About six ticks at 1, 2 or 5 times a power of ten.
std::vector<double> aux_ticks(double lo, double hi) {
    const double raw = (hi - lo) / 6, mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double step = (raw / mag < 1.5   ? 1
                         : raw / mag < 3.5 ? 2
                         : raw / mag < 7.5 ? 5
                                           : 10) *
                        mag;
    std::vector<double> ticks;
    for (double t = std::ceil(lo / step) * step; t <= hi + numerics::kTickSlack * step; t += step) {
        ticks.push_back(t);
    }
    return ticks;
}

// The ticks given that lie within the limits, else about six chosen from them.
std::vector<double> aux_ticks(const std::optional<std::vector<double>> &given, double lo,
                              double hi) {
    if (!given) {
        return aux_ticks(lo, hi);
    }
    std::vector<double> ticks;
    for (double t : *given) {
        if (t >= lo && t <= hi) {
            ticks.push_back(t);
        }
    }
    return ticks;
}


// Layers ------------------------------------------------------------------------------------------

// The drawing area of an axes inside its cell, and how a point of the figure maps into it.
struct Frame {
    double left, top, pw, ph;
    Figure::Limits lim;
    double X(double x) const { return left + (x - lim.x0) / (lim.x1 - lim.x0) * pw; }
    double Y(double y) const { return top + (lim.y1 - y) / (lim.y1 - lim.y0) * ph; }
};

// The path of a polygon in the frame, closed or not.
std::string aux_path(const Frame &f, const Outline &p, bool close) {
    std::string d;
    for (std::size_t i = 0; i < p.size(); ++i) {
        d += (i ? " L" : "M") + aux_num(f.X(p[i][0])) + " " + aux_num(f.Y(p[i][1]));
    }
    return d + (close ? " Z" : "");
}

// The layers, stacked by zorder (regions at the bottom), those of one zorder as added.
std::vector<const Figure::Layer *> aux_stacked(const std::vector<Figure::Layer> &layers) {
    std::vector<const Figure::Layer *> stacked;
    stacked.reserve(layers.size());
    for (const Figure::Layer &l : layers) {
        stacked.push_back(&l);
    }
    std::stable_sort(
        stacked.begin(), stacked.end(),
        [](const Figure::Layer *p, const Figure::Layer *q) { return p->zorder < q->zorder; });
    return stacked;
}


// Regions -----------------------------------------------------------------------------------------

// A region: one group of colors; the face has no stroke, the edge no fill and lies on the rows.
void aux_region(std::ostringstream &out, const Frame &f, const Figure::Layer &l) {
    const Figure::Limits &lim = f.lim;
    const Figure::RegionShape shape = Figure::region_shape(l, lim.x0, lim.x1, lim.y0, lim.y1);
    // the face and the edge as the paths of their polygons
    std::string face, edge;
    for (const Outline &p : shape.faces) {
        face += aux_path(f, p, true) + " ";
    }
    for (const Outline &p : shape.lines) {
        edge += aux_path(f, p, false) + " ";
    }
    for (const Outline &p : shape.loops) {
        edge += aux_path(f, p, true) + " ";
    }
    // a region that is empty in the limits draws nothing
    if (face.empty() && edge.empty()) {
        return;
    }
    out << "<g fill=\"" << l.face.hex() << "\" stroke=\"" << l.edge.hex() << "\" stroke-width=\""
        << l.line_width << "\" stroke-linejoin=\"miter\">\n";
    if (!face.empty() && l.face_alpha > 0) {
        out << "<path d=\"" << face << "\" stroke=\"none\"";
        if (l.face_alpha < 1) {
            out << " fill-opacity=\"" << l.face_alpha << "\"";
        }
        out << "/>\n";
    }
    if (!edge.empty()) {
        out << "<path d=\"" << edge << "\" fill=\"none\"/>\n";
    }
    out << "</g>\n";
}

// The edge of a region alone (edge_overlay): the dashed lines along its rows, no fill.
void aux_region_edge(std::ostringstream &out, const Frame &f, const Figure::Layer &l) {
    const Figure::Limits &lim = f.lim;
    const Figure::RegionShape shape = Figure::region_shape(l, lim.x0, lim.x1, lim.y0, lim.y1);
    std::string edge;
    for (const Outline &p : shape.lines) {
        edge += aux_path(f, p, false) + " ";
    }
    for (const Outline &p : shape.loops) {
        edge += aux_path(f, p, true) + " ";
    }
    if (!edge.empty()) {
        out << "<path d=\"" << edge << "\" fill=\"none\" stroke=\"" << l.edge.hex()
            << "\" stroke-width=\"" << l.line_width << "\" stroke-linejoin=\"miter\""
            << " stroke-dasharray=\"4 3\"/>\n";
    }
}

// One layer of a two-dimensional figure.
void aux_layer(std::ostringstream &out, const Frame &f, const Figure::Layer &l) {
    switch (l.kind) {
    case Figure::Kind::region:
        aux_region(out, f, l);
        break;
    // The dashed copy of the edge of a region, on top of all layers.
    case Figure::Kind::region_edge:
        aux_region_edge(out, f, l);
        break;
    case Figure::Kind::polygons: {
        if (l.banded()) {
            aux_region(out, f, l);
            break;
        }
        std::string d; // all polygons in one path: its fill is their union
        for (const Outline &p : l.polygons) {
            if (p.size() >= 2) {
                d += aux_path(f, p, true) + " ";
            }
        }
        for (const Outline &p : l.polygons) {
            if (p.size() == 1) {
                out << "<circle cx=\"" << aux_num(f.X(p[0][0])) << "\" cy=\""
                    << aux_num(f.Y(p[0][1])) << "\" r=\"1.5\" fill=\"" << l.edge.hex() << "\"/>\n";
            }
        }
        if (d.empty()) {
            break;
        }
        out << "<path d=\"" << d << "\" fill=\"" << (l.filled ? l.face.hex() : std::string("none"))
            << "\" fill-opacity=\"" << (l.filled ? l.face_alpha : 1.0) << "\" stroke=\""
            << l.edge.hex() << "\" stroke-width=\"" << l.line_width
            << "\" stroke-linejoin=\"miter\"" << (l.dashed ? " stroke-dasharray=\"2 2\"" : "")
            << "/>\n";
        break;
    }
    // A line through the points, without fill.
    case Figure::Kind::polyline:
        out << "<path d=\"" << aux_path(f, l.polygons[0], false) << "\" fill=\"none\" stroke=\""
            << l.edge.hex() << "\" stroke-width=\"" << l.line_width << "\"/>\n";
        break;
    // A dot per point.
    case Figure::Kind::points:
        for (const Point &p : l.polygons[0]) {
            out << "<circle cx=\"" << aux_num(f.X(p[0])) << "\" cy=\"" << aux_num(f.Y(p[1]))
                << "\" r=\"" << l.radius << "\" fill=\"" << l.edge.hex() << "\"/>\n";
        }
        break;
    default:
        CORA_FAIL(Error::report_to_dev, "unknown layer kind; this is a bug in Figure");
    }
}

// The faces of the surfaces, far ones first, in the picture plane of the view.
void aux_surfaces(std::ostringstream &out, const Figure &fig, const Frame &f) {
    struct Face {
        double depth;
        const Figure::Layer *layer;
        Outline shape;
    };
    // Each face with its mean depth, so that the far ones are drawn first.
    std::vector<Face> faces;
    for (const Figure::Layer &l : fig.layers()) {
        for (const std::vector<Point3> &face : l.faces) {
            double depth = 0;
            Face item{0, &l, {}};
            for (const Point3 &p : face) {
                double d = 0;
                const Point v = fig.view(p, &d);
                item.shape.push_back(v);
                depth += d / static_cast<double>(face.size());
            }
            item.depth = depth;
            faces.push_back(std::move(item));
        }
    }
    std::stable_sort(faces.begin(), faces.end(),
                     [](const Face &a, const Face &b) { return a.depth < b.depth; });
    // The layer decides how a face looks; the faces of one layer share it.
    for (const Face &item : faces) {
        const Figure::Layer &l = *item.layer;
        out << "<path d=\"" << aux_path(f, item.shape, true) << "\" fill=\""
            << (l.filled ? l.face.hex() : std::string("none")) << "\" fill-opacity=\""
            << (l.filled ? l.face_alpha : 1.0) << "\" stroke=\"" << l.edge.hex()
            << "\" stroke-width=\"" << l.line_width << "\" stroke-linejoin=\"round\"/>\n";
    }
}


// Axes --------------------------------------------------------------------------------------------

// The frame, ticks and axis titles of a 2-D figure; a shared axis leaves its labels out.
void aux_axes(std::ostringstream &out, const Figure &fig, const Frame &f, double height,
              bool x_ticks, bool y_ticks) {
    const double left = f.left, top = f.top, pw = f.pw, ph = f.ph;
    out << "<rect x=\"" << left << "\" y=\"" << top << "\" width=\"" << pw << "\" height=\"" << ph
        << "\" fill=\"none\" stroke=\"black\"/>\n";
    // The ticks of the x axis, with their numbers unless a grid shares them.
    for (double t : aux_ticks(fig.xticks, f.lim.x0, f.lim.x1)) {
        out << "<line x1=\"" << aux_num(f.X(t)) << "\" y1=\"" << top + ph << "\" x2=\""
            << aux_num(f.X(t)) << "\" y2=\"" << top + ph + 5 << "\" stroke=\"black\"/>\n";
        if (x_ticks) {
            out << "<text x=\"" << aux_num(f.X(t)) << "\" y=\"" << top + ph + 19
                << "\" text-anchor=\"middle\">" << aux_num(t) << "</text>\n";
        }
    }
    // The same for the y axis, on the left.
    for (double t : aux_ticks(fig.yticks, f.lim.y0, f.lim.y1)) {
        out << "<line x1=\"" << left - 5 << "\" y1=\"" << aux_num(f.Y(t)) << "\" x2=\"" << left
            << "\" y2=\"" << aux_num(f.Y(t)) << "\" stroke=\"black\"/>\n";
        if (y_ticks) {
            out << "<text x=\"" << left - 9 << "\" y=\"" << aux_num(f.Y(t) + 4)
                << "\" text-anchor=\"end\">" << aux_num(t) << "</text>\n";
        }
    }
    // The titles of the axes.
    if (x_ticks) {
        out << "<text x=\"" << left + pw / 2 << "\" y=\"" << height - 12
            << "\" text-anchor=\"middle\" font-size=\"14\">" << aux_text(fig.xlabel) << "</text>\n";
    }
    if (y_ticks) {
        out << "<text transform=\"translate(16 " << top + ph / 2 << ") rotate(-90)\" "
            << "text-anchor=\"middle\" font-size=\"14\">" << aux_text(fig.ylabel) << "</text>\n";
    }
}


// Zoom --------------------------------------------------------------------------------------------

// The frame of an inset, with its ticks (the zoom's, else chosen), and numbers if asked.
void aux_inset_frame(std::ostringstream &out, const Frame &f, const Figure::Zoom &z) {
    const bool labels = z.tick_labels;
    out << "<rect x=\"" << aux_num(f.left) << "\" y=\"" << aux_num(f.top) << "\" width=\""
        << aux_num(f.pw) << "\" height=\"" << aux_num(f.ph)
        << "\" fill=\"none\" stroke=\"black\"/>\n";
    for (double t : aux_ticks(z.xticks, f.lim.x0, f.lim.x1)) {
        out << "<line x1=\"" << aux_num(f.X(t)) << "\" y1=\"" << aux_num(f.top + f.ph) << "\" x2=\""
            << aux_num(f.X(t)) << "\" y2=\"" << aux_num(f.top + f.ph + 3)
            << "\" stroke=\"black\"/>\n";
        if (labels) {
            out << "<text x=\"" << aux_num(f.X(t)) << "\" y=\"" << aux_num(f.top + f.ph + 13)
                << "\" text-anchor=\"middle\" font-size=\"9\">" << aux_num(t) << "</text>\n";
        }
    }
    for (double t : aux_ticks(z.yticks, f.lim.y0, f.lim.y1)) {
        out << "<line x1=\"" << aux_num(f.left - 3) << "\" y1=\"" << aux_num(f.Y(t)) << "\" x2=\""
            << aux_num(f.left) << "\" y2=\"" << aux_num(f.Y(t)) << "\" stroke=\"black\"/>\n";
        if (labels) {
            out << "<text x=\"" << aux_num(f.left - 5) << "\" y=\"" << aux_num(f.Y(t) + 3)
                << "\" text-anchor=\"end\" font-size=\"9\">" << aux_num(t) << "</text>\n";
        }
    }
}

// The zoom: the region marked, the lines to the inset, and the inset with the layers again.
void aux_zoom(std::ostringstream &out, const Figure &fig, const Frame &f, const std::string &id) {
    const Figure::Zoom &z = *fig.zoomed();
    const Figure::ZoomLayout lay = fig.zoom_layout(f.lim);
    // a point of the axes' fractions in the picture
    auto at = [&](const Point &p) {
        return Point{f.left + p[0] * f.pw, f.top + (1 - p[1]) * f.ph};
    };
    const Point r0 = at({lay.rect[0], lay.rect[3]}), r1 = at({lay.rect[2], lay.rect[1]});
    out << "<rect x=\"" << aux_num(r0[0]) << "\" y=\"" << aux_num(r0[1]) << "\" width=\""
        << aux_num(r1[0] - r0[0]) << "\" height=\"" << aux_num(r1[1] - r0[1])
        << "\" fill=\"none\" stroke=\"black\" stroke-width=\"0.75\"/>\n";
    for (const std::array<int, 2> &link : lay.links) {
        const Point p = at(Figure::box_corner(lay.rect, link[0])),
                    q = at(Figure::box_corner(lay.inset, link[1]));
        out << "<line x1=\"" << aux_num(p[0]) << "\" y1=\"" << aux_num(p[1]) << "\" x2=\""
            << aux_num(q[0]) << "\" y2=\"" << aux_num(q[1])
            << "\" stroke=\"black\" stroke-width=\"0.75\"/>\n";
    }
    // the inset: a white ground, the layers cut at its frame, then the frame
    const Point i0 = at({lay.inset[0], lay.inset[3]}), i1 = at({lay.inset[2], lay.inset[1]});
    const Frame zf{
        i0[0], i0[1], i1[0] - i0[0], i1[1] - i0[1], {z.x[0], z.x[1], z.y[0], z.y[1], 0, 0}};
    out << "<rect x=\"" << aux_num(zf.left) << "\" y=\"" << aux_num(zf.top) << "\" width=\""
        << aux_num(zf.pw) << "\" height=\"" << aux_num(zf.ph) << "\" fill=\"white\"/>\n"
        << "<clipPath id=\"zoom" << id << "\"><rect x=\"" << aux_num(zf.left) << "\" y=\""
        << aux_num(zf.top) << "\" width=\"" << aux_num(zf.pw) << "\" height=\"" << aux_num(zf.ph)
        << "\"/></clipPath>\n<g clip-path=\"url(#zoom" << id << ")\">\n";
    for (const Figure::Layer *layer : aux_stacked(fig.layers())) {
        Figure::Layer shown = *layer;
        if (z.scale_bands) {
            shown.band_box = {f.lim.x1 - f.lim.x0, f.lim.y1 - f.lim.y0};
        }
        aux_layer(out, zf, shown);
    }
    out << "</g>\n";
    aux_inset_frame(out, zf, z);
}


// Legend ------------------------------------------------------------------------------------------

// The width of a label's visible text in pixels, roughly: LaTeX commands and braces don't show.
double aux_text_width(const std::string &s) {
    double n = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\') {
            while (i + 1 < s.size() && std::isalpha(static_cast<unsigned char>(s[i + 1])) != 0) {
                ++i;
            }
            continue;
        }
        if (s[i] != '$' && s[i] != '{' && s[i] != '}' && s[i] != '_' && s[i] != '^') {
            n += 1;
        }
    }
    return 7.5 * n;
}

// One legend entry: the swatch with the fill and the edge of the layer, and its label.
void aux_legend_entry(std::ostringstream &out, const Figure::Layer &l, double x, double row) {
    const Color swatch = l.filled || l.kind == Figure::Kind::region ? l.face : l.edge;
    out << "<rect x=\"" << x + 8 << "\" y=\"" << row - 12 << "\" width=\"14\" height=\"10\""
        << " fill=\"" << swatch.hex() << "\" fill-opacity=\""
        << (l.filled || l.kind == Figure::Kind::region ? l.face_alpha : 1.0) << "\" stroke=\""
        << l.edge.hex() << "\"/>\n<text x=\"" << x + 28 << "\" y=\"" << row - 3 << "\">"
        << aux_text(l.label) << "</text>\n";
}

// The joint legend of a grid: where it stands below the cells, and what it needs.
struct JointLegend {
    std::vector<const Figure::Layer *> layers;
    int columns = 1;
    double column_width = 0, w = 0, h = 0;
};

JointLegend aux_joint_legend(const FigureGrid &grid) {
    JointLegend j;
    j.layers = grid.joint_legend_layers();
    if (j.layers.empty()) {
        return j;
    }
    std::vector<std::string> labels;
    double text = 0;
    for (const Figure::Layer *l : j.layers) {
        labels.push_back(l->label);
        text = std::max(text, aux_text_width(l->label));
    }
    // the columns asked for, else as many as fit the width of the drawing (96 pixels to the inch)
    j.columns = grid.legend_ncols > 0 ? grid.legend_ncols
                                      : FigureGrid::legend_columns(labels, grid.width / 96 * 2.54);
    j.column_width = 14 + 6 + text + 16;
    const int rows = (static_cast<int>(labels.size()) + j.columns - 1) / j.columns;
    j.w = 8 + j.column_width * j.columns;
    j.h = 16 * rows + 8;
    return j;
}

// The framed joint legend centred at the bottom, its entries row by row.
void aux_joint_legend_draw(std::ostringstream &out, const JointLegend &j, double width,
                           double height) {
    if (j.layers.empty()) {
        return;
    }
    const double x = (width - j.w) / 2, y = height - j.h - 8;
    out << "<rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << j.w << "\" height=\"" << j.h
        << "\" rx=\"3\" fill=\"" << cora_color("CORA:legendFill").hex() << "\" stroke=\""
        << cora_color("CORA:legendEdge").hex() << "\"/>\n";
    for (std::size_t i = 0; i < j.layers.size(); ++i) {
        const int k = static_cast<int>(i), row = k / j.columns, column = k % j.columns;
        aux_legend_entry(out, *j.layers[i], x + column * j.column_width, y + 20 + 16 * row);
    }
}

// The legend: framed, in the corner of the axes that covers the least of the sets (loc="best").
void aux_legend(std::ostringstream &out, const Figure &fig, const Frame &f) {
    std::vector<const Figure::Layer *> rows;
    double text = 0;
    for (const Figure::Layer &l : fig.layers()) {
        if (!l.label.empty()) {
            rows.push_back(&l);
            text = std::max(text, aux_text_width(l.label));
        }
    }
    if (rows.empty()) {
        return;
    }
    const double margin = 8, w = 8 + 14 + 6 + text + 8,
                 h = 16 * static_cast<double>(rows.size()) + 8;
    // the corner, in the unit square of the axes; the legend keeps a margin to the axes
    std::vector<std::vector<Outline>> layers;
    for (const Figure::Layer &l : fig.layers()) {
        layers.push_back(l.polygons);
    }
    layers.push_back(fig.zoom_area(f.lim)); // the legend keeps off the inset
    const int k = legend_corner(unit_boxes(layers, f.lim.x0, f.lim.x1, f.lim.y0, f.lim.y1),
                                (w + 2 * margin) / f.pw, (h + 2 * margin) / f.ph);
    const double x = k == 1 || k == 2 ? f.left + margin : f.left + f.pw - margin - w;
    const double y = k <= 1 ? f.top + margin : f.top + f.ph - margin - h;
    out << "<rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << w << "\" height=\"" << h
        << "\" rx=\"3\" fill=\"" << cora_color("CORA:legendFill").hex()
        << "\" fill-opacity=\"0.85\" stroke=\"" << cora_color("CORA:legendEdge").hex() << "\"/>\n";
    double row = y + 4 + 16;
    for (const Figure::Layer *l : rows) {
        aux_legend_entry(out, *l, x, row);
        row += 16;
    }
}

// The wire frame of the limits box of a three-dimensional figure, and the names of the axes.
void aux_box(std::ostringstream &out, const Figure &fig, const Frame &f, const Figure::Limits &l) {
    auto at = [&](double x, double y, double z) { return fig.view({x, y, z}); };
    for (int k = 0; k < 8; ++k) {
        for (int axis = 0; axis < 3; ++axis) {
            if (k & (1 << axis)) {
                continue; // each of the 12 edges once, from its lower end
            }
            Point3 a = {k & 1 ? l.x1 : l.x0, k & 2 ? l.y1 : l.y0, k & 4 ? l.z1 : l.z0}, b = a;
            b[static_cast<std::size_t>(axis)] = axis == 0 ? l.x1 : axis == 1 ? l.y1 : l.z1;
            out << "<path d=\"" << aux_path(f, {at(a[0], a[1], a[2]), at(b[0], b[1], b[2])}, false)
                << "\" fill=\"none\" stroke=\"" << cora_color("CORA:frame").hex() << "\"/>\n";
        }
    }
    const std::string names[3] = {fig.xlabel, fig.ylabel, fig.zlabel};
    const Point ends[3] = {at(l.x1, l.y0, l.z0), at(l.x1, l.y1, l.z0), at(l.x0, l.y0, l.z1)};
    for (int axis = 0; axis < 3; ++axis) {
        out << "<text x=\"" << aux_num(f.X(ends[axis][0])) << "\" y=\""
            << aux_num(f.Y(ends[axis][1]) + 14) << "\" text-anchor=\"middle\" font-size=\"14\">"
            << aux_text(names[axis]) << "</text>\n";
    }
}

// The axes of a 3-D figure: box and surfaces scaled to the area, one scale on both plane axes.
void aux_three_dimensional(std::ostringstream &out, const Figure &fig, Frame f) {
    const Figure::Limits l = f.lim;
    // The extent of the box in the picture plane gives the scale, equal on both axes.
    double u0 = 1e300, u1 = -1e300, v0 = 1e300, v1 = -1e300;
    for (int k = 0; k < 8; ++k) {
        const Point v = fig.view({k & 1 ? l.x1 : l.x0, k & 2 ? l.y1 : l.y0, k & 4 ? l.z1 : l.z0});
        u0 = std::min(u0, v[0]);
        u1 = std::max(u1, v[0]);
        v0 = std::min(v0, v[1]);
        v1 = std::max(v1, v[1]);
    }
    const double s = std::min(f.pw / (u1 - u0), f.ph / (v1 - v0));
    const double pad_u = (f.pw / s - (u1 - u0)) / 2, pad_v = (f.ph / s - (v1 - v0)) / 2;
    f.lim = {u0 - pad_u, u1 + pad_u, v0 - pad_v, v1 + pad_v, 0, 0};
    aux_box(out, fig, f, l);
    aux_surfaces(out, fig, f);
}


// Documents ---------------------------------------------------------------------------------------

// The group of one figure in the cell at (x, y) of size width x height, with `lim` as limits.
std::string aux_figure(const Figure &fig, double x, double y, double width, double height,
                       const Figure::Limits &lim, bool x_ticks, bool y_ticks, bool own_legend) {
    const double left = 70, right = 20, top = fig.title.empty() ? 20 : 40, bottom = 55;
    Frame f{left, top, width - left - right, height - top - bottom, lim};
    std::ostringstream out;
    out << "<g transform=\"translate(" << x << " " << y << ")\">\n";
    if (fig.dimension == 3) {
        aux_three_dimensional(out, fig, f);
    } else {
        // The layers are cut at the frame of the axes.
        out << "<clipPath id=\"area" << x << "_" << y << "\"><rect x=\"" << left << "\" y=\"" << top
            << "\" width=\"" << f.pw << "\" height=\"" << f.ph
            << "\"/></clipPath>\n<g clip-path=\"url(#area" << x << "_" << y << ")\">\n";
        for (const Figure::Layer *layer : aux_stacked(fig.layers())) {
            aux_layer(out, f, *layer);
        }
        out << "</g>\n";
    }
    if (fig.dimension != 3) {
        aux_axes(out, fig, f, height, x_ticks, y_ticks);
    }
    if (fig.zoomed()) {
        aux_zoom(out, fig, f,
                 std::to_string(static_cast<int>(x)) + "_" + std::to_string(static_cast<int>(y)));
    }
    if (!fig.title.empty()) {
        out << "<text x=\"" << left + f.pw / 2 << "\" y=\"22\" text-anchor=\"middle\" "
            << "font-size=\"15\">" << aux_text(fig.title) << "</text>\n";
    }
    if (fig.legend_on && own_legend) {
        aux_legend(out, fig, f);
    }
    out << "</g>\n";
    return out.str();
}

// The opening of the document: the size, the font and a white background.
std::string aux_root(double width, double height) {
    std::ostringstream out;
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height
        << "\" viewBox=\"0 0 " << width << " " << height << "\" font-family=\"sans-serif\" "
        << "font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n";
    return out.str();
}

// The union of the limits of the cells.
Figure::Limits aux_shared_limits(const std::vector<Figure> &cells) {
    Figure::Limits shared = cells[0].limits();
    for (const Figure &f : cells) {
        const Figure::Limits l = f.limits();
        shared.x0 = std::min(shared.x0, l.x0);
        shared.x1 = std::max(shared.x1, l.x1);
        shared.y0 = std::min(shared.y0, l.y0);
        shared.y1 = std::max(shared.y1, l.y1);
    }
    return shared;
}

/// A cell with its own limits unless the axis is shared; the numbers of a shared axis are written
/// at the last row and the first column.
std::string aux_grid_cell(const FigureGrid &grid, int r, int c, const Figure::Limits &shared,
                          double cw, double ch, bool own_legend) {
    const Figure &f = grid.at(r, c);
    const double top = f.title.empty() ? 20 : 40;
    Figure::Limits lim = f.limits(cw - 90, ch - top - 55);
    if (grid.share_x) {
        lim.x0 = shared.x0;
        lim.x1 = shared.x1;
    }
    if (grid.share_y) {
        lim.y0 = shared.y0;
        lim.y1 = shared.y1;
    }
    return aux_figure(f, c * cw, r * ch, cw, ch, lim, !grid.share_x || r == grid.rows() - 1,
                      !grid.share_y || c == 0, own_legend);
}

// The height that the joint legend takes at the bottom of the drawing.
double aux_strip(const JointLegend &joint) { return joint.layers.empty() ? 0 : joint.h + 16; }

// The cells in rows and columns, without legends of their own if there is a joint one.
void aux_cells(std::ostringstream &out, const FigureGrid &grid, const Figure::Limits &shared,
               const JointLegend &joint, double cw, double ch) {
    for (int r = 0; r < grid.rows(); ++r) {
        for (int c = 0; c < grid.cols(); ++c) {
            out << aux_grid_cell(grid, r, c, shared, cw, ch, joint.layers.empty());
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Figure::svg() const {
    // 1. room for the title
    const double top = title.empty() ? 20 : 40;
    // 2. the limits of the axes in the drawing area
    const Limits lim = limits(width - 90, height - top - 55);
    // 3. the picture
    return aux_root(width, height) + aux_figure(*this, 0, 0, width, height, lim, true, true, true) +
           "</svg>\n";
}

void Figure::save(const std::string &path) const {
    // 1. the picture in a file
    write_text_file(path, svg());
}

// The cells side by side; a shared axis has the union of its cells' limits, labels on the last row.
std::string FigureGrid::svg() const {
    // 1. the joint legend, if any, takes a strip at the bottom
    const JointLegend joint = aux_joint_legend(*this);
    // 2. the size of a cell: the rest of the drawing, shared out
    const double cw = width / cols_, ch = (height - aux_strip(joint)) / rows_;
    // 3. the picture
    std::ostringstream out;
    // 4. the frame
    out << aux_root(width, height);
    // 5. cell by cell, the limits of the shared axes
    aux_cells(out, *this, aux_shared_limits(cells_), joint, cw, ch);
    // 6. the joint legend below the cells
    aux_joint_legend_draw(out, joint, width, height);
    // 7. the end of the picture
    out << "</svg>\n";
    // 8. result
    return out.str();
}

void FigureGrid::save(const std::string &path) const {
    // 1. the picture in a file
    write_text_file(path, svg());
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
