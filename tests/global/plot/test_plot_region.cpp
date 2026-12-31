// test_plot_region - the region of a specification: its shape (face and edge), its style and its
//
// renderers
//
// A region is the polytope of a specification. Its face is cut to the axes and has no edge; its
// edge lies on the rows of the polytope only, never on the box of the axes. The table of the style
// (red for an unsafe set, green for a safe one, the light fill where the set is unbounded) is
// checked on the layers, and the TikZ and SVG text for one named style per region, the styles in
// one block, and the files of a group.

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: specification/@specification/plot.m
// PROPERTY: specification/@specification/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/message.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using namespace cora::plotting;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

bool has(const std::string &text, const std::string &what) {
    return text.find(what) != std::string::npos;
}

std::size_t count(const std::string &text, const std::string &what) {
    std::size_t n = 0;
    for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) {
        ++n;
    }
    return n;
}

std::string read(const std::string &path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// The signed area of a polygon: counter-clockwise outlines count positive, holes negative.
double area(const Outline &p) {
    double twice = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const Point &a = p[i], &b = p[(i + 1) % p.size()];
        twice += a[0] * b[1] - b[0] * a[1];
    }
    return twice / 2;
}

double area(const std::vector<Outline> &polygons) {
    double sum = 0;
    for (const Outline &p : polygons) {
        sum += area(p);
    }
    return sum;
}

// The layer of a region of the rows {(a, b)}, as the set.
Figure::Layer region(std::vector<Figure::Row> rows) {
    Figure fig;
    return fig.add_region(std::move(rows), Color(1, 0, 0), Color(1, 0.5, 0.5), "", "unsafe");
}

const std::vector<Figure::Row> wedge = {{{1, 1}, 1}, {{1, -1}, 1}};
const std::vector<Figure::Row> square = {{{1, 0}, 1}, {{-1, 0}, 1}, {{0, 1}, 1}, {{0, -1}, 1}};

// Whether every point lies on the line a'x = b.
bool on_line(const Outline &points, Point a, double b) {
    for (const Point &p : points) {
        if (std::abs(a[0] * p[0] + a[1] * p[1] - b) > 1e-9) {
            return false;
        }
    }
    return true;
}

// A halfspace is cut to the box, and its edge is the line only, not the box around.
void a_halfspace_has_an_edge_on_its_row_only() {
    const Figure::RegionShape s = Figure::region_shape(region({{{1, 0}, 1}}), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 12), "halfspace: the face is x <= 1");
    check(s.lines.size() == 1 && s.lines[0].size() == 2 && on_line(s.lines[0], {1, 0}, 1),
          "halfspace: the edge is the row's line");
    check(s.loops.empty(), "halfspace: no closed edge");
}

// The set is the intersection of its rows, not the union of the halfspaces.
void a_wedge_is_an_intersection() {
    const Figure::RegionShape s = Figure::region_shape(region(wedge), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 8), "wedge: the face is the intersection");
    check(s.lines.size() == 1 && s.lines[0].size() == 3, "wedge: one edge through the apex");
    check(close(s.lines[0][1][0], 1) && close(s.lines[0][1][1], 0), "wedge: the apex is in it");
}

// A set inside the box has a closed edge.
void a_bounded_set_has_a_closed_edge() {
    const Figure::RegionShape s = Figure::region_shape(region(square), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 4), "square: the face");
    check(s.loops.size() == 1 && s.loops[0].size() == 4 && s.lines.empty(), "square: closed edge");
}

// Sets that miss the box, fill it, or have a row without a normal.
void the_set_may_miss_or_fill_the_box() {
    const Figure::RegionShape out = Figure::region_shape(region({{{1, 0}, -5}}), -2, 2, -2, 2);
    check(out.faces.empty() && out.lines.empty() && out.loops.empty(), "outside: nothing");
    const Figure::RegionShape in = Figure::region_shape(region({{{1, 0}, 5}}), -2, 2, -2, 2);
    check(close(area(in.faces), 16) && in.lines.empty() && in.loops.empty(),
          "containing the box: no edge on the box");
    const Figure::RegionShape none = Figure::region_shape(region({{{0, 0}, 1}}), -2, 2, -2, 2);
    check(close(area(none.faces), 16) && none.lines.empty() && none.loops.empty(),
          "a row without a normal cuts nothing and has no edge");
    const Figure::RegionShape point = Figure::region_shape(region({}), -2, 2, -2, 2);
    check(close(area(point.faces), 16), "no rows: the whole box");
}

// A row that is a corner of the box leaves no edge of length zero.
void an_edge_through_a_corner_has_no_repeated_point() {
    const Figure::RegionShape s = Figure::region_shape(region({{{1, 1}, 4}}), -2, 2, -2, 2);
    check(s.lines.empty() || s.lines[0].size() == 2, "a row through a corner of the box");
    const Figure::RegionShape t =
        Figure::region_shape(region({{{1, 1}, 0}, {{-1, -1}, 0}}), -2, 2, -2, 2);
    check(t.lines.size() <= 1 && t.loops.size() <= 1, "two rows on one line: a strip of no area");
}

// Whether p satisfies every row, up to tol.
bool feasible(const std::vector<Figure::Row> &rows, const Point &p, double tol) {
    for (const Figure::Row &r : rows) {
        if (r.a[0] * p[0] + r.a[1] * p[1] > r.b + tol) {
            return false;
        }
    }
    return true;
}

// Whether p lies on the line of some row.
bool on_some_row(const std::vector<Figure::Row> &rows, const Point &p) {
    for (const Figure::Row &r : rows) {
        if (on_line({p}, r.a, r.b)) {
            return true;
        }
    }
    return false;
}

// Property: for random rows, the face and the edge lie in the set, the edge on the rows.
void random_regions_have_their_set_as_face() {
    Rng rng(83);
    bool in_set = true, on_rows = true, area_matches = true;
    for (int trial = 0; trial < 60; ++trial) {
        // one to four random rows a' x <= b
        std::vector<Figure::Row> rows;
        const int m = 1 + trial % 4;
        for (int i = 0; i < m; ++i) {
            const std::vector<double> u = rng.uniform(3, -1.0, 1.0);
            rows.push_back({{u[0], u[1]}, 1.5 * u[2]});
        }
        const Figure::RegionShape s = Figure::region_shape(region(rows), -2, 2, -2, 2);
        // the vertices of the face and of the edge
        for (const Outline &f : s.faces) {
            for (const Point &p : f) {
                in_set = in_set && feasible(rows, p, 1e-9) && std::abs(p[0]) <= 2 + 1e-9 &&
                         std::abs(p[1]) <= 2 + 1e-9;
            }
        }
        for (const auto *edges : {&s.lines, &s.loops}) {
            for (const Outline &e : *edges) {
                for (const Point &p : e) {
                    in_set = in_set && feasible(rows, p, 1e-9);
                    on_rows = on_rows && on_some_row(rows, p);
                }
            }
        }
        // sampled points of the box with a margin from every row
        bool inside = false;
        for (int k = 0; k < 200 && !inside; ++k) {
            const std::vector<double> z = rng.uniform(2, -2.0, 2.0);
            inside = feasible(rows, {z[0], z[1]}, -1e-3);
        }
        area_matches = area_matches && (!inside || area(s.faces) > 0);
    }
    check(in_set, "random rows: the face and the edge lie in the set and the box");
    check(on_rows, "random rows: the edge lies on the rows");
    check(area_matches, "random rows: a set that meets the box has a face");
}

// A band along the edge: the face is the set without its inner part, a hole that turns the other
// way.
void a_band_shows_the_side_only() {
    auto shape = [](std::vector<Figure::Row> rows, double width) {
        Figure::Layer l = region(std::move(rows));
        l.band_width = width;
        return Figure::region_shape(l, -2, 2, -2, 2);
    };
    // a halfspace x <= 1: a tenth of the axes, 0.4 wide and 4 high, whatever the length of the row
    for (const double scale : {1.0, 50.0}) {
        const Figure::RegionShape s = shape({{{scale, 0}, scale}}, 0.1);
        check(s.faces.size() == 2 && close(area(s.faces), 1.6), "halfspace: the band");
        check(s.lines.size() == 1 && on_line(s.lines[0], {1, 0}, 1), "halfspace: the edge stays");
    }
    // two rows: the band goes around the corner; the set of the inner rows is left out
    const double wide = area(shape({{{1, 0}, 1}, {{0, 1}, 1}}, 0.1).faces);
    check(close(wide, 9 - 2.6 * 2.6), "corner: the set without the smaller one");
    // a row that touches nothing adds no band
    check(close(area(shape({{{1, 0}, 1}, {{1, 0}, 1.05}}, 0.1).faces), 1.6), "a redundant row");
    // an edge just outside the axes: the part of its band that lies in them
    check(close(area(shape({{{1, 0}, 2.1}}, 0.1).faces), 0.3 * 4), "an edge beside the axes");
    // a band wider than the set, and none: the whole set
    check(close(area(shape({{{1, 0}, 1}}, 5).faces), 12), "a wide band fills the set");
    check(shape({{{1, 0}, 1}}, std::numeric_limits<double>::infinity()).faces.size() == 1,
          "infinity: no hole");
}

// The option reaches the regions of unbounded polytopes and of halfspaces; bounded sets stay full.
void the_band_width_is_an_option() {
    const Polytope wall = test::halfspace(test::column({1, 0}), 0.5);
    const Polytope box = test::polytope({{test::column({1, 0}), 1},
                                         {test::column({-1, 0}), 1},
                                         {test::column({0, 1}), 1},
                                         {test::column({0, -1}), 1}});
    auto width = [](const Polytope &P, const PlotOptions &options) {
        Figure fig;
        plot(fig, Specification::unsafe_set(P), {0, 1}, options);
        return fig.layers().at(0).band_width;
    };
    check(std::isinf(width(wall, {})), "the default fills");
    check(width(wall, {.band_width = 0.05}) == 0.05, "an unbounded set has the band");
    check(std::isinf(width(box, {.band_width = 0.05})), "a bounded set is filled");
    Figure fig;
    plot_halfspaces(fig, box, {0, 1}, {.band_width = 0.05});
    check(fig.layers().size() == 4 && fig.layers()[0].band_width == 0.05, "halfspaces");
    // the exports: two paths for the face, the outer one and the hole
    Figure one;
    plot(one, Specification::unsafe_set(wall), {0, 1}, {.band_width = 0.05});
    check(one.tikz().find("nan nan") != std::string::npos, "TikZ: the face has a hole");
    // a width of 0, below or NaN is refused
    for (const double wrong : {0.0, -1.0, std::nan("")}) {
        check(test::raises([&] { (void)width(wall, {.band_width = wrong}); }, Error::wrong_value),
              "a band has a width");
    }
}

// The colors of the four rows of the table, and what the user's options change.
void the_style_table_holds() {
    use_cora_colors("CORA:default");
    // an unbounded and a bounded polytope, and the first layer of a plot of a specification
    const Polytope wall = test::halfspace(test::column({1, 0}), 0.5);
    const Polytope box = test::polytope({{test::column({1, 0}), 1},
                                         {test::column({-1, 0}), 1},
                                         {test::column({0, 1}), 1},
                                         {test::column({0, -1}), 1}});
    auto first = [](const Specification &spec, const PlotOptions &options = {}) {
        Figure fig;
        plot(fig, spec, {0, 1}, options);
        return fig.layers().at(0);
    };
    // the four rows of the table
    Figure::Layer l = first(Specification::unsafe_set(wall));
    check(l.kind == Figure::Kind::region && l.style == "unsafe", "unsafe: a region");
    check(l.edge.hex() == cora_color("CORA:unsafe").hex() &&
              l.face.hex() == cora_color("CORA:unsafeLight").hex(),
          "unsafe, unbounded: red edge, light red face");
    l = first(Specification::unsafe_set(box));
    check(l.edge.hex() == cora_color("CORA:unsafe").hex() &&
              l.face.hex() == cora_color("CORA:unsafe").hex(),
          "unsafe, bounded: red face");
    l = first(Specification::safe_set(wall));
    check(l.style == "safe" && l.edge.hex() == cora_color("CORA:safe").hex() &&
              l.face.hex() == cora_color("CORA:safeLight").hex(),
          "safe, unbounded: green edge, light green face");
    l = first(Specification::safe_set(box));
    check(l.edge.hex() == cora_color("CORA:safe").hex() &&
              l.face.hex() == cora_color("CORA:safe").hex(),
          "safe, bounded: green face");
    // an invariant looks like a safe set
    l = first(Specification::invariant(wall));
    check(l.style == "safe" && l.face.hex() == cora_color("CORA:safeLight").hex(),
          "an invariant is a safe set");
    // a strip and a wedge go on, a triangle does not
    l = first(Specification::unsafe_set(
        test::polytope({{test::column({1, 0}), 1}, {test::column({-1, 0}), 1}})));
    check(l.face.hex() == cora_color("CORA:unsafeLight").hex(), "a strip is unbounded");
    l = first(Specification::unsafe_set(test::polytope(
        {{test::column({1, 1}), 1}, {test::column({1, -1}), 1}, {test::column({-1, 0}), 1}})));
    check(l.face.hex() == cora_color("CORA:unsafe").hex(), "a triangle is bounded");
    // the color of the user wins: FaceColor > Color > the style (as CORA's readPlotOptions)
    l = first(Specification::unsafe_set(wall), {.label = "wall", .color = "CORA:blue"});
    check(l.edge.hex() == cora_color("CORA:blue").hex() &&
              l.face.hex() == cora_color("CORA:blue").hex() && l.label == "wall",
          "color: edge and face");
    l = first(Specification::unsafe_set(wall),
              {.color = "CORA:blue", .face_color = "CORA:green", .edge_color = "CORA:red"});
    check(l.edge.hex() == cora_color("CORA:red").hex() &&
              l.face.hex() == cora_color("CORA:green").hex(),
          "face_color and edge_color win over color");
}

// A row on a dimension that is not shown does not bound the plane; no row at all does not either.
void rows_of_other_dimensions_do_not_bound() {
    const Polytope P = Polytope(Tensor({{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}}), test::vec({1, 1}));
    Figure fig;
    plot(fig, Specification::unsafe_set(P), {0, 1});
    check(fig.layers().at(0).face.hex() == cora_color("CORA:unsafeLight").hex(),
          "rows of another dimension: unbounded");
    check(fig.layers().at(0).rows.size() == 2, "and kept");
}

// Another set is drawn by its own plot, in the style of its row, opaque.
void other_sets_are_drawn_as_themselves() {
    Figure fig;
    const Zonotope Z(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}}));
    plot(fig, Specification::unsafe_set(Z), {0, 1}, {.label = "Z"});
    plot(fig, Specification::safe_set(Z), {0, 1});
    plot(fig, Specification::unsafe_set(Z), {0, 1}, {.color = "CORA:blue"});
    const std::vector<Figure::Layer> &layers = fig.layers();
    check(layers.size() == 3 && layers[0].kind == Figure::Kind::polygons, "a polygon layer");
    check(layers[0].edge.hex() == cora_color("CORA:unsafe").hex() &&
              layers[0].face.hex() == cora_color("CORA:unsafe").hex() && layers[0].filled &&
              layers[0].face_alpha == 1.0 && layers[0].label == "Z",
          "unsafe: red, opaque");
    check(layers[1].edge.hex() == cora_color("CORA:safe").hex() &&
              layers[1].face.hex() == cora_color("CORA:safe").hex(),
          "safe: green");
    check(layers[2].edge.hex() == cora_color("CORA:blue").hex() &&
              layers[2].face.hex() == cora_color("CORA:blue").hex(),
          "the color of the user");
}

// What is not a specification of a set is refused.
void a_custom_specification_is_refused() {
    Figure fig;
    check(
        test::raises(
            [&] { plot(fig, Specification::custom([](const ContSet &) { return true; }), {0, 1}); },
            Error::wrong_value),
        "a custom specification is not drawn");
}

// A figure with an unsafe wedge and a safe halfspace, both labeled.
Figure two_regions() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.color = "CORA:blue"});
    plot(fig,
         Specification::unsafe_set(
             test::polytope({{test::column({1, 1}), 1.5}, {test::column({1, -1}), 1.5}})),
         {0, 1}, {.label = "unsafe set"});
    plot(fig, Specification::safe_set(test::halfspace(test::column({0, 1}), 1.5)), {0, 1},
         {.label = "safe set"});
    fig.legend();
    return fig;
}

// The TikZ of a region: one style, used by the face, the edge and the legend.
void the_tikz_has_one_style_per_region() {
    const std::string text = two_regions().tikz();
    const std::size_t tikzpicture = text.find("\\begin{tikzpicture}"),
                      styles = text.find("unsafe1/"), axis = text.find("\\begin{axis}");
    check(tikzpicture < styles && styles < axis,
          "the styles come right after \\begin{tikzpicture}");
    check(count(text, "\\pgfplotsset{") == 1, "in one block");
    check(has(text, "unsafe1/.style={draw=CORAcolorUnsafe, fill=CORAcolorUnsafeLight, line "
                    "width=0.48pt}"),
          "unsafe: the style");
    check(has(text, "safe1/.style={draw=CORAcolorSafe, fill=CORAcolorSafeLight"),
          "safe: the style");
    check(has(text, "\\addplot[unsafe1, draw=none, forget plot]"), "the face has no edge");
    check(has(text, "\\addplot[unsafe1, fill=none, forget plot"), "the edge has no fill");
    check(has(text, "\\addlegendimage{unsafe1, area legend}\n  \\addlegendentry{unsafe set}"),
          "the legend shows the style");
    check(count(text, "draw=CORAcolorUnsafe") == 1,
          "the colors are written once: in the style, not in the plots");
}

// Unclipped, on axes about -0.55..0.55, the unsafe x <= 1 has a face beyond them and edge at x = 1.
void the_tikz_edge_lies_on_the_row_only() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{0.5, 0}, {0, 0.5}})), {0, 1});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1)), {0, 1});
    const std::string text = fig.tikz({.thin = false, .clip = false});
    const std::size_t face = text.find("draw=none"), edge = text.find("fill=none");
    check(face != std::string::npos && edge != std::string::npos, "both passes");
    const std::string edge_text = text.substr(edge, text.find("};", edge) - edge);
    check(count(edge_text, "(1,") == 2 && count(edge_text, "(") == 2,
          "the edge is two points at x = 1");
    const std::string face_text = text.substr(face, edge - face);
    check(has(face_text, "(-") && !has(edge_text, "(-"),
          "the face reaches beyond the axes, the edge does not");
}

// Names are unique, and a color that is no cora-macs color is written as RGB.
void styles_are_unique_and_may_be_rgb() {
    FigureGrid grid(1, 2);
    for (int c = 0; c < 2; ++c) {
        plot(grid.at(0, c), Specification::unsafe_set(test::halfspace(test::column({1, 0}), c)),
             {0, 1}, {.label = "u"});
    }
    const std::string text = grid.tikz();
    check(has(text, "unsafe1/.style") && has(text, "unsafe2/.style"), "unique names");
    check(text.find("unsafe2/.style") < text.find("\\begin{groupplot}"),
          "the styles of the group stand before it");
    check(count(text, "\\pgfplotsset{") == 1, "in one block");
    const std::string rgb = grid.tikz({.coramacs = false});
    check(has(rgb, "unsafe1/.style={draw={rgb,1:red,0.9451;green,0.5529;blue,0.5686}, fill={rgb,"),
          "explicit colors");
    const std::string standalone = grid.tikz({.standalone = true});
    check(has(standalone, "\\definecolor{CORAcolorUnsafeLight}{rgb}{0.9882,0.9098,0.9137}"),
          "the one value of unsafeLight");
}

// A region that is empty in the box has a style (the legend uses it) but no plot.
void an_empty_region_has_a_style_only() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({1, 0}), -1000)), {0, 1},
         {.label = "far"});
    fig.xlim = std::array<double, 2>{-1, 1};
    fig.legend();
    const std::string text = fig.tikz();
    check(has(text, "unsafe1/.style") && has(text, "\\addlegendimage{unsafe1, area legend}"),
          "the style and the legend entry stay");
    check(!has(text, "unsafe1, draw=none") && !has(text, "unsafe1, fill=none"),
          "but nothing is drawn for it");
}

// A group with external data writes a file per cell, which the group inputs.
void a_group_writes_a_file_per_cell() {
    FigureGrid grid(1, 2);
    plot(grid.at(0, 0), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1)), {0, 1},
         {.label = "wall"});
    plot(grid.at(0, 1), Specification::safe_set(test::halfspace(test::column({0, 1}), 1)), {0, 1},
         {.label = "floor"});
    grid.at(0, 0).legend();
    grid.at(0, 1).legend();
    const std::string path = "test_plot_region_group.tikz";
    grid.save_tikz(path, {.external_data = true});
    const std::string text = read(path);
    check(has(text, "\\input{test_plot_region_group_0_0.tex}") &&
              has(text, "\\input{test_plot_region_group_0_1.tex}"),
          "the group inputs its cells");
    check(!has(text, "\\addplot") && has(text, "unsafe1/.style") && has(text, "safe1/.style") &&
              has(text, "\\nextgroupplot"),
          "the general file has the styles and the axes, no plot");
    const std::string cell = read("test_plot_region_group_0_1.tex");
    check(has(cell, "\\addplot[safe1, draw=none") && has(cell, "coordinates") && !has(cell, ".dat"),
          "a cell has its plots with their coordinates");
    // the general file has every cell's axis options, the cell files only data
    check(count(text, "xmin=") == 2 && count(text, "xmax=") == 2 && count(text, "ymin=") == 2 &&
              count(text, "ymax=") == 2 && count(text, "\\nextgroupplot[") == 2,
          "the general file has the limits of each cell");
    for (const char *file : {"test_plot_region_group_0_0.tex", "test_plot_region_group_0_1.tex"}) {
        const std::string data = read(file);
        check(!has(data, "xmin") && !has(data, "ymax") && !has(data, "xlabel") &&
                  !has(data, "legend") && !has(data, "nextgroupplot"),
              std::string(file) + ": no axis options and no legend commands");
    }
    // the joint legend: its entries stand in the first axes, and a node below the group refers it
    const std::string name = "testplotregiongrouplegend";
    const std::size_t first = text.find("\\input{test_plot_region_group_0_0.tex}"),
                      second = text.find("\\input{test_plot_region_group_0_1.tex}");
    check(has(text, "legend to name=" + name + ", legend columns=2") &&
              has(text, "\\pgfplotslegendfromname{" + name + "}") &&
              count(text, "\\addlegendentry") == 2,
          "one joint legend with two columns");
    check(second > text.find("\\addlegendentry{floor}") &&
              text.find("\\addlegendentry{wall}") < text.find("\\addlegendentry{floor}") &&
              first < text.find("\\addlegendimage{unsafe1, area legend}"),
          "its entries follow the input of the first cell, in the order they appear");
    check(text.find("\\pgfplotslegendfromname{") > text.find("\\end{groupplot}") &&
              !has(text, "legend pos"),
          "the node is below the group, and no axes has a legend of its own");
    // per-axes legends: each cell's entries follow its input
    grid.joint_legend = false;
    grid.save_tikz(path, {.external_data = true});
    const std::string each = read(path);
    check(!has(each, "legend to name") && count(each, "\\addlegendentry") == 2 &&
              each.find("\\input{test_plot_region_group_0_1.tex}") <
                  each.find("\\addlegendentry{floor}"),
          "joint_legend off: an entry after the input of its cell");
    std::remove(path.c_str());
    std::remove("test_plot_region_group_0_0.tex");
    std::remove("test_plot_region_group_0_1.tex");
    // a single figure keeps its tables
    Figure fig = two_regions();
    fig.save_tikz(path, {.external_data = true});
    check(has(read(path), "table[x=x, y=y] {test_plot_region_group_1.dat}"), "a figure: tables");
    for (int k = 1; k <= 5; ++k) {
        std::remove(("test_plot_region_group_" + std::to_string(k) + ".dat").c_str());
    }
    std::remove(path.c_str());
}

// Two cells with the same label share one entry, whose image is that of the first.
void a_joint_legend_names_each_label_once() {
    FigureGrid grid(2, 2);
    for (int k = 0; k < 4; ++k) {
        plot(grid.at(k / 2, k % 2),
             Specification::unsafe_set(test::halfspace(test::column({1, 0}), k)), {0, 1},
             {.label = k == 3 ? "other" : "wall"});
        grid.at(k / 2, k % 2).legend(k == 0);
    }
    const std::string text = grid.tikz();
    check(count(text, "\\addlegendentry") == 2 && has(text, "\\addlegendentry{other}") &&
              has(text, "legend to name=legend, legend columns=2"),
          "each label once, even where the legend of the cell is off");
    check(count(text, "legend to name") == 1 &&
              count(text, "\\pgfplotslegendfromname{legend}") == 1,
          "one legend");
    // walls x <= 2 and x <= 3 cover the axes: their edges lie outside and are cut away
    check(count(text, "forget plot") == 6, "no region plot has an entry of its own");
}

// The same label with another look keeps both entries and warns once.
void a_label_with_two_looks_is_warned_about() {
    FigureGrid grid(1, 2);
    plot(grid.at(0, 0), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0)), {0, 1},
         {.label = "set"});
    plot(grid.at(0, 1), Specification::safe_set(test::halfspace(test::column({1, 0}), 0)), {0, 1},
         {.label = "set"});
    grid.at(0, 0).legend();
    std::vector<std::string> warnings;
    const WarningHandler previous =
        set_warning_handler([&](const Message &warning) { warnings.push_back(warning.line()); });
    const std::string text = grid.tikz();
    set_warning_handler(previous);
    check(count(text, "\\addlegendentry{set}") == 2, "both looks keep their entry");
    check(warnings.size() == 1 && has(warnings[0], "'set' stands for different looks"),
          "one warning");
}

// The columns follow the labels and the width of the group, one to four.
void the_legend_columns_follow_labels_and_width() {
    const std::vector<std::string> two = {"a", "b"}, six(6, "a long label here");
    check(FigureGrid::legend_columns(two, 20) == 2,
          "two short labels in a wide group: two columns");
    check(FigureGrid::legend_columns(six, 100) == 4, "never more than four");
    check(FigureGrid::legend_columns(six, 10) == 2, "long labels in a narrow group: fewer");
    check(FigureGrid::legend_columns(six, 1) == 1 && FigureGrid::legend_columns({}, 10) == 1,
          "at least one column, also without labels");
    check(FigureGrid::legend_columns(std::vector<std::string>(1, "x"), 100) == 1,
          "one entry: one column");
}

// A grid whose cells hold a region and a set (first cell), and a region (second cell).
FigureGrid legend_grid() {
    FigureGrid grid(1, 2);
    plot(grid.at(0, 0), Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.label = "Set"});
    plot(grid.at(0, 0), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.5)),
         {0, 1}, {.label = "Unsafe"});
    plot(grid.at(0, 1), Specification::safe_set(test::halfspace(test::column({1, 0}), 0.5)), {0, 1},
         {.label = "Safe"});
    grid.at(0, 0).legend();
    return grid;
}

// All exports list the entries in the same order: cell by cell, by zorder (the region is first).
void the_joint_legend_has_one_order_in_every_export() {
    const FigureGrid grid = legend_grid();
    const std::vector<const Figure::Layer *> layers = grid.joint_legend_layers();
    check(layers.size() == 3 && layers[0]->label == "Unsafe" && layers[1]->label == "Set" &&
              layers[2]->label == "Safe",
          "the layers: Unsafe, Set, Safe");
    const std::string tikz = grid.tikz(), svg = grid.svg();
    check(tikz.find("\\addlegendentry{Unsafe}") < tikz.find("\\addlegendentry{Set}") &&
              tikz.find("\\addlegendentry{Set}") < tikz.find("\\addlegendentry{Safe}"),
          "TikZ: the same order");
    check(svg.find(">Unsafe<") < svg.find(">Set<") && svg.find(">Set<") < svg.find(">Safe<"),
          "SVG: the same order");
    // one frame for the whole group, none in the cells; the swatches show face and edge
    check(count(svg, "rx=\"3\"") == 1 && count(svg, ">Unsafe<") == 1, "SVG: one joint legend");
    check(has(svg, "<rect x=") && has(svg, "fill=\"" + cora_color("CORA:unsafeLight").hex() +
                                               "\" fill-opacity=\"1\" stroke=\"" +
                                               cora_color("CORA:unsafe").hex() + "\"/>"),
          "SVG: the swatch has the face and the edge");
    // per-axes legends: only the cell whose legend is on
    FigureGrid each = legend_grid();
    each.joint_legend = false;
    check(count(each.svg(), "rx=\"3\"") == 1 && each.joint_legend_layers().empty() &&
              !has(each.svg(), ">Safe<"),
          "joint_legend off: the legend of the cell");
    // a group without a legend, and a single figure, have no joint one
    FigureGrid none(1, 2);
    plot(none.at(0, 0), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1)), {0, 1},
         {.label = "x"});
    check(none.joint_legend_layers().empty() && !has(none.svg(), "rx=\"3\""),
          "no legend is on: none shown");
}

// The frame lies on top of the layers: axis on top in every axes, and last in the SVG.
void the_frame_lies_on_top_of_the_layers() {
    FigureGrid grid(1, 2);
    for (int c = 0; c < 2; ++c) {
        plot(grid.at(0, c), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.5)),
             {0, 1});
    }
    check(count(grid.tikz(), "axis on top") == 2 && count(grid.tikz(), "\\nextgroupplot[") == 2,
          "TikZ: axis on top in each axes of a group");
    Figure one;
    plot(one, Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.5)), {0, 1});
    check(count(one.tikz(), "axis on top") == 1, "TikZ: and in a single axes");
    const std::string svg = one.svg();
    check(svg.find("<g fill=") < svg.find("fill=\"none\" stroke=\"black\"/>"),
          "SVG: the frame is drawn after the region");
}

// SVG: one group holds the colors; the face has no stroke and the edge no fill.
void the_svg_draws_face_and_edge_apart() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{0.5, 0}, {0, 0.5}})), {0, 1});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.25)), {0, 1});
    const std::string svg = fig.svg();
    check(has(svg, "<g fill=\"" + cora_color("CORA:unsafeLight").hex() + "\" stroke=\"" +
                       cora_color("CORA:unsafe").hex() + "\""),
          "the colors are on the group");
    check(has(svg, "stroke=\"none\"/>") && has(svg, "fill=\"none\"/>"),
          "the face has no stroke, the edge no fill");
    const std::size_t edge = svg.find("fill=\"none\"/>");
    const std::size_t d = svg.rfind("d=\"", edge);
    check(count(svg.substr(d, edge - d), "L") == 1, "the edge is one segment");
    // a region without a shape draws nothing
    Figure empty;
    plot(empty, Specification::unsafe_set(test::halfspace(test::column({1, 0}), -1000)), {0, 1});
    check(!has(empty.svg(), "<g fill"), "no group for an empty region");
}

// edge_overlay is off by default; on, a layer is as before and its edge is copied on top.
void the_edge_overlay_copies_the_edge_on_top() {
    const Zonotope Z(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}}));
    const Specification wall = Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1));
    // off: one layer each
    Figure plain;
    plot(plain, Z, {0, 1});
    plot(plain, wall, {0, 1}, {.label = "wall"});
    check(plain.layers().size() == 2, "off: no copies");
    // on: the layers as before, then a dashed copy of each edge, above all and without a label
    Figure fig;
    plot(fig, Z, {0, 1}, {.label = "Z", .edge_overlay = true});
    plot(fig, wall, {0, 1}, {.label = "wall", .edge_overlay = true});
    const std::vector<Figure::Layer> &layers = fig.layers();
    check(layers.size() == 4, "on: a copy per layer");
    check(layers[0].kind == Figure::Kind::polygons && layers[0].filled && !layers[0].dashed &&
              layers[0].label == "Z" && layers[0].zorder == plain.layers()[0].zorder,
          "the set is as without the option");
    check(layers[1].kind == Figure::Kind::polygons && !layers[1].filled && layers[1].dashed &&
              layers[1].label.empty() && layers[1].zorder == 5 &&
              layers[1].edge.hex() == layers[0].edge.hex() &&
              layers[1].polygons.size() == layers[0].polygons.size(),
          "its edge: a dashed layer on top, no label");
    check(layers[2].kind == Figure::Kind::region && !layers[2].dashed &&
              layers[2].label == "wall" && layers[2].zorder == 0,
          "the region is as without the option");
    check(layers[3].kind == Figure::Kind::region_edge && layers[3].dashed &&
              layers[3].label.empty() && layers[3].zorder == 5 && layers[3].rows.size() == 1 &&
              layers[3].edge.hex() == layers[2].edge.hex(),
          "its edge: a dashed region edge on top, same rows, no label");
}

// The overlay of a specification has the edge color and width of its region, bounded or not.
void the_overlay_of_a_specification_has_the_edge_color() {
    use_cora_colors("CORA:default");
    // an unbounded and a bounded polytope
    const Polytope wall = test::halfspace(test::column({1, 0}), 0.5);
    const Polytope box = test::polytope({{test::column({1, 0}), 1},
                                         {test::column({-1, 0}), 1},
                                         {test::column({0, 1}), 1},
                                         {test::column({0, -1}), 1}});
    const std::vector<std::pair<Specification, std::string>> cases = {
        {Specification::unsafe_set(wall), "CORA:unsafe"},
        {Specification::unsafe_set(box), "CORA:unsafe"},
        {Specification::safe_set(wall), "CORA:safe"},
        {Specification::safe_set(box), "CORA:safe"}};
    // plot(spec, edge_overlay) needs no further option
    for (const auto &[spec, name] : cases) {
        Figure fig;
        plot(fig, spec, {0, 1}, {.edge_overlay = true});
        const std::vector<Figure::Layer> &layers = fig.layers();
        check(layers.size() == 2 && layers[1].kind == Figure::Kind::region_edge && layers[1].dashed,
              name + ": plot(spec, edge_overlay) adds a dashed edge");
        check(layers[1].edge.hex() == cora_color(name).hex() &&
                  layers[1].edge.hex() == layers[0].edge.hex() &&
                  layers[1].line_width == layers[0].line_width,
              name + ": the overlay has the full edge color and the width of the edge");
    }
    // the fill of an unbounded region is light, its overlay is not
    Figure fig;
    plot(fig, Specification::unsafe_set(wall), {0, 1}, {.edge_overlay = true});
    check(fig.layers()[0].face.hex() == cora_color("CORA:unsafeLight").hex() &&
              fig.layers()[1].edge.hex() == cora_color("CORA:unsafe").hex(),
          "unbounded: light fill, full-color overlay");
}

// A set that is plotted later cannot cover the dashed edge, in SVG and in TikZ.
void a_later_plot_cannot_cover_the_edge_overlay() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.color = "CORA:red", .edge_overlay = true});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.5)), {0, 1},
         {.edge_overlay = true});
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{2, 0}, {0, 2}})), {0, 1},
         {.color = "CORA:blue", .face_alpha = 1.0});
    const std::string svg = fig.svg();
    const std::string later = "fill=\"" + cora_color("CORA:blue").hex() + "\"";
    check(has(svg, later), "the later set is drawn");
    // both dashed edges come after it
    const std::size_t blue = svg.find(later);
    const std::size_t first_dash = svg.find("stroke-dasharray=\"", blue);
    check(first_dash != std::string::npos && count(svg.substr(blue), "stroke-dasharray=") == 2,
          "svg: the two dashed edges are above the later set");
    const std::string tikz = fig.tikz();
    const std::size_t blue_plot = tikz.rfind("CORAcolorBlue", tikz.find("dashed"));
    check(blue_plot != std::string::npos && blue_plot < tikz.find("dashed"),
          "tikz: the dashed edges are plotted after the later set");
}

// The copy of the edge has no legend entry: a labelled layer keeps its one.
void the_edge_overlay_has_no_legend_entry() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.color = "CORA:red", .edge_overlay = true});
    plot(fig, Specification::safe_set(test::halfspace(test::column({1, 0}), 0.5)), {0, 1},
         {.label = "safe set", .edge_overlay = true});
    fig.legend();
    check(count(fig.svg(), "width=\"14\" height=\"10\"") == 1, "svg: one legend row");
    const std::string tikz = fig.tikz();
    check(count(tikz, "\\addlegendentry") == 1, "tikz: one legend entry");
    const std::size_t dashed = tikz.find("dashed, fill=none");
    check(dashed != std::string::npos &&
              has(tikz.substr(dashed, tikz.find("coordinates", dashed) - dashed), "forget plot"),
          "tikz: the edge copy is a forget plot");
    // every layer without a label has none, and the labelled ones keep theirs
    int labelled = 0;
    for (const Figure::Layer &l : fig.layers()) {
        labelled += !l.label.empty();
        check(l.zorder != 5 || l.label.empty(), "a copy on top has no label");
    }
    check(labelled == 1, "one label");
}

// The layers of a region as a wrapper takes them out.
void the_layer_has_the_rows() {
    Figure fig;
    plot(fig,
         Specification::unsafe_set(
             test::polytope({{test::column({1, 1}), 1.5}, {test::column({1, -1}), 1.5}})),
         {0, 1});
    const Figure::Layer &l = fig.layers().at(0);
    check(l.rows.size() == 2 && close(l.rows[0].b, 1.5) && close(l.rows[1].a[1], -1),
          "the rows and the shaded side");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    a_halfspace_has_an_edge_on_its_row_only();
    a_wedge_is_an_intersection();
    a_bounded_set_has_a_closed_edge();
    the_set_may_miss_or_fill_the_box();
    an_edge_through_a_corner_has_no_repeated_point();
    random_regions_have_their_set_as_face();
    a_band_shows_the_side_only();
    // the rest on every backend
    test::for_each_backend([](const std::string &) {
        the_style_table_holds();
        the_band_width_is_an_option();
        rows_of_other_dimensions_do_not_bound();
        other_sets_are_drawn_as_themselves();
        a_custom_specification_is_refused();
        the_layer_has_the_rows();
        the_tikz_has_one_style_per_region();
        the_tikz_edge_lies_on_the_row_only();
        styles_are_unique_and_may_be_rgb();
        an_empty_region_has_a_style_only();
        // the joint legend and the group files
        a_group_writes_a_file_per_cell();
        a_joint_legend_names_each_label_once();
        the_frame_lies_on_top_of_the_layers();
        the_legend_columns_follow_labels_and_width();
        the_joint_legend_has_one_order_in_every_export();
        a_label_with_two_looks_is_warned_about();
        the_svg_draws_face_and_edge_apart();
        the_edge_overlay_copies_the_edge_on_top();
        the_overlay_of_a_specification_has_the_edge_color();
        a_later_plot_cannot_cover_the_edge_overlay();
        the_edge_overlay_has_no_legend_entry();
    });
    return test::finish("plot region");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
