// test_plot_region - the region of a specification: its shape (face and edge), its style and its
//
// renderers
//
// A region is the polytope of an unsafe set (shaded: the set) or of a safe set or an invariant
// (shaded: what lies outside). Its face is cut to the axes and has no edge; its edge lies on the
// rows of the polytope only, never on the box of the axes. The table of the style (red for an
// unsafe set, green for a safe one, the light fill where the set is unbounded) is checked on the
// layers, and the TikZ and SVG text for one named style per region, the styles in one block, and
// the files of a group.

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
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

// The layer of a region of the rows {(a, b)}, shaded as the sign says.
Figure::Layer region(std::vector<Figure::Row> rows, double sign) {
    Figure fig;
    return fig.add_region(std::move(rows), sign, Color(1, 0, 0), Color(1, 0.5, 0.5), "", "unsafe");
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
    const Figure::RegionShape s = Figure::region_shape(region({{{1, 0}, 1}}, -1), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 12), "halfspace: the face is x <= 1");
    check(s.lines.size() == 1 && s.lines[0].size() == 2 && on_line(s.lines[0], {1, 0}, 1),
          "halfspace: the edge is the row's line");
    check(s.loops.empty(), "halfspace: no closed edge");
    // the other side is the complement
    const Figure::RegionShape t = Figure::region_shape(region({{{1, 0}, 1}}, 1), -2, 2, -2, 2);
    check(close(area(t.faces), 4) && t.lines.size() == 1, "halfspace: the complement, same edge");
}

// An unsafe set is the intersection of its rows, a safe set the union of the outsides.
void a_wedge_is_an_intersection() {
    const Figure::RegionShape s = Figure::region_shape(region(wedge, -1), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 8), "wedge: the face is the intersection");
    check(s.lines.size() == 1 && s.lines[0].size() == 3, "wedge: one edge through the apex");
    check(close(s.lines[0][1][0], 1) && close(s.lines[0][1][1], 0), "wedge: the apex is in it");
    const Figure::RegionShape t = Figure::region_shape(region(wedge, 1), -2, 2, -2, 2);
    check(close(area(t.faces), 8), "wedge: the safe face is what lies outside");
    check(t.lines.size() == 1 && t.lines[0].size() == 3, "wedge: and its edge is the same");
}

// A set inside the box has a closed edge; the box cut off it is the hole of the safe face.
void a_bounded_set_has_a_closed_edge() {
    const Figure::RegionShape s = Figure::region_shape(region(square, -1), -2, 2, -2, 2);
    check(s.faces.size() == 1 && close(area(s.faces), 4), "square: the face");
    check(s.loops.size() == 1 && s.loops[0].size() == 4 && s.lines.empty(), "square: closed edge");
    const Figure::RegionShape t = Figure::region_shape(region(square, 1), -2, 2, -2, 2);
    check(t.faces.size() == 2 && close(area(t.faces), 12), "square: the safe face has a hole");
    check(t.loops.size() == 1, "square: its edge is the same loop");
}

// Sets that miss the box, fill it, or have a row without a normal.
void the_set_may_miss_or_fill_the_box() {
    const Figure::RegionShape out = Figure::region_shape(region({{{1, 0}, -5}}, -1), -2, 2, -2, 2);
    check(out.faces.empty() && out.lines.empty() && out.loops.empty(), "outside: nothing");
    const Figure::RegionShape all = Figure::region_shape(region({{{1, 0}, -5}}, 1), -2, 2, -2, 2);
    check(close(area(all.faces), 16) && all.lines.empty(), "outside, safe: the whole box");
    const Figure::RegionShape in = Figure::region_shape(region({{{1, 0}, 5}}, -1), -2, 2, -2, 2);
    check(close(area(in.faces), 16) && in.lines.empty() && in.loops.empty(),
          "containing the box: no edge on the box");
    const Figure::RegionShape none = Figure::region_shape(region({{{0, 0}, 1}}, -1), -2, 2, -2, 2);
    check(close(area(none.faces), 16) && none.lines.empty() && none.loops.empty(),
          "a row without a normal cuts nothing and has no edge");
    const Figure::RegionShape point = Figure::region_shape(region({}, -1), -2, 2, -2, 2);
    check(close(area(point.faces), 16), "no rows: the whole box");
}

// A row that is a corner of the box leaves no edge of length zero.
void an_edge_through_a_corner_has_no_repeated_point() {
    const Figure::RegionShape s = Figure::region_shape(region({{{1, 1}, 4}}, -1), -2, 2, -2, 2);
    check(s.lines.empty() || s.lines[0].size() == 2, "a row through a corner of the box");
    const Figure::RegionShape t =
        Figure::region_shape(region({{{1, 1}, 0}, {{-1, -1}, 0}}, -1), -2, 2, -2, 2);
    check(t.lines.size() <= 1 && t.loops.size() <= 1, "two rows on one line: a strip of no area");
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
    check(l.kind == Figure::Kind::region && l.sign < 0 && l.style == "unsafe", "unsafe: a region");
    check(l.edge.hex() == cora_color("CORA:unsafe").hex() &&
              l.face.hex() == cora_color("CORA:unsafeLight").hex(),
          "unsafe, unbounded: red edge, light red face");
    l = first(Specification::unsafe_set(box));
    check(l.edge.hex() == cora_color("CORA:unsafe").hex() &&
              l.face.hex() == cora_color("CORA:unsafe").hex(),
          "unsafe, bounded: red face");
    l = first(Specification::safe_set(wall));
    check(l.sign > 0 && l.style == "safe" && l.edge.hex() == cora_color("CORA:safe").hex() &&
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
                    "width=1.2pt}"),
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

// On axes about -1..1 the unsafe halfspace x <= 1 has a face beyond them and an edge at x = 1.
void the_tikz_edge_lies_on_the_row_only() {
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{0.5, 0}, {0, 0.5}})), {0, 1});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1)), {0, 1});
    const std::string text = fig.tikz({.thin = false});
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
    check(has(standalone, "\\definecolor{CORAcolorUnsafeLight}{rgb}{0.9059,0.7373,0.7373}"),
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
    plot(grid.at(0, 0), Specification::unsafe_set(test::halfspace(test::column({1, 0}), 1)),
         {0, 1});
    plot(grid.at(0, 1), Specification::safe_set(test::halfspace(test::column({0, 1}), 1)), {0, 1});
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
    // the safe region of a bounded set: the hole is one path with two loops
    Figure hole;
    plot(hole, Zonotope(test::vec({0, 0}), Tensor({{3, 0}, {0, 3}})), {0, 1});
    plot(hole,
         Specification::safe_set(test::polytope({{test::column({1, 0}), 1},
                                                 {test::column({-1, 0}), 1},
                                                 {test::column({0, 1}), 1},
                                                 {test::column({0, -1}), 1}})),
         {0, 1});
    check(count(hole.svg(), "Z M") >= 1, "the outside of a square: outer outline and hole");
}

// The layers of a region as a wrapper takes them out.
void the_layer_has_the_rows() {
    Figure fig;
    plot(fig,
         Specification::unsafe_set(
             test::polytope({{test::column({1, 1}), 1.5}, {test::column({1, -1}), 1.5}})),
         {0, 1});
    const Figure::Layer &l = fig.layers().at(0);
    check(l.rows.size() == 2 && close(l.rows[0].b, 1.5) && close(l.rows[1].a[1], -1) && l.sign < 0,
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
    test::for_each_backend([](const std::string &) {
        the_style_table_holds();
        rows_of_other_dimensions_do_not_bound();
        other_sets_are_drawn_as_themselves();
        a_custom_specification_is_refused();
        the_layer_has_the_rows();
        the_tikz_has_one_style_per_region();
        the_tikz_edge_lies_on_the_row_only();
        styles_are_unique_and_may_be_rgb();
        an_empty_region_has_a_style_only();
        a_group_writes_a_file_per_cell();
        the_svg_draws_face_and_edge_apart();
    });
    return test::finish("plot region");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
