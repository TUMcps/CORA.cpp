// test_plot_zoom - the zoomed inset of a figure: where it stands, the rectangle and the lines to
//
// it, and what SVG and TikZ write; the layers and the TikZ text of a zoomed figure and of a
// zoomed cell of a group are compared with snapshots

// Authors:       Claude Sonnet 5.5
// Written:       10-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"
#include "snapshot.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using namespace cora::plotting;
using test::check;
using test::check_snapshot;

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

// A curve that swings around zero and decays, a box, and an unsafe region above y = 1.2.
Figure curve_figure() {
    use_cora_colors("CORA:default");
    Figure fig;
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({0, -1}), -1.2)), {0, 1},
         {.label = "unsafe"});
    plot(fig, Zonotope(test::vec({8.5, 0}), Tensor({{1.0, 0}, {0, 0.001}})), {0, 1},
         {.label = "box"});
    std::vector<Tensor> curve;
    for (int i = 0; i <= 10; ++i) {
        curve.push_back(
            Tensor({{static_cast<double>(i), (i % 2 == 0 ? 1 : -1) * std::exp(-i / 2.0)}}));
    }
    plot(fig, curve, {0, 1}, {.label = "curve"});
    fig.xlabel = "$t$";
    fig.ylabel = "$x$";
    fig.legend();
    return fig;
}

Figure zoomed_figure() {
    Figure fig = curve_figure();
    fig.zoom({.x = {7, 10}, .y = {-0.0015, 0.0015}, .at = Corner::lower_right});
    return fig;
}

// The layout of the zoom as text, for the snapshot.
std::string dump_zoom(const Figure &fig) {
    const Figure::Limits lim = fig.limits();
    const Figure::ZoomLayout l = fig.zoom_layout(lim);
    std::ostringstream out;
    out.precision(9);
    out << "rect";
    for (double v : l.rect) {
        out << " " << v;
    }
    out << "\ninset";
    for (double v : l.inset) {
        out << " " << v;
    }
    out << "\n";
    for (const std::array<int, 2> &link : l.links) {
        out << "link " << link[0] << " " << link[1] << "\n";
    }
    return test::dump_layers(fig) + out.str();
}

void the_layout_marks_the_region_and_joins_it_to_the_inset() {
    const Figure fig = zoomed_figure();
    const Figure::ZoomLayout l = fig.zoom_layout(fig.limits());
    check(l.links.size() == 2, "layout: two lines join the region and the inset");
    // the inset is in the lower right corner, with the default size, inside the axes
    check(l.inset[2] > 0.9 && l.inset[0] > 0.5 && l.inset[1] < 0.1 && l.inset[3] < 0.5,
          "layout: the inset stands in the lower right corner");
    check(test::close(l.inset[2] - l.inset[0], 0.35) && test::close(l.inset[3] - l.inset[1], 0.3),
          "layout: the inset has the size asked for");
    // the region is where the limits say, and the lines do not cross the inset
    const Figure::Limits lim = fig.limits();
    check(test::close(l.rect[0], (7 - lim.x0) / (lim.x1 - lim.x0)), "layout: the region's x");
    check(test::close(l.rect[3], (0.0015 - lim.y0) / (lim.y1 - lim.y0)), "layout: the region's y");
    // each line ends at a corner of the region and a corner of the inset, never twice at one
    check(l.links[0][0] != l.links[1][0] && l.links[0][1] != l.links[1][1],
          "layout: the lines leave different corners");
}

void a_box_and_the_corners_place_the_inset() {
    Figure fig = curve_figure();
    fig.zoom(
        {.x = {7, 10}, .y = {-0.0015, 0.0015}, .box = std::array<double, 4>{0.1, 0.5, 0.4, 0.8}});
    const Figure::ZoomLayout l = fig.zoom_layout(fig.limits());
    check(l.inset == std::array<double, 4>({0.1, 0.5, 0.4, 0.8}), "box: the inset is the box");
    // the corners
    for (const auto &[corner, left, lower] :
         {std::tuple{Corner::upper_left, true, false},
          std::tuple{Corner::upper_right, false, false}, std::tuple{Corner::lower_left, true, true},
          std::tuple{Corner::lower_right, false, true}}) {
        fig.zoom({.x = {7, 10}, .y = {-0.0015, 0.0015}, .at = corner});
        const std::array<double, 4> a = fig.zoom_layout(fig.limits()).inset;
        check((a[0] < 0.5) == left && (a[1] < 0.5) == lower, "corner: where the inset stands");
    }
    // `best` is the corner that is free: boxes in the other three
    Figure crowded;
    for (const std::array<double, 2> c : {std::array<double, 2>{0, 10}, {10, 0}, {10, 10}}) {
        plot(crowded, Zonotope(test::vec({c[0], c[1]}), Tensor({{1, 0}, {0, 1}})), {0, 1});
    }
    crowded.zoom({.x = {1, 2}, .y = {1, 2}});
    const std::array<double, 4> free = crowded.zoom_layout(crowded.limits()).inset;
    check(free[0] < 0.5 && free[1] < 0.5, "best: the corner without data");
    // a region that the inset overlaps is not joined
    fig.zoom(
        {.x = {7, 10}, .y = {-0.0015, 0.0015}, .box = std::array<double, 4>{0.0, 0.0, 1.0, 1.0}});
    check(fig.zoom_layout(fig.limits()).links.empty(), "overlap: no lines");
    // the area of the inset is where a legend must not stand
    check(fig.zoom_area(fig.limits()).size() == 1 && curve_figure().zoom_area(fig.limits()).empty(),
          "area: only a zoomed figure has one");
}

void a_zoom_needs_a_region_and_a_box_inside_the_axes() {
    Figure fig = curve_figure();
    check(test::throws([&] { fig.zoom({.x = {3, 3}, .y = {0, 1}}); }), "region: x has an extent");
    check(test::throws([&] { fig.zoom({.x = {0, 1}, .y = {1, 0}}); }), "region: y is ordered");
    check(test::throws([&] { fig.zoom({.x = {0, 1}, .y = {0, 1}, .size = {0, 0.3}}); }),
          "size: positive");
    check(test::throws([&] { fig.zoom({.x = {0, 1}, .y = {0, 1}, .size = {0.3, 1.5}}); }),
          "size: at most one");
    check(test::throws([&] {
              fig.zoom(
                  {.x = {0, 1}, .y = {0, 1}, .box = std::array<double, 4>{0.5, 0.5, 0.2, 0.9}});
          }),
          "box: ordered");
    check(test::throws([&] { (void)curve_figure().zoom_layout(fig.limits()); }),
          "layout: of a figure that is not zoomed");
    Figure flat;
    plot(flat, Zonotope(test::vec({0, 0, 0}), Tensor({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})),
         {0, 1, 2});
    check(test::throws([&] { flat.zoom({.x = {0, 1}, .y = {0, 1}}); }), "3-D: cannot be zoomed");
    // the second call replaces the first, and clear() removes it
    fig.zoom({.x = {7, 10}, .y = {-0.1, 0.1}});
    fig.zoom({.x = {1, 2}, .y = {0, 1}});
    check(fig.zoomed() && fig.zoomed()->x[0] == 1, "zoom: the second call replaces the first");
    fig.clear();
    check(!fig.zoomed(), "zoom: clear() removes it");
}

void svg_draws_the_inset_with_the_rectangle_and_the_lines() {
    const std::string plain = curve_figure().svg(), zoomed = zoomed_figure().svg();
    // the rectangle, the white ground of the inset, its frame: three rects more; two lines
    check(count(zoomed, "<rect") >= count(plain, "<rect") + 3, "svg: the rectangle and the inset");
    check(count(zoomed, "<line") >= count(plain, "<line") + 2, "svg: the two lines");
    check(has(zoomed, "<clipPath id=\"zoom0_0\">"), "svg: the layers are cut at the inset");
    // the curve is drawn twice (main axes and inset), and the unsafe region too
    check(count(zoomed, "<path") >= count(plain, "<path") + 2,
          "svg: the layers again in the inset");
    check(!has(plain, "zoom0_0"), "svg: no inset without a zoom");
    // numbers on the ticks of the inset only if asked
    Figure labelled = curve_figure();
    labelled.zoom({.x = {7, 10}, .y = {-0.0015, 0.0015}, .tick_labels = true});
    check(count(labelled.svg(), "font-size=\"9\"") > 0 && count(zoomed, "font-size=\"9\"") == 0,
          "svg: tick labels of the inset on request");
}

void tikz_writes_a_second_axes_the_rectangle_and_the_lines() {
    const std::string text = zoomed_figure().tikz();
    check(has(text, "\\draw[black, very thin] (axis cs:7,-0.0015) rectangle (axis cs:10,0.0015);"),
          "tikz: the rectangle in the main axes");
    check(has(text, "\\coordinate (zoomAt) at (rel axis cs:"), "tikz: the inset's corner");
    check(count(text, "\\begin{axis}") == 2, "tikz: a second axes for the inset");
    check(has(text, "xmin=7, xmax=10, ymin=-0.0015, ymax=0.0015"), "tikz: its limits");
    check(has(text, "xticklabels={}, yticklabels={}"), "tikz: no tick labels by default");
    check(count(text, "\\draw[black, very thin] (zoom") == 2, "tikz: two lines to the inset");
    // the legend of the main axes lists each layer once: the inset has no entries
    check(count(text, "\\addlegendentry") == 3, "tikz: the inset adds no legend entries");
    // the layers again: the curve, the box and the unsafe region, within the inset
    check(count(text, "draw=CORAcolorBlue") >= 2 || count(text, "CORAcolorBlue") >= 2,
          "tikz: the layers are in the inset too");
    // numbers on request
    Figure labelled = curve_figure();
    labelled.zoom({.x = {7, 10}, .y = {-0.0015, 0.0015}, .tick_labels = true});
    check(!has(labelled.tikz(), "xticklabels={}") && has(labelled.tikz(), "tick label style"),
          "tikz: tick labels of the inset on request");
}

void snapshots_of_the_zoom() {
    const std::string here = __FILE__;
    check_snapshot(dump_zoom(zoomed_figure()), test::snapshot_path(here, "zoom.layers"),
                   "zoom layers", 1e-9);
    check_snapshot(zoomed_figure().tikz(), test::snapshot_path(here, "zoom.tikz"), "zoom tikz");
    // a cell of a group: the inset is placed by the cell's own coordinates
    FigureGrid grid(1, 2);
    grid.at(0, 0) = curve_figure();
    grid.at(0, 1) = zoomed_figure();
    check_snapshot(grid.tikz(), test::snapshot_path(here, "zoom_group.tikz"), "zoom group tikz");
    check(has(grid.tikz(), "(zoomAt2)") && !has(grid.tikz(), "(zoomAt1)"),
          "group: only the zoomed cell has an inset");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_layout_marks_the_region_and_joins_it_to_the_inset();
    a_box_and_the_corners_place_the_inset();
    a_zoom_needs_a_region_and_a_box_inside_the_axes();
    svg_draws_the_inset_with_the_rectangle_and_the_lines();
    tikz_writes_a_second_axes_the_rectangle_and_the_lines();
    snapshots_of_the_zoom();
    return test::finish("plot zoom");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
