// test_plot_tikz - the options of the TikZ export: colors, standalone documents, thinning, tables,
//
// sizes and the shared axes of a group, what each kind of layer is written as, the keys of a
// paper's look, ticks, and paths cut to the axes

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using namespace cora::plotting;
using test::check;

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

Zonotope shifted(double x) { return Zonotope(test::vec({x, 0}), Tensor({{1, 0}, {0, 1}})); }

// A figure with every kind of layer: a set, a specification, lines and points.
Figure every_layer() {
    // the colors are those of CORA's defaults
    use_cora_colors("CORA:default");
    Figure fig;
    plot(fig, shifted(0), {0, 1}, {.label = "set"});
    plot(fig, Specification::unsafe_set(test::halfspace(test::column({-1, 0}), -0.5)), {0, 1},
         {.label = "unsafe"});
    plot(fig, Tensor({{-1, 0}, {0, 1}, {1, 0}}), {0, 1}, {.label = "points"});
    plot(fig, std::vector<Tensor>{Tensor({{-1, -1}}), Tensor({{1, 0.5}})}, {0, 1},
         {.label = "line"});
    // the legend is off until legend(), as in matplotlib
    fig.legend();
    return fig;
}

void layers_are_written_as_their_kind() {
    const std::string text = every_layer().tikz();
    check(has(text, "plot filled=CORAcolorBlue"),
          "a set with CORA's blue and 0.2 is a `plot filled`");
    check(has(text, "unsafe1/.style={draw=CORAcolorUnsafe, fill=CORAcolorUnsafeLight"),
          "a region has its two colors, in a style");
    check(has(text, "only marks, mark=*"), "points are marks");
    check(has(text, "draw=CORAcolorBlue, fill=CORAcolorBlue, fill opacity=0.2") == false,
          "and not spelled out");
    check(count(text, "\\addplot") == 5, "one \\addplot per layer, two for the region");
    // one addplot per layer
    for (const char *label : {"set", "unsafe", "points", "line"}) {
        check(has(text, std::string("\\addlegendentry{") + label + "}"),
              std::string("legend: ") + label);
    }
    // The region reaches the limits of the axes, which are written as options.
    check(has(text, "xmin=") && has(text, "ymax="), "limits are written");
}

void colors_by_name_or_value() {
    const Figure fig = every_layer();
    check(has(fig.tikz(), "CORAcolorBlue") && !has(fig.tikz(), "rgb,1"), "by name in cora-macs");
    const std::string explicit_colors = fig.tikz({.coramacs = false});
    check(!has(explicit_colors, "CORAcolor") &&
              has(explicit_colors, "{rgb,1:red,0;green,0.447;blue,0.741}"),
          "coramacs = false writes RGB values");
    check(has(explicit_colors, "fill opacity=0.2") && has(explicit_colors, "area legend"),
          "with the style spelled out");
    Figure other;
    plot(other, shifted(0), {0, 1}, {.color = Color(0.1, 0.2, 0.3)});
    check(has(other.tikz(), "{rgb,1:red,0.1;green,0.2;blue,0.3}"), "a color that is not CORA's");
    Figure lighter;
    plot(lighter, shifted(0), {0, 1}, {.color = cora_color("CORA:reachSet", 2, 1)});
    check(has(lighter.tikz(), "plot filled=CORAcolorReachSet2"),
          "the lighter of two reachable sets by its cora-macs name");
    // a region's edge is as wide as a set's of the same width: 0.4 pt per pixel
    check(has(every_layer().tikz(), "unsafe1/.style={draw=CORAcolorUnsafe, "
                                    "fill=CORAcolorUnsafeLight, line width=0.48pt}"),
          "a region of 1.2 pixels has an edge of 0.48 pt");
}

void standalone_documents() {
    const Figure fig = every_layer();
    const std::string doc = fig.tikz({.standalone = true});
    // a standalone document
    check(doc.rfind("\\documentclass", 0) == 0 && has(doc, "\\begin{document}") &&
              has(doc, "\\end{document}"),
          "a document");
    check(has(doc, "\\definecolor{CORAcolorBlue}{rgb}{0,0.447,0.741}") &&
              has(doc, "\\definecolor{CORAcolorUnsafe}{rgb}{0.9451,0.5529,0.5686}"),
          "the colors it names, as cora-macs defines them");
    check(!has(doc, "CORAcolorYellow"), "and only those");
    check(has(doc, "plot filled/.style"), "with its style");
    check(!has(fig.tikz({.standalone = true, .coramacs = false}), "plot filled/.style"),
          "no style without cora-macs");
    check(!has(doc, "groupplots"), "no group library for one axes");
    check(fig.tikz().rfind('%', 0) == 0 && !has(fig.tikz(), "\\documentclass"), "not a document");
}

void thinning_and_numbers() {
    // the four sides of a square, 100 points each
    Figure fig;
    Outline square;
    for (int i = 0; i < 100; ++i) {
        square.push_back({i * 0.01, 0});
    }
    for (int i = 0; i < 100; ++i) {
        square.push_back({1, i * 0.01});
    }
    for (int i = 0; i < 100; ++i) {
        square.push_back({1 - i * 0.01, 1});
    }
    for (int i = 0; i < 100; ++i) {
        square.push_back({0, 1 - i * 0.01});
    }
    // collinear points are thinned
    fig.add_polygons({square}, Color(0, 0, 0), std::nullopt, 1, "", false);
    check(count(fig.tikz(), "(") == 5, "a square of 400 collinear points is its four corners");
    check(count(fig.tikz({.thin = false}), "(") == 401,
          "without thinning all points and the closing one");
    check(count(fig.tikz({.thin_tolerance = 1e-9}), "(") == 5,
          "collinear points go at any tolerance");
    Figure wavy;
    Outline curve;
    for (int i = 0; i <= 100; ++i) {
        curve.push_back({i * 0.01, 0.0005 * (i % 2)});
    }
    curve.push_back({1, 1});
    wavy.add_polyline(curve, Color(0, 0, 0), 1, "");
    check(count(wavy.tikz(), "(") < 10 && count(wavy.tikz({.thin_tolerance = 1e-5}), "(") == 102,
          "a ripple within the tolerance goes, a tighter tolerance keeps it");
    check(has(fig.tikz(), "(0,0) (1,0) (1,1) (0,1)") || has(fig.tikz(), "(0,0)"),
          "numbers have no trailing zeros");
}

void size_and_labels_and_sharing() {
    Figure fig = every_layer();
    fig.xlabel = "$x_1$";
    fig.ylabel = "$\\dot{x}$";
    // sizes and labels
    fig.title = "a {title}";
    const std::string text = fig.tikz({.width = "6cm", .height = "0.5\\linewidth"});
    check(has(text, "width=6cm") && has(text, "height=0.5\\linewidth"), "sizes are TeX lengths");
    check(has(text, "xlabel={$x_1$}") && has(text, "ylabel={$\\dot{x}$}") &&
              has(text, "title={a {title}}"),
          "texts pass through as LaTeX");
    FigureGrid grid(2, 2);
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            plot(grid.at(r, c), shifted(r + 3 * c));
            grid.at(r, c).xlabel = "$x$";
            grid.at(r, c).ylabel = "$y$";
        }
    }
    const std::string separate = grid.tikz();
    check(has(separate, "group size=2 by 2") && count(separate, "\\nextgroupplot") == 4 &&
              !has(separate, "descriptions"),
          "a group plot of four");
    check(count(separate, "xlabel=") == 4 && count(separate, "ylabel=") == 4,
          "each axes has its labels");
    grid.share_x = true;
    // shared axes
    grid.share_y = true;
    const std::string shared = grid.tikz();
    check(has(shared, "x descriptions at=edge bottom") &&
              has(shared, "y descriptions at=edge left"),
          "shared axes name them at the edge");
    check(count(shared, "xlabel=") == 2 && count(shared, "ylabel=") == 2,
          "and are labeled once per column and row");
    check(has(shared, "width=5cm") && has(shared, "height=4cm"),
          "a group has a smaller default size");
    check(count(shared, "xmin=-1.1") == 4 || has(shared, "xmin=-1.2"),
          "shared limits are the union");
}

void a_three_dimensional_figure() {
    use_cora_colors("CORA:default");
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0, 0}), Tensor({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})), {0, 1, 2},
         {.label = "cube"});
    fig.azimuth = -60;
    fig.elevation = 20;
    // the legend is off until legend(), as in matplotlib
    fig.legend();
    const std::string text = fig.tikz();
    // the 3-D figure
    check(count(text, "\\addplot3") == 6 && count(text, "forget plot") == 5,
          "six faces, one legend entry");
    check(has(text, "view={-60}{20}") && has(text, "zmin=") && has(text, "\\addlegendentry{cube}"),
          "the view and the z limits");
}

void tables_beside_the_file() {
    Figure fig = every_layer();
    check(test::raises([&] { fig.tikz({.external_data = true}); }, Error::wrong_value),
          "tikz returns text only, so it cannot write tables");
    const std::string path = "test_plot_tikz_output.tikz";
    fig.save_tikz(path, {.external_data = true});
    const std::string text = read(path);
    check(has(text, "table[x=x, y=y] {test_plot_tikz_output_1.dat}") &&
              has(text, "{test_plot_tikz_output_5.dat}") && !has(text, "coordinates"),
          "every layer reads its table");
    check(read("test_plot_tikz_output_1.dat").rfind("x y\n", 0) == 0, "a table has a header");
    for (int k = 1; k <= 5; ++k) {
        std::remove(("test_plot_tikz_output_" + std::to_string(k) + ".dat").c_str());
    }
    std::remove(path.c_str());
    check(test::throws([&] { fig.save_tikz("/nonexistent-folder/f.tikz"); }), "an unwritable path");
    // saving grids
    FigureGrid grid(1, 2);
    plot(grid.at(0, 0), shifted(0));
    plot(grid.at(0, 1), shifted(1));
    grid.save_tikz(path, {.standalone = true});
    check(has(read(path), "\\usepgfplotslibrary{groupplots}"),
          "a group document loads its library");
    std::remove(path.c_str());
    ChecksScope off(false);
    check(!fig.tikz().empty(), "with the checks off");
}

void legend_entries_match_their_plots() {
    // two unlabeled lines (the later trajectories of one plot call), then a labeled one
    Figure fig;
    fig.add_polyline({{0, 0}, {1, 1}}, Color(0, 0, 0), 1, "measurements");
    fig.add_polyline({{0, 1}, {1, 0}}, Color(0, 0, 0), 1, "");
    fig.add_polyline({{0, 2}, {1, 2}}, Color(0, 0, 0), 1, "");
    fig.add_points({{0.5, 0.5}}, Color(1, 0, 0), 2, "initial set");
    fig.legend();
    const std::string text = fig.tikz();
    check(count(text, "forget plot") == 2, "each unlabeled plot is left out of the legend");
    check(count(text, "\\addlegendentry") == 2, "one entry per labeled plot");
    check(has(text, "legend cell align=left"), "legend labels left-aligned");
    // without a legend nothing is forgotten
    Figure quiet;
    quiet.add_polyline({{0, 1}, {1, 0}}, Color(0, 0, 0), 1, "");
    check(!has(quiet.tikz(), "forget plot") && !has(quiet.tikz(), "legend cell align"),
          "no legend, no forget plot and no alignment");
}

void the_keys_of_a_paper() {
    // two labeled panels in one column of legend, exported with the keys of a paper
    FigureGrid grid(1, 2);
    for (int c = 0; c < 2; ++c) {
        plot(grid.at(0, c), shifted(c), {0, 1}, {.label = c == 0 ? "left" : "right"});
        grid.at(0, c).legend();
    }
    grid.legend_ncols = 1;
    const std::string text = grid.tikz({.horizontal_sep = "1.45cm",
                                        .font = "\\scriptsize",
                                        .axis_options = "rounded axis, title style={yshift=-1mm}",
                                        .legend_options = "inner sep=1pt",
                                        .axis_on_top = false});
    // the keys land in the group, the picture and the legend
    check(has(text, "horizontal sep=1.45cm, vertical sep=1.6cm"), "the space between the axes");
    check(has(text, "\\begin{tikzpicture}\n\\scriptsize\n"), "the font opens the picture");
    check(count(text, "rounded axis, title style={yshift=-1mm}") == 1 &&
              text.find("rounded axis") < text.find("\\nextgroupplot"),
          "the keys of every axes go to the group once");
    check(has(text, "legend columns=1") && has(text, "legend style={inner sep=1pt}"),
          "the legend's columns and style");
    check(!has(text, "axis on top"), "the layers may cover the ticks");
    // the joint legend: below the last row by default, else where it is told
    check(has(text, "(group c1r1.outer south west) -- (group c2r1.outer south east)") &&
              has(text, "\\pgfplotslegendfromname{legend}"),
          "the joint legend below the labels of the last row");
    check(has(grid.tikz({.legend_at = "group c2r1.outer south"}),
              "\\coordinate (jointlegend) at (group c2r1.outer south);"),
          "or where it is told");
    check(grid.tikz().find("\\end{tikzpicture}%\n") != std::string::npos,
          "the picture adds no space where it is input");
    // a single axes has no group to take them
    Figure single = every_layer();
    const std::string alone = single.tikz({.axis_options = "rounded axis", .legend_options = "x"});
    check(has(alone, "  rounded axis,\n") && has(alone, "legend style={x}") &&
              has(alone, "axis on top"),
          "a single axes takes the keys itself");
}

void ticks_where_asked() {
    // ticks given for the axes and for the zoom's inset, written in TikZ and SVG
    Figure fig;
    plot(fig, shifted(0));
    fig.xticks = std::vector<double>{-1, 0, 1};
    fig.yticks = std::vector<double>{-0.5, 0.25};
    fig.zoom({.x = {-0.2, 0.2},
              .y = {-0.2, 0.2},
              .at = Corner::upper_left,
              .xticks = std::vector<double>{0},
              .yticks = std::vector<double>{-0.1, 0.1}});
    const std::string text = fig.tikz();
    check(has(text, "xtick={-1, 0, 1}") && has(text, "ytick={-0.5, 0.25}"), "the axes' ticks");
    check(has(text, "xtick={0}, ytick={-0.1, 0.1}"), "the inset's ticks");
    check(count(text, "xtick=") == 2, "only where asked");
    const std::string svg = fig.svg();
    check(has(svg, ">0.25</text>") && !has(svg, ">0.5</text>"), "SVG writes the same ticks");
}

void paths_are_cut_to_the_axes() {
    // a line that runs far beyond the axes on both sides, and a polygon that reaches out
    Figure fig;
    Outline line;
    for (int i = -1000; i <= 1000; ++i) {
        line.push_back({i * 0.01, 0.5 * std::sin(i * 0.1)});
    }
    fig.add_polyline(line, Color(0, 0, 0), 1, "");
    fig.add_polygons({{{-50, -0.2}, {0.5, -0.2}, {0.5, 0.2}, {-50, 0.2}}}, Color(0, 0, 0),
                     Color(0, 0, 0), 1, "", false);
    fig.xlim = std::array<double, 2>{0, 1};
    fig.ylim = std::array<double, 2>{-1, 1};
    const std::string cut = fig.tikz({.thin = false}),
                      whole = fig.tikz({.thin = false, .clip = false});
    check(count(cut, "(") < 140 && count(whole, "(") > 2000,
          "the line keeps its points near the axes only");
    check(has(cut, "(-0.05,-0.2)") && !has(cut, "(-50,"), "the polygon is cut at the margin");
    check(has(whole, "(-50,-0.2)"), "without clip everything stays");
    // a line wholly outside the axes is dropped, its legend entry stays
    Figure away;
    away.add_polyline({{5, 5}, {6, 6}}, Color(0, 0, 0), 1, "far");
    away.add_polyline({{0, 0}, {1, 1}}, Color(0, 0, 0), 1, "near");
    away.xlim = std::array<double, 2>{0, 1};
    away.ylim = std::array<double, 2>{0, 1};
    away.legend();
    const std::string text = away.tikz();
    check(count(text, "\\addplot") == 1 &&
              has(text, "\\addlegendimage{draw=CORAcolorSimulations}") &&
              has(text, "\\addlegendentry{far}") && has(text, "\\addlegendentry{near}"),
          "a line cut away entirely keeps its legend entry");
}

void points_are_not_thinned() {
    // collinear marks are data, not a path: all of them stay
    Figure fig;
    std::vector<Point> dots;
    dots.reserve(20);
    for (int i = 0; i < 20; ++i) {
        dots.push_back({i * 0.05, 0});
    }
    fig.add_points(dots, Color(0, 0, 0), 2, "");
    check(count(fig.tikz(), "(") == 20, "twenty collinear points are twenty marks");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    layers_are_written_as_their_kind();
    colors_by_name_or_value();
    standalone_documents();
    thinning_and_numbers();
    size_and_labels_and_sharing();
    a_three_dimensional_figure();
    tables_beside_the_file();
    legend_entries_match_their_plots();
    points_are_not_thinned();
    the_keys_of_a_paper();
    ticks_where_asked();
    paths_are_cut_to_the_axes();
    return test::finish("plot tikz");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
