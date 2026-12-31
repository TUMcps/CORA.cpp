// test_plot_snapshots - the layers (geometry within a tolerance) and the TikZ text (exactly) of a
//
// zonotope, a reachable set over time, a 2 x 2 group of axes, a three-dimensional zonotope and the
// regions of specifications (an unsafe halfspace, an unsafe wedge, a safe set of two rows, a 1 x 2
// group of them), the regions in the single-file form and in the form with data files, and a group
// in a paper's look (its keys, ticks, zorder, a zoom, runs at their own times, adaptive steps)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "snapshot.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::plotting;
using test::check_snapshot;
using test::dump_layers;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Zonotope initial_set() { return Zonotope(test::vec({1, 0}), Tensor({{0.1, 0}, {0, 0.1}})); }

ReachSet<> oscillator() {
    return LinearSys(Tensor({{-0.1, 1}, {-1, -0.1}}))
        .reach({.initial_set = initial_set(), .t_final = 1.0},
               alg::Standard{.time_step = 0.2, .taylor_terms = 6});
}

Figure zonotope_figure() {
    use_cora_colors("CORA:default");
    Figure fig;
    const Zonotope Z(test::vec({1, 0.5}), Tensor({{1, 0}, {0.3, 0.5}, {0, 0.2}}));
    plot(fig, Z, {0, 1}, {.label = "$\\mathcal{Z}$"});
    fig.xlabel = "$x_1$";
    fig.ylabel = "$x_2$";
    // the legend is off until legend(), as in matplotlib
    fig.legend();
    return fig;
}

Figure over_time_figure() {
    use_cora_colors("CORA:contDynamics");
    Figure fig;
    plot_over_time(fig, oscillator(), 0, {.label = "reachable set"});
    // the axis labels that the snapshot must carry
    fig.xlabel = "$t$";
    fig.ylabel = "$x_1$";
    // the legend is off until legend(), as in matplotlib
    fig.legend();
    use_cora_colors("CORA:default");
    return fig;
}

FigureGrid group_figure() {
    use_cora_colors("CORA:contDynamics");
    FigureGrid grid(2, 2);
    grid.share_x = true;
    const ReachSet<> R = oscillator();
    Figure &phase = grid.at(0, 0);
    plot(phase, Specification::unsafe_set(test::halfspace(test::column({-1, 0}), -1.1)), {0, 1},
         {.label = "unsafe"});
    plot(phase, R, {0, 1}, {.label = "reachable set"});
    plot(phase, initial_set(), {0, 1}, {.label = "initial set"});
    phase.xlabel = "$x_1$";
    phase.ylabel = "$x_2$";
    // the legend is off until legend(), as in matplotlib
    phase.legend();
    phase.title = "phase plane";
    plot_over_time(grid.at(0, 1), R, 0);
    grid.at(0, 1).ylabel = "$x_1$";
    // the second row plots x_2 over time, as the first plots x_1
    plot_over_time(grid.at(1, 0), R, 1);
    grid.at(1, 0).xlabel = "$t$";
    grid.at(1, 0).ylabel = "$x_2$";
    const LinearSys sys(Tensor({{-0.1, 1}, {-1, -0.1}}));
    const std::vector<Tensor> x =
        sys.simulate({.initial_state = Tensor({{1.0, 0.0}}), .t_final = 1.0},
                     alg::Exact{.time_step = 0.2})
            .points();
    plot_over_time(grid.at(1, 1), x, 0, 0.2, {.label = "simulation"});
    grid.at(1, 1).xlabel = "$t$";
    grid.at(1, 1).ylabel = "$x_1$";
    // the legend is off until legend(), as in matplotlib
    grid.at(1, 1).legend();
    use_cora_colors("CORA:default");
    return grid;
}

Figure three_dimensional_figure() {
    use_cora_colors("CORA:default");
    Figure fig;
    const Zonotope Z(test::vec({0, 0, 0}), Tensor({{1, 0, 0}, {0, 1, 0}, {0.5, 0.5, 1}}));
    plot(fig, Z, {0, 1, 2}, {.label = "Z"});
    fig.xlabel = "$x_1$";
    fig.ylabel = "$x_2$";
    fig.zlabel = "$x_3$";
    // all three axes are labelled and the legend is on, so the snapshot has both
    fig.legend();
    return fig;
}

// A figure of a box and a specification, with the limits of the box.
Figure region_figure(const Specification &spec, const std::string &label,
                     double band_width = std::numeric_limits<double>::infinity()) {
    use_cora_colors("CORA:default");
    Figure fig;
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.color = "CORA:blue"});
    plot(fig, spec, {0, 1}, {.label = label, .band_width = band_width});
    fig.xlabel = "$x_1$";
    fig.ylabel = "$x_2$";
    fig.legend();
    return fig;
}

// An unsafe halfspace, as a single figure.
Figure halfspace_figure() {
    return region_figure(Specification::unsafe_set(test::halfspace(test::column({1, 0}), 0.5)),
                         "unsafe set");
}

// Two rows: an unsafe wedge, and the same rows as a safe set.
const Specification wedge = Specification::unsafe_set(
    test::polytope({{test::column({1, 1}), 1.0}, {test::column({1, -1}), 1.0}}));

const Specification safe_wedge = Specification::safe_set(
    test::polytope({{test::column({1, 1}), 1.0}, {test::column({1, -1}), 1.0}}));

// The unsafe wedge and a zonotope after it, both with the edge on top.
Figure edge_overlay_figure() {
    use_cora_colors("CORA:default");
    Figure fig;
    plot(fig, wedge, {0, 1}, {.label = "unsafe set", .edge_overlay = true});
    plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.label = "Z", .color = "CORA:blue", .edge_overlay = true});
    fig.xlabel = "$x_1$";
    fig.ylabel = "$x_2$";
    fig.legend();
    return fig;
}

// One cell with the unsafe wedge, one with the safe set.
FigureGrid region_group() {
    FigureGrid grid(1, 2);
    use_cora_colors("CORA:default");
    for (int c = 0; c < 2; ++c) {
        Figure &fig = grid.at(0, c);
        plot(fig, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
             {.color = "CORA:blue"});
        plot(fig, c == 0 ? wedge : safe_wedge, {0, 1}, {.label = c == 0 ? "unsafe" : "safe"});
        fig.xlabel = "$x_1$";
        fig.legend();
    }
    return grid;
}

// Two panels over time in a paper's look (goal, adaptive sets, runs, dashed unsafe edge, zoom).
FigureGrid styled_group() {
    use_cora_colors("CORA:contDynamics");
    FigureGrid grid(1, 2);
    const Zonotope wide(test::vec({0}), Tensor({{1}})), thin(test::vec({0}), Tensor({{0.5}}));
    const ReachSet<> ours{.time_interval = {wide, thin}, .time = {0, 1, 3}};
    const ReachSet<> other{.time_interval = {thin, thin}, .time = {0, 2, 3}};
    const Trajectory run(std::nullopt, Tensor({{0.8}, {0.2}, {-0.1}, {0}}), std::nullopt,
                         {0, 0.4, 1.5, 3});
    // per panel: the goal set (a) or the unsafe set (b) first, then the sets and the run on top
    for (int c = 0; c < 2; ++c) {
        Figure &fig = grid.at(0, c);
        if (c == 0) {
            plot(fig, Interval(test::vec({2, -0.1}), test::vec({3, 0.1})), {0, 1},
                 {.label = "goal", .color = "CORA:safe", .face_alpha = 1.0, .zorder = 0});
        } else {
            plot(fig, Specification::unsafe_set(test::halfspace(test::column({0, -1}), -0.6)),
                 {0, 1}, {.label = "unsafe", .line_width = 1.0, .edge_overlay = true});
        }
        plot_over_time(fig, ours, 0, {.label = "ours", .num_colors = 2, .cidx = 2});
        plot_over_time(fig, other, 0,
                       {.label = c == 0 ? "" : "other", .face_alpha = 0.2, .num_colors = 2});
        plot_over_time(fig, run, 0, {.line_width = 0.5});
        fig.title = c == 0 ? "(a)" : "(b)";
        fig.xlim = std::array<double, 2>{0, 3};
        fig.ylim = std::array<double, 2>{-1.2, 1.2};
        fig.legend();
    }
    // the ticks of (a) and of its zoom, and a two-column legend
    grid.at(0, 0).yticks = std::vector<double>{-1, 0, 1};
    grid.at(0, 0).zoom({.x = {2, 3},
                        .y = {-0.2, 0.2},
                        .box = std::array<double, 4>{0.6, 0.05, 0.95, 0.3},
                        .xticks = std::vector<double>{2, 3},
                        .yticks = std::vector<double>{-0.1, 0.1}});
    grid.legend_ncols = 2;
    use_cora_colors("CORA:default");
    return grid;
}

// The text of an export with data files and the files it wrote, each in its own snapshot.
template <class Export>
void snapshots_of_the_files(const Export &save, const std::string &name,
                            const std::vector<std::string> &data_files) {
    const std::string here = __FILE__, stem = "snapshot_" + name;
    // the export writes the general file and the data files into the working folder
    save(stem + ".tikz");
    auto read = [](const std::string &path) {
        std::ifstream in(path);
        std::stringstream text;
        text << in.rdbuf();
        return text.str();
    };
    check_snapshot(read(stem + ".tikz"), test::snapshot_path(here, name + ".tikz"), name);
    std::remove((stem + ".tikz").c_str());
    // each data file against its snapshot, then removed
    for (const std::string &suffix : data_files) {
        check_snapshot(read(stem + suffix), test::snapshot_path(here, name + suffix),
                       name + suffix);
        std::remove((stem + suffix).c_str());
    }
}

void snapshots_of_the_regions() {
    const std::string here = __FILE__;
    check_snapshot(dump_layers(halfspace_figure()), test::snapshot_path(here, "halfspace.layers"),
                   "halfspace layers", 1e-9);
    check_snapshot(halfspace_figure().tikz(), test::snapshot_path(here, "halfspace.tikz"),
                   "halfspace tikz");
    check_snapshot(region_figure(wedge, "unsafe set").tikz(),
                   test::snapshot_path(here, "wedge.tikz"), "wedge tikz");
    check_snapshot(region_figure(safe_wedge, "safe set").tikz(),
                   test::snapshot_path(here, "safe_set.tikz"), "safe set tikz");
    // a band along the edge: the face has a hole
    check_snapshot(region_figure(wedge, "unsafe set", 0.05).tikz(),
                   test::snapshot_path(here, "band.tikz"), "band tikz");
    check_snapshot(dump_layers(edge_overlay_figure()),
                   test::snapshot_path(here, "edge_overlay.layers"), "edge overlay layers", 1e-9);
    check_snapshot(edge_overlay_figure().tikz(), test::snapshot_path(here, "edge_overlay.tikz"),
                   "edge overlay tikz");
    check_snapshot(region_group().tikz(), test::snapshot_path(here, "region_group.tikz"),
                   "region group tikz");
    // an unbounded polytope without a specification, with a band
    Figure unbounded;
    plot(unbounded, Zonotope(test::vec({0, 0}), Tensor({{1, 0}, {0, 1}})), {0, 1},
         {.color = "CORA:blue"});
    plot(unbounded, test::polytope({{test::column({1, 1}), 1.0}, {test::column({1, -1}), 1.0}}),
         {0, 1}, {.label = "P", .color = "CORA:red", .band_width = 0.05});
    unbounded.legend();
    check_snapshot(unbounded.tikz(), test::snapshot_path(here, "unbounded.tikz"), "unbounded tikz");
    // the form with files: the single figure reads tables, the group inputs a file per cell
    snapshots_of_the_files(
        [](const std::string &path) {
            halfspace_figure().save_tikz(path, {.external_data = true});
        },
        "halfspace_files", {"_1.dat", "_2.dat", "_3.dat"});
    snapshots_of_the_files(
        [](const std::string &path) { region_group().save_tikz(path, {.external_data = true}); },
        "region_group_files", {"_0_0.tex", "_0_1.tex"});
}

void snapshots_of_the_layers() {
    const std::string here = __FILE__;
    check_snapshot(dump_layers(zonotope_figure()), test::snapshot_path(here, "zonotope.layers"),
                   "zonotope layers", 1e-9);
    check_snapshot(dump_layers(over_time_figure()), test::snapshot_path(here, "over_time.layers"),
                   "over time layers", 1e-9);
    // the group: every cell's layers in one snapshot
    const FigureGrid grid = group_figure();
    std::string all;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            all += "cell " + std::to_string(r) + " " + std::to_string(c) + "\n" +
                   dump_layers(grid.at(r, c));
        }
    }
    check_snapshot(all, test::snapshot_path(here, "group.layers"), "group layers", 1e-9);
    check_snapshot(dump_layers(three_dimensional_figure()),
                   test::snapshot_path(here, "zonotope_3d.layers"), "3-D layers", 1e-9);
}

void snapshots_of_the_tikz_text() {
    const std::string here = __FILE__;
    // the tikz text of each figure must equal its stored snapshot file
    check_snapshot(zonotope_figure().tikz(), test::snapshot_path(here, "zonotope.tikz"),
                   "zonotope tikz");
    check_snapshot(over_time_figure().tikz(), test::snapshot_path(here, "over_time.tikz"),
                   "over time tikz");
    check_snapshot(group_figure().tikz(), test::snapshot_path(here, "group.tikz"), "group tikz");
    check_snapshot(three_dimensional_figure().tikz(), test::snapshot_path(here, "zonotope_3d.tikz"),
                   "3-D tikz");
    check_snapshot(group_figure().tikz({.standalone = true}),
                   test::snapshot_path(here, "group_standalone.tikz"), "standalone group tikz");
    check_snapshot(styled_group().tikz({.width = "0.33\\linewidth",
                                        .height = "3.4cm",
                                        .horizontal_sep = "1.45cm",
                                        .font = "\\scriptsize",
                                        .axis_options = "rounded axis",
                                        .legend_options = "inner sep=1pt",
                                        .axis_on_top = false}),
                   test::snapshot_path(here, "styled_group.tikz"), "styled group tikz");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    snapshots_of_the_layers();
    snapshots_of_the_tikz_text();
    snapshots_of_the_regions();
    return test::finish("plot snapshots");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
