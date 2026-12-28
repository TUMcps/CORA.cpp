// test_plot_probability_property - what the plots of probabilities draw, on random data
//
// A plot of a probability over the cells draws exactly the cells that have one, each with the
// corners of its cell, a likelier cell not lighter; the plot of the transitions shades the cells
// that the column of the cell reaches; the plot of the densities of a normal law fills the box of
// its m-sigma bound.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/plot.m
// CORA: discrDynamics/@markovchain/plotP.m
// CORA: discrDynamics/@markovchain/plot_reach.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/plot.m
// CORA: contDynamics/@linProbSys/plot.m
// PROPERTY: discrDynamics/@markovchain/plot.m
// PROPERTY: discrDynamics/@markovchain/plotP.m
// PROPERTY: discrDynamics/@markovchain/plot_reach.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/plot.m
// PROPERTY: contDynamics/@linProbSys/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::plotting;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// Whether (x, y) lies in the polygons of a layer, holes counted out (even-odd rule).
bool inside(const Figure::Layer &layer, double x, double y) {
    bool in = false;
    for (const auto &polygon : layer.polygons) {
        for (std::size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
            const auto &p = polygon[i], &q = polygon[j];
            if ((p[1] > y) != (q[1] > y) && x < p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1])) {
                in = !in;
            }
        }
    }
    return in;
}

/// The darkness (less red and green is darker) of the filled layers over the center of each cell
/// of 2 by 3, by (column, row); the cells of one shade are united into one outline.
std::map<std::pair<int, int>, double> drawn(const Figure &fig) {
    std::map<std::pair<int, int>, double> out;
    for (const Figure::Layer &layer : fig.layers()) {
        for (int i = 0; layer.filled && i < 4; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (inside(layer, 2.0 * i + 1, 3.0 * j + 1.5)) {
                    out[{i, j}] = -(layer.face.r + layer.face.g);
                }
            }
        }
    }
    return out;
}

/// The chain over 4 by 3 cells of 2 by 3.
MarkovChain chain() { return MarkovChain(Partition(Tensor({{0.0, 8.0}, {0.0, 9.0}}), {4, 3})); }

/// The cells with a probability are drawn, the likelier ones darker.
void probabilities_shade_their_cells() {
    Rng rng(131);
    const MarkovChain C = chain();
    for (int t = 0; t < 10; ++t) {
        Vector p(13, 0.0);
        for (std::size_t c = 1; c < p.size(); ++c) {
            p[c] = rng.uniform(0, 1) < 0.5 ? rng.uniform(0.01, 1.0) : 0.0;
        }
        p[1 + std::size_t(t)] = 1.5;
        Figure fig;
        plot_probability(fig, C, vec(p), {0, 1});
        const auto cells = drawn(fig);
        std::size_t positive = 0;
        for (std::size_t c = 0; c + 1 < p.size(); ++c) {
            const std::pair<int, int> at{int(c % 4), int(c / 4)};
            positive += p[c + 1] > 0 ? 1 : 0;
            check(cells.count(at) == (p[c + 1] > 0 ? 1U : 0U), "plotP: the cells with a mass");
            if (p[c + 1] > 0) {
                const std::pair<int, int> most{t % 4, t / 4};
                check(cells.at(at) <= cells.at(most) + 1e-12, "plotP: the likeliest is darkest");
            }
        }
        check(cells.size() == positive, "simulation plot: no other polygon");
    }
}

/// The panes of the transitions of a cell shade the cells that its columns reach.
void transitions_shade_the_reached_cells() {
    Rng rng(132);
    for (int t = 0; t < 6; ++t) {
        MarkovChain C = chain();
        const int64_t cell = t;
        Vector ends, during;
        for (int k = 0; k < 8; ++k) {
            ends.insert(ends.end(), {rng.uniform(0.0, 8.0), rng.uniform(0.0, 9.0)});
            during.insert(during.end(), {rng.uniform(0.0, 8.0), rng.uniform(0.0, 9.0)});
        }
        C.build(Tensor::from_data(ends, {8, 2}), Tensor::from_data(during, {8, 2}), 0, cell);
        FigureGrid grid = plot_transitions(C, 0, cell);
        check(grid.cols() == 3, "plot_reach: three panes");
        for (int pane = 1; pane < 3; ++pane) {
            // the column of the cell, at the end or over the step
            const Vector column =
                (pane == 1 ? C.T(0) : C.OT(0)).dense().slice(1, cell + 1, cell + 2).data();
            const auto shaded = drawn(grid.at(0, pane));
            std::size_t reached = 0;
            for (std::size_t c = 1; c < column.size(); ++c) {
                const std::pair<int, int> at{int((c - 1) % 4), int((c - 1) / 4)};
                reached += column[c] > 0 ? 1 : 0;
                check(shaded.count(at) == (column[c] > 0 ? 1U : 0U),
                      "plot: the cells of the column");
            }
            check(reached > 0, "plot: a reached cell");
        }
        check(!grid.at(0, 0).layers().empty(), "plot: the cell it starts in");
    }
}

/// The densities of N(c, diag(s^2)) are drawn over [c - m s, c + m s].
void densities_fill_the_bound() {
    Rng rng(133);
    for (int t = 0; t < 8; ++t) {
        const Vector c = rng.uniform(2, -3, 3), s = rng.uniform(2, 0.2, 2);
        const double m = rng.uniform(1.0, 3.0);
        ReachSet<ProbZonotope> R;
        R.time_point = {ProbZonotope(Zonotope(vec(c), Tensor::zeros({0, 2})),
                                     Tensor::from_data({s[0], 0, 0, s[1]}, {2, 2}))};
        R.time_interval = R.time_point;
        Figure fig;
        plot_density(fig, R, {0, 1}, {}, m);
        double low[2] = {1e9, 1e9}, high[2] = {-1e9, -1e9};
        for (const Figure::Layer &layer : fig.layers()) {
            // the extent of the drawn cells
            for (const auto &cell : layer.polygons) {
                for (const auto &p : cell) {
                    for (int d = 0; d < 2; ++d) {
                        low[d] = std::min(low[d], p[std::size_t(d)]);
                        high[d] = std::max(high[d], p[std::size_t(d)]);
                    }
                }
            }
        }
        for (std::size_t d = 0; d < 2; ++d) {
            check(close(low[d], c[d] - m * s[d], 1e-9) && close(high[d], c[d] + m * s[d], 1e-9),
                  "linProbSys plot: the box of the bound");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    probabilities_shade_their_cells();
    transitions_shade_the_reached_cells();
    densities_fill_the_bound();
    return test::finish("plot probability property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
