// markov_chain - the plots of a Markov chain over two dimensions of its partition
//
// plot_probability shades every cell by its probability, summed over the other dimensions, relative
// to the largest one. plot_transitions draws three figures side by side, all over the partition:
// the runs and reachable sets from a cell, the probabilities at the end of a step and those over
// it.
//
// Syntax:
//           plot_probability(fig, chain, p, {0, 1});
//           plot_probability(fig, chain, p, {0, 1}, options);
//           FigureGrid grid = plot_transitions(chain, input, cell, runs, R);
//
// Inputs:
//           fig - the figure that receives the layers
//           chain - a Markov chain
//           p - a probability of its states (N + 1), or of the pairs of state and input (N + 1, m)
//           options - color, label and zorder are used; optional, default: black
//           input - the number of an input
//           cell - the number of the cell the transitions start from
//           runs - trajectories from the cell; optional, default: none
//           R - the reachable sets from the cell; optional, default: none
//
// Outputs:
//           fig - the figure with one layer per level
//           grid - the figures
//
// See also: density, MarkovChain::build, MarkovChain::build_reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@markovchain/plotP.m
// CORA: discrDynamics/@markovchain/plot.m
// CORA: discrDynamics/@markovchain/plot_reach.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/density.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "global/plot/shades.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The probability of every pair of segments of the dimensions dims that has one.
std::map<std::pair<int64_t, int64_t>, double> aux_rectangles(const dynamics::Partition &field,
                                                             const Tensor &p,
                                                             const std::vector<int64_t> &dims) {
    const std::vector<double> states = (p.ndim() == 2 ? p.sum(1) : p).data();
    std::map<std::pair<int64_t, int64_t>, double> sums;
    for (std::size_t c = 0; c + 1 < states.size(); ++c) {
        if (states[c + 1] > 0) {
            const std::vector<int64_t> s = field.cell_segments({int64_t(c)}).front();
            sums[{s[std::size_t(dims[0])], s[std::size_t(dims[1])]}] += states[c + 1];
        }
    }
    return sums;
}

/// The rectangle of a pair of segments.
Outline aux_outline(const dynamics::Partition &field, const std::pair<int64_t, int64_t> &segments,
                    const std::vector<int64_t> &dims) {
    const std::vector<double> &x = field.dividers()[std::size_t(dims[0])];
    const std::vector<double> &y = field.dividers()[std::size_t(dims[1])];
    const auto i = std::size_t(segments.first), j = std::size_t(segments.second);
    return {{x[i], y[j]}, {x[i + 1], y[j]}, {x[i + 1], y[j + 1]}, {x[i], y[j + 1]}};
}

/// Column j of M.
CORA_FROM_NUMBERS Tensor aux_column(const SparseMatrix &M, int64_t j) {
    std::vector<double> unit(std::size_t(M.cols())), column(std::size_t(M.rows()));
    unit[std::size_t(j)] = 1;
    M.matvec(unit.data(), column.data());
    return Tensor::from_data(column, {M.rows()});
}

/// The reachable sets, the cell and the runs.
void aux_sources(Figure &fig, const dynamics::MarkovChain &chain, int64_t cell,
                 const std::vector<dynamics::Trajectory> &runs,
                 const std::vector<dynamics::ReachSet<>> &R) {
    for (const dynamics::ReachSet<> &branch : R) {
        plot(fig, branch, {0, 1});
    }
    plot(fig, chain.field().cell_intervals(std::vector<int64_t>{cell}).front(), {0, 1},
         {.face_color = "CORA:initialSet", .edge_color = "CORA:simulations", .filled = true});
    for (const dynamics::Trajectory &run : runs) {
        plot(fig, run, {0, 1});
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of plot_probability are wrong.
void aux_check_inputs(const dynamics::MarkovChain &chain, const Tensor &p,
                      const std::vector<int64_t> &dims) {
    const int64_t n = chain.field().dim();
    if (dims.size() != 2 || dims[0] < 0 || dims[0] >= n || dims[1] < 0 || dims[1] >= n) {
        CORA_FAIL(Error::wrong_value,
                  "a probability is drawn over two of the " + std::to_string(n) + " dimensions");
    }
    if (!((p.ndim() == 1 || p.ndim() == 2) && p.size(0) == chain.nr_of_states())) {
        CORA_FAIL(Error::dimension_mismatch, "p must have " + std::to_string(chain.nr_of_states()) +
                                                 " entries or rows, one per state");
    }
}

/// Raises if the inputs of plot_transitions are wrong.
void aux_check_transitions(const dynamics::MarkovChain &chain, int64_t cell) {
    if (cell < 0 || cell >= chain.field().nr_of_cells()) {
        CORA_FAIL(Error::out_of_domain, "there is no cell " + std::to_string(cell));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot_probability(Figure &fig, const dynamics::MarkovChain &chain, const Tensor &p,
                      const PlotDims &dims, const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(chain, p, dims);
    }

    // 1. the probability of the rectangles of the plane
    const auto sums = aux_rectangles(chain.field(), p, dims);
    // 2. the rectangles
    std::vector<Outline> cells;
    std::vector<double> values;
    // 3. one after the other
    for (const auto &[segments, value] : sums) {
        cells.push_back(aux_outline(chain.field(), segments, dims));
        values.push_back(value);
    }
    // 4. the shades
    priv_shades(fig, cells, values, options);
}

FigureGrid plot_transitions(const dynamics::MarkovChain &chain, int64_t input, int64_t cell,
                            const std::vector<dynamics::Trajectory> &runs,
                            const std::vector<dynamics::ReachSet<>> &R) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_transitions(chain, cell);
    }

    // 1. what the transitions were built from: the cell, the sets and the runs
    FigureGrid grid(1, 3);
    aux_sources(grid.at(0, 0), chain, cell, runs, R);
    // 2. the probabilities at the end of the step and over it
    plot_probability(grid.at(0, 1), chain, aux_column(chain.T(input), cell + 1));
    plot_probability(grid.at(0, 2), chain, aux_column(chain.OT(input), cell + 1));
    // 3. the partition on all of them
    for (int j = 0; j < 3; ++j) {
        plot(grid.at(0, j), chain.field(), {0, 1}, {.filled = false});
    }
    // 4. result
    return grid;
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
