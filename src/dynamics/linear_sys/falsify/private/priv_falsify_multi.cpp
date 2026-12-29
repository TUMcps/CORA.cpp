// priv_falsify_multi - one linear program per specification and time, each until it has converged
//
// Every specification at every grid time in its window is a cell with its own program and, for a
// nonlinear system, its own linearization point: the program is solved about its own solution while
// the simulated robustness falls. A cell is finished when its optima over the grids have converged
// or its program has no solution; a time between two finished cells is not solved on finer grids.
// The grids have 10, 20, ... input intervals, until a run violates a specification, every cell is
// finished, the least value of all cells has converged, or max_time has passed.
//
// Syntax:
//           FalsifyResult r = priv_falsify_multi(programs, problem, specs, options);
//
// Inputs:
//           programs - the system as its grids and candidates
//           problem - the sets and the horizon
//           specs - the halfspaces and windows of the specifications
//           options - max_time and n_const_inp
//
// Outputs:
//           r - the run of the least robustness and whether it violates a specification
//
// See also: priv_falsify.h
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m
// CORA: global/functions/helper/dynamics/falsify/falsifyMultiOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Cells ---------------------------------------------------------------------------------------

/// One specification at one time: its optima over the grids and its last solution.
struct Cell {
    double t = 0;
    std::vector<double> optima, z;
    int64_t N = 0;
    bool finished = false;
    bool last = false; ///< the nearest old cell was finished: solve once more
};

/// The least value of all cells so far and the unknowns that attain it.
struct Best {
    double value = std::numeric_limits<double>::infinity();
    std::vector<double> z;
    int64_t N = 0;
};

/// The cell of the time t: the history of the nearest old one; finished between two finished ones.
Cell aux_cell(const std::vector<Cell> &old, double t, double eps) {
    Cell out;
    double nearest = std::numeric_limits<double>::infinity();
    for (const auto &j : old) {
        if (std::abs(j.t - t) < nearest) {
            nearest = std::abs(j.t - t);
            out = j;
        }
    }
    out.last = out.finished;
    out.finished = false;
    for (std::size_t j = 0; j + 1 < old.size(); ++j) {
        out.finished = out.finished || (old[j].finished && old[j + 1].finished &&
                                        t >= old[j].t - eps && t <= old[j + 1].t + eps);
    }
    out.t = t;
    return out;
}


// The Programs ------------------------------------------------------------------------------------

/// The program of one cell on the grid of N intervals, the first linearization being `grid`;
/// returns the run that violates, if one does.
std::pair<bool, FalsifyCandidate> aux_solve(const FalsifyPrograms &s, const FalsifyProblem &p,
                                            const FalsifySpec &spec, const FalsifyGrid &grid,
                                            std::size_t j, int64_t N, Cell &cell, Best &best) {
    double value = std::numeric_limits<double>::infinity();
    // a nonlinear system is linearized about the solution of the cell, at most ten times
    for (int i = 0; i < (s.linear ? 1 : 10); ++i) {
        const bool warm = !s.linear && !cell.z.empty();
        const FalsifyGrid own = warm ? s.grid(N, cell.z, cell.N) : FalsifyGrid{};
        const FalsifyGrid &from = warm ? own : grid;
        // a formula reads the whole grid, a set one time
        const FalsifyGrid one =
            spec.formula ? from : FalsifyGrid{{from.outputs[j]}, from.variables, from.step};
        const FalsifySolution sol = priv_falsify_solve(s.n, s.m, s.eps, p, one, {spec}, N);
        if (!sol.found) {
            break;
        }
        cell.z = sol.z;
        cell.N = N;
        // the value of the program, for a nonlinear system of the simulated run
        FalsifyCandidate c;
        if (!s.linear || sol.robustness < 0) {
            c = s.candidate(sol.z, N);
            if (c.violates) {
                return {true, std::move(c)};
            }
        }
        const double v = s.linear ? sol.robustness : c.robustness;
        const bool better = v < value - numerics::kInternalConsistency;
        value = std::min(value, v);
        if (v < best.value) {
            best = {v, sol.z, N};
        }
        if (!better) {
            break;
        }
    }
    // optima that differ by rounding are equal, else their noise never converges
    if (!cell.optima.empty() && std::abs(value - cell.optima.back()) <=
                                    numerics::kInternalConsistency * (1 + std::abs(value))) {
        value = cell.optima.back();
    }
    cell.optima.push_back(value);
    cell.finished = cell.last || !std::isfinite(value) || priv_check_convergence(cell.optima);
    return {false, {}};
}

/// The grids of 10, 20, ... intervals and the programs of their open cells.
FalsifyResult aux_multi(const FalsifyPrograms &programs, const FalsifyProblem &problem,
                        const std::vector<FalsifySpec> &specs, const FalsifyOptions &options) {
    // 1. the first grid and no cells
    int64_t N = options.n_const_inp.value_or(std::min<int64_t>(10, programs.max_N));
    std::vector<std::vector<Cell>> cells(specs.size());
    Best best;
    std::vector<double> bests;
    const auto start = std::chrono::steady_clock::now();
    const auto late = [&]() {
        const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - start;
        return spent.count() > options.max_time;
    };

    while (true) {
        // 2. the grid about the centres
        const FalsifyGrid grid = programs.grid(N, {}, 0);
        bool open = false;
        for (std::size_t i = 0; i < specs.size(); ++i) {
            std::vector<Cell> next;
            for (std::size_t j = 0; j < grid.outputs.size(); ++j) {
                const double t = grid.outputs[j].t;
                if (t < specs[i].t_lo - programs.eps || t > specs[i].t_hi + programs.eps ||
                    (specs[i].formula && !next.empty())) {
                    continue;
                }
                // 3. the program of the cell, unless it is finished
                Cell cell = aux_cell(cells[i], t, programs.eps);
                if (!cell.finished && !(late() && best.N > 0)) {
                    auto [violates, c] =
                        aux_solve(programs, problem, specs[i], grid, j, N, cell, best);
                    if (violates) {
                        return {true, c.robustness, N, c.run};
                    }
                }
                open = open || !cell.finished;
                next.push_back(std::move(cell));
            }
            cells[i] = std::move(next);
        }
        // 4. the next grid while a cell is open and the least value of all has not converged
        bests.push_back(best.value);
        const bool stalled = priv_check_convergence(bests);
        if (!open || stalled || options.n_const_inp || N >= programs.max_N || late()) {
            break;
        }
        N = std::min(2 * N, programs.max_N);
    }

    // 5. the run of the least value
    if (best.N == 0) {
        return {false, std::numeric_limits<double>::infinity(), N, {}};
    }
    const FalsifyCandidate c = programs.candidate(best.z, best.N);
    return {c.violates, c.robustness, N, c.run};
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyResult priv_falsify_multi(const FalsifyPrograms &programs, const FalsifyProblem &problem,
                                 const std::vector<FalsifySpec> &specs,
                                 const FalsifyOptions &options) {
    // 1. the cells of the grids, refined until they are finished
    return aux_multi(programs, problem, specs, options);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
