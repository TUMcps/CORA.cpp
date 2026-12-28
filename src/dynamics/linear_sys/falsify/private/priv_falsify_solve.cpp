// priv_falsify_solve - the linear programs of the falsification at the grid times
//
// The program has the unknowns z = (x0, w_0, ..., w_{N-1}), the factors of the zonotopes that the
// initial state and the deviations lie in, and the distance d: x0 lies in the initial set, every
// deviation w_i in the input set, and the output y of a grid time in the window of a specification
// is bounded through it. An unsafe set gives min d with a_k y - d <= b_k for every row (the
// largest violation of a row, negative inside the set), a safe set gives, for each row k, the
// minimum of b_k - a_k y (negative outside the row). The result is the least optimum over the
// programs; an infeasible or unbounded program is skipped.
//
// Syntax:
//           FalsifySolution s = priv_falsify_solve(sys, problem, grid, specs, N);
//
// Inputs:
//           sys - the system
//           problem - the initial set and the input set
//           grid - the outputs at the grid times
//           specs - the windows and halfspaces
//           N - the number of input intervals
//
// Outputs:
//           s - the least robustness and the unknowns that attain it
//
// See also: priv_falsify_grid, linprog
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/falsifySingleOpt.m
// CORA: global/functions/helper/dynamics/falsify/setContainmentEncoding.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/global/linprog.h"
#include "cora/global/milinprog.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_contain_set.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"
#include "global/priv_milp_builder.h"
#include "specification/stl/private/priv_encode_milp.h"
#include "specification/stl/private/priv_trace.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using cora::detail::MilpBuilder;
using cora::detail::MilpTerms;

constexpr double kInf = std::numeric_limits<double>::infinity();


// The constraints ---------------------------------------------------------------------------------

/// The program of the initial set and the input set.
MilpBuilder aux_base(int64_t n, int64_t m, const FalsifyProblem &problem, int64_t vars, int64_t N) {
    MilpBuilder P;
    for (int64_t i = 0; i < vars; ++i) {
        P.add();
    }
    priv_contain_set(P, *problem.initial_set, priv_variable_point(0, int(n)));
    if (m > 0 && problem.input_set) {
        for (int64_t s = 0; s < N; ++s) {
            priv_contain_set(P, *problem.input_set, priv_variable_point(int(n + s * m), int(m)));
        }
    } else if (m > 0) {
        for (int64_t i = n; i < vars; ++i) {
            P.lb[size_t(i)] = P.ub[size_t(i)] = 0.0;
        }
    }
    return P;
}

/// The row a . (P z + c) as a map over the variables of one output.
std::vector<double> aux_along(const FalsifyOutput &o, const std::vector<double> &a, double &shift) {
    std::vector<double> coef(size_t(o.P.cols), 0.0);
    shift = 0;
    for (int64_t i = 0; i < o.P.rows; ++i) {
        shift += a[size_t(i)] * o.c[size_t(i)];
        for (int64_t j = 0; j < o.P.cols; ++j) {
            coef[size_t(j)] += a[size_t(i)] * o.P.at(i, j);
        }
    }
    return coef;
}


// The specifications ------------------------------------------------------------------------------

/// Solves one program, with its integers by branch and bound; the robustness and the point if it
/// has one.
bool aux_solve(const MilpBuilder &P, const std::vector<double> &cost, double &value,
               std::vector<double> &z) {
    MiLinProg program = P.program();
    program.lp.f = cost;
    program.lp.f.resize(std::size_t(program.lp.n), 0.0);
    if (program.intcon.empty()) {
        const LinProgResult r = linprog(program.lp, false);
        if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(program.lp.n)) {
            return false;
        }
        value = r.fval;
        z = r.x;
        return true;
    }
    // a limit leaves the best point found, which the simulation judges
    const MiLinProgResult r = milinprog(program, {.max_nodes = 10000, .max_time = P.max_time});
    if (r.x.empty() || !std::isfinite(r.fval)) {
        return false;
    }
    value = r.fval;
    z = r.x;
    return true;
}

/// An unsafe set at one output: min d with a_k y - d <= b_k.
bool aux_unsafe(const MilpBuilder &base, const FalsifyOutput &o, const FalsifySpec &spec, double &r,
                std::vector<double> &z) {
    MilpBuilder P = base;
    const int d = P.add();
    for (const FalsifyRow &row : spec.rows) {
        double shift = 0;
        const std::vector<double> coef = aux_along(o, row.a, shift);
        MilpTerms out;
        for (size_t j = 0; j < coef.size(); ++j) {
            if (coef[j] != 0.0) {
                out.emplace_back(int(j), coef[j]);
            }
        }
        out.emplace_back(d, -1.0);
        P.row(std::move(out), row.b - shift);
    }
    std::vector<double> cost(size_t(d) + 1, 0.0);
    cost[size_t(d)] = 1.0;
    return aux_solve(P, cost, r, z);
}

/// A safe set at one output: for each row, min of b_k - a_k y; the least over the rows.
void aux_safe(const MilpBuilder &base, const FalsifyOutput &o, const FalsifySpec &spec,
              FalsifySolution &best) {
    for (const FalsifyRow &row : spec.rows) {
        double shift = 0;
        std::vector<double> cost = aux_along(o, row.a, shift);
        for (double &c : cost) {
            c = -c;
        }
        double value = 0;
        std::vector<double> z;
        if (aux_solve(base, cost, value, z) && row.b - shift + value < best.robustness) {
            best = {row.b - shift + value, std::move(z), true};
        }
    }
}

/// A formula: its robustness on the outputs at the equal times, minimized by branch and bound.
void aux_formula(const MilpBuilder &base, const FalsifyProblem &p, const FalsifyGrid &grid,
                 const FalsifySpec &spec, FalsifySolution &best) {
    MilpBuilder P = base;
    const auto samples = std::size_t(priv_milp_samples(*spec.formula, grid.step));
    std::vector<std::vector<int>> states;
    for (const FalsifyOutput &o : grid.outputs) {
        const double k = double(states.size());
        if (states.size() == samples ||
            std::abs(o.t - p.t_start - k * grid.step) > numerics::kStepCount * grid.step) {
            continue;
        }
        // y = P z + c as new variables
        states.emplace_back();
        for (int64_t i = 0; i < o.P.rows; ++i) {
            const int y = P.add();
            MilpTerms row{{y, -1.0}};
            for (int64_t j = 0; j < o.P.cols; ++j) {
                if (o.P.at(i, j) != 0.0) {
                    row.emplace_back(int(j), o.P.at(i, j));
                }
            }
            P.equal(std::move(row), -o.c[std::size_t(i)]);
            states.back().push_back(y);
        }
    }
    if (states.size() < samples) {
        return;
    }
    const int r = priv_encode_milp(P, *spec.formula, grid.step, spec.big_m, states,
                                   priv_trace_names(*spec.formula));
    std::vector<double> cost(std::size_t(r) + 1, 0.0), z;
    cost[std::size_t(r)] = 1.0;
    double value = 0;
    if (aux_solve(P, cost, value, z) && value < best.robustness) {
        z.resize(std::size_t(grid.variables));
        best = {value, std::move(z), true};
    }
}

/// The least robustness over the specifications and the grid times in their windows.
FalsifySolution aux_least(const MilpBuilder &base, double eps, const FalsifyProblem &problem,
                          const FalsifyGrid &grid, const std::vector<FalsifySpec> &specs) {
    FalsifySolution best{kInf, {}, false};
    for (const FalsifySpec &spec : specs) {
        if (spec.formula) {
            aux_formula(base, problem, grid, spec, best);
            continue;
        }
        for (const FalsifyOutput &o : grid.outputs) {
            if (o.t < spec.t_lo - eps || o.t > spec.t_hi + eps) {
                continue;
            }
            // an unsafe set is one program, a safe set one per row
            double r = 0;
            std::vector<double> z;
            if (spec.unsafe && aux_unsafe(base, o, spec, r, z) && r < best.robustness) {
                best = {r, std::move(z), true};
            } else if (!spec.unsafe) {
                aux_safe(base, o, spec, best);
            }
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifySolution priv_falsify_least(const MilpBuilder &base, double eps,
                                   const FalsifyProblem &problem, const FalsifyGrid &grid,
                                   const std::vector<FalsifySpec> &specs) {
    // 1. one program per specification and time, a formula's over all times
    return aux_least(base, eps, problem, grid, specs);
}

FalsifySolution priv_falsify_solve(int64_t n, int64_t m, double eps, const FalsifyProblem &problem,
                                   const FalsifyGrid &grid, const std::vector<FalsifySpec> &specs,
                                   int64_t N) {
    // 1. the constraints of the initial state and the input deviations
    const MilpBuilder base = aux_base(n, m, problem, grid.variables, N);
    // 2. the least robustness over the specifications and the grid times in their windows
    return aux_least(base, eps, problem, grid, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
