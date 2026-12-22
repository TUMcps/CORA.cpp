// falsify - an initial state and an input of a linear system that violate a specification
//
// The system x' = A x + B u, y = C x runs from a state of the initial set with the input
// u(t) = u_nom(t) + w(t), w in the input set on each of N equal intervals of the horizon; the
// output at the grid points must satisfy the specifications. The outputs are affine in the
// initial state and the N values of w, so the least robustness of an unsafe set (the largest
// value of a y - b over its rows, negative inside) or a safe set (the least b - a y over its
// rows, negative outside) is one linear program per grid point (and row): the least value is
// the optimum. N starts at 5 and doubles until the optimum has converged, a violation is found,
// or max_time seconds have passed; with n_const_inp the grid is solved once. The programs only
// suggest a run: a violation is one that its own simulation confirms, with the initial state and
// the inputs in their sets up to the tolerance of the solver. Rows are normalized, so a
// robustness is a distance. The sets may be an Interval, Zonotope, Polytope, ConZonotope or
// ZonoBundle (a specification's set also any other bounded set, by its vertices).
//
// Syntax:
//           FalsifyResult r = falsify(sys, problem, specs);
//           FalsifyResult r = falsify(sys, problem, specs, options);
//
// Inputs:
//           sys - a linear system
//           problem - the sets, the horizon and the nominal input:
//             initial_set - the set of the initial states, required
//             input_set - the set of the deviation w of the input; optional, default: {0}
//             t_start - the start of the horizon; default: 0
//             t_final - the end of the horizon, after t_start
//             input - the nominal input, a vector (m) or one row per equal piece (K, m);
//               optional, default: zero
//           specs - the safe and unsafe sets, each active in a window of time (default: all)
//           options - the algorithm:
//             algorithm - "single_opt" (default): one linear program per grid point
//             max_time - the seconds after which the grid is not refined; default: 600
//             n_const_inp - solve once with this many input intervals; optional, default: refine
//
// Outputs:
//           r - whether a violation was found, the run (initial state and input) of the least
//             robustness, its robustness at the grid points, and the intervals of the last grid
//
// See also: linear_sys.h, specification.h
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/mask.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The checks --------------------------------------------------------------------------------------

/// Raises if the problem or the options do not fit the system.
void aux_check_problem(const LinearSys &sys, const FalsifyProblem &p, const FalsifyOptions &o) {
    if (!p.initial_set) {
        CORA_FAIL(Error::wrong_value, "the problem needs an initial set");
    }
    if (!(p.t_final > p.t_start) || !std::isfinite(p.t_final)) {
        CORA_FAIL(Error::wrong_value, "t_final must be finite and after t_start");
    }
    if (o.algorithm != "single_opt") {
        CORA_FAIL(Error::not_supported,
                  "the algorithm '" + o.algorithm + "' is not supported; only 'single_opt'");
    }
    if (!(o.max_time >= 0) || (o.n_const_inp && *o.n_const_inp < 1)) {
        CORA_FAIL(Error::wrong_value, "max_time must be >= 0 and n_const_inp >= 1");
    }
    if ((*p.initial_set)->dim() != sys.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the initial set must have " + std::to_string(sys.dim()) + " dimensions");
    }
    const int64_t m = sys.B() ? sys.B()->shape()[1] : 0;
    if (p.input_set && m > 0 && (*p.input_set)->dim() != m) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input set must have " + std::to_string(m) + " dimensions");
    }
    if (p.input && m > 0 && p.input->shape().back() != m) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the nominal input must have " + std::to_string(m) + " columns");
    }
}

/// Raises if the specifications are not safe or unsafe sets of the dimension of the output.
void aux_check_inputs(const LinearSys &sys, const FalsifyProblem &p,
                      const std::vector<Specification> &specs, const FalsifyOptions &o) {
    aux_check_problem(sys, p, o);
    const int64_t q = sys.C() ? sys.C()->shape()[0] : sys.dim();
    for (const Specification &s : specs) {
        if (int64_t(priv_falsify_spec(s, p.t_start, p.t_final).rows.front().a.size()) != q) {
            CORA_FAIL(Error::dimension_mismatch, "a specification must have " + std::to_string(q) +
                                                     " dimensions, the output's");
        }
    }
}


// The grids ---------------------------------------------------------------------------------------

/// The centres of the windows that no point of the N + 1 equal grid points lies in.
std::vector<double> aux_extra_times(const LinearSys &sys, const FalsifyProblem &p,
                                    const std::vector<FalsifySpec> &specs, int64_t N) {
    const double T = p.t_final - p.t_start, eps = priv_time_tol(sys, p);
    std::vector<double> extra;
    for (const FalsifySpec &s : specs) {
        bool inside = false;
        for (int64_t i = 0; i <= N; ++i) {
            const double t = p.t_start + T * double(i) / double(N);
            inside = inside || (t >= s.t_lo - eps && t <= s.t_hi + eps);
        }
        const double centre = 0.5 * (s.t_lo + s.t_hi);
        if (!inside && centre >= p.t_start && centre <= p.t_final) {
            extra.push_back(centre);
        }
    }
    return extra;
}

/// The run that the programs of one grid suggest, and what its simulation shows.
struct Candidate {
    /// Whether a program has a solution.
    bool found = false;
    /// Whether the run is admissible and violates a specification.
    bool violates = false;
    /// The least robustness of the simulated run at the grid points.
    double robustness = std::numeric_limits<double>::infinity();
    /// The initial state and the input.
    FalsifyRun run;
};

/// Whether the initial state and the deviations of the input in z lie in their sets, up to the
/// tolerance to which the solver meets a constraint.
CORA_FROM_NUMBERS bool aux_admissible(const LinearSys &sys, const FalsifyProblem &p,
                                      const std::vector<double> &z, int64_t N) {
    const int64_t n = sys.dim(), m = sys.B() ? sys.B()->shape()[1] : 0;
    const auto part = [&](int64_t first, int64_t rows, int64_t cols) {
        return Tensor::from_data(
            std::vector<double>(z.begin() + first, z.begin() + first + rows * cols),
            Shape{rows, cols});
    };
    const double tol = numerics::kSimplexFeasible;
    if (!(*p.initial_set)->contains(part(0, 1, n), "exact", tol).all()) {
        return false;
    }
    return m == 0 || !p.input_set || (*p.input_set)->contains(part(n, N, m), "exact", tol).all();
}

/// The candidate of the grid of N input intervals: one solve, then the simulation of its run.
Candidate aux_solve_grid(const LinearSys &sys, const FalsifyProblem &p,
                         const std::vector<FalsifySpec> &specs, int64_t N) {
    // 1. the programs suggest the unknowns
    const FalsifyGrid grid = priv_falsify_grid(sys, p, N, aux_extra_times(sys, p, specs, N));
    const FalsifySolution s = priv_falsify_solve(sys, p, grid, specs, N);
    Candidate out;
    if (!s.found) {
        return out;
    }
    // 2. the run, simulated and evaluated without them
    out.found = true;
    out.run = priv_falsify_run(sys, p, s.z, N);
    out.robustness = priv_falsify_replay(sys, p, out.run, specs, grid);
    out.violates = out.robustness < 0 && aux_admissible(sys, p, s.z, N);
    return out;
}

/// The candidate of the finest grid and the number of its input intervals.
struct Refined {
    Candidate best;
    int64_t intervals = 0;
};

/// The grids of 5, 10, 20, ... input intervals (or the one given) until a violation is found, the
/// optimum has converged, or the time is up.
Refined aux_refine(const LinearSys &sys, const FalsifyProblem &p,
                   const std::vector<FalsifySpec> &specs, const FalsifyOptions &o) {
    Refined out{{}, o.n_const_inp.value_or(5)};
    std::vector<double> optima;
    double spent = 0;
    while (true) {
        // 1. the optimum on this grid
        const auto start = std::chrono::steady_clock::now();
        out.best = aux_solve_grid(sys, p, specs, out.intervals);
        optima.push_back(out.best.robustness);
        // 2. a violation, no program, a single grid, or the optimum converged ends it
        if (!out.best.found || out.best.violates || o.n_const_inp ||
            priv_check_convergence(optima)) {
            return out;
        }
        // 3. the time is up, or the grid doubles
        spent += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (spent > o.max_time) {
            return out;
        }
        out.intervals *= 2;
    }
}

/// The halfspaces and windows of the specifications.
std::vector<FalsifySpec> aux_specs(const std::vector<Specification> &specs,
                                   const FalsifyProblem &p) {
    std::vector<FalsifySpec> out;
    out.reserve(specs.size());
    for (const Specification &s : specs) {
        out.push_back(priv_falsify_spec(s, p.t_start, p.t_final));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyResult falsify(const LinearSys &sys, const FalsifyProblem &problem,
                      const std::vector<Specification> &specs, const FalsifyOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sys, problem, specs, options);
    }

    // 1. the halfspaces and windows of the specifications
    const std::vector<FalsifySpec> sets = aux_specs(specs, problem);
    // 2. the grids of input intervals, refined until the optimum has converged
    const Refined found = aux_refine(sys, problem, sets, options);
    // 3. the result: the run of the last grid with what its simulation shows
    return {found.best.violates, found.best.robustness, found.intervals, found.best.run};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
