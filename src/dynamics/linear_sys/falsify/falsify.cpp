// falsify - an initial state and an input of a linear system that violate a specification
//
// The system x' = A x + B u, y = C x runs from a state of the initial set with the input
// u(t) = u_nom(t) + w(t), w in the input set on each of N equal intervals of the horizon; the
// output at the grid points must satisfy the specifications. The outputs are affine in the
// initial state and the N values of w, so the least robustness of an unsafe set (the largest
// value of a y - b over its rows, negative inside) or a safe set (the least b - a y over its
// rows, negative outside) is one linear program per grid point (and row): the least value is
// the optimum. N starts at 5 and doubles until the optimum has converged, a violation is found,
// or max_time seconds have passed; with n_const_inp the grid is solved once. Rows are
// normalized, so a robustness is a distance. The sets may be an Interval, Zonotope, Polytope,
// ConZonotope or ZonoBundle (a specification's set also any other bounded set, by its vertices).
// Raises Error::wrong_value, Error::not_supported or Error::dimension_mismatch for wrong input.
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
//           r - whether a violation was found, the least robustness at the grid points, the
//             intervals of the last grid, and the initial state and input that attain it
//
// See also: linear_sys.h, specification.h
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// One solve on the grid of N input intervals.
FalsifySolution aux_solve_grid(const LinearSys &sys, const FalsifyProblem &p,
                               const std::vector<FalsifySpec> &specs, int64_t N) {
    const FalsifyGrid grid = priv_falsify_grid(sys, p, N, aux_extra_times(sys, p, specs, N));
    return priv_falsify_solve(sys, p, grid, specs, N);
}

/// The solution of the finest grid and the number of its input intervals.
struct Refined {
    FalsifySolution solution;
    int64_t intervals = 0;
};

/// The grids of 5, 10, 20, ... input intervals (or the one given) until a violation is found, the
/// optimum has converged, or the time is up.
Refined aux_refine(const LinearSys &sys, const FalsifyProblem &p,
                   const std::vector<FalsifySpec> &specs, const FalsifyOptions &o) {
    Refined out{{std::numeric_limits<double>::infinity(), {}, false}, o.n_const_inp.value_or(5)};
    std::vector<double> optima;
    double spent = 0;
    while (true) {
        // 1. the optimum on this grid
        const auto start = std::chrono::steady_clock::now();
        out.solution = aux_solve_grid(sys, p, specs, out.intervals);
        optima.push_back(out.solution.robustness);
        // 2. a violation, no program, a single grid, or the optimum converged ends it
        if (!out.solution.found || out.solution.robustness < 0 || o.n_const_inp ||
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
    // 3. the result: the least robustness and the run that attains it
    const FalsifySolution &best = found.solution;
    return {best.found && best.robustness < 0, best.robustness, found.intervals,
            best.found ? priv_falsify_run(sys, problem, best.z, found.intervals) : FalsifyRun{}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
