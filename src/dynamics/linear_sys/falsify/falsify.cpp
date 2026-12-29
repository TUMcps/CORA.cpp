// falsify - an initial state and an input of a linear system that violate a specification
//
// The system x' = A x + B u + c, y = C x + D u + k runs from a state of the initial set with the
// input u(t) = u_nom(t) + w(t), w in the input set on each of N equal intervals of the horizon; the
// output at the grid points must satisfy the specifications. The outputs are affine in the state
// and the N values of w, so the least robustness of an unsafe set (the largest value of a y - b
// over its rows, negative inside) or a safe set (the least b - a y over its rows, negative outside)
// is one linear program per grid point (and row): the least value is the optimum. N starts at 5 and
// doubles until the optimum has converged, a violation is found, or max_time seconds have passed;
// with n_const_inp the grid is solved once. The programs only suggest a run: a violation is one
// that its own simulation confirms, with the initial state and the inputs in their sets without a
// tolerance (a program's point is moved inside first). Rows are normalized: a robustness is a
// distance. The sets may be an Interval, Zonotope, Polytope, ConZonotope or ZonoBundle (a
// specification's set also any bounded set, by its vertices). With E or F it is not supported.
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

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"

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
    // the sets, the horizon and the options, then the sizes
    if (!p.initial_set) {
        CORA_FAIL(Error::wrong_value, "the problem needs an initial set");
    }
    if (!(p.t_final > p.t_start) || !std::isfinite(p.t_final)) {
        CORA_FAIL(Error::wrong_value, "t_final must be finite and after t_start");
    }
    // the algorithm, then the sizes of the sets and the input
    priv_falsify_check_algorithm(o);
    if (o.time_step) {
        CORA_FAIL(Error::not_supported,
                  "time_step is not read: the grid of a linear system follows its intervals");
    }
    if (!(o.max_time >= 0) || (o.n_const_inp && *o.n_const_inp < 1)) {
        CORA_FAIL(Error::wrong_value, "max_time must be >= 0 and n_const_inp >= 1");
    }
    if (o.dynamics != "lin") {
        CORA_FAIL(Error::not_supported,
                  "dynamics '" + o.dynamics + "' is the choice of a HybridAutomaton; use 'lin'");
    }
    if (!(o.big_m > 0 && std::isfinite(o.big_m))) {
        CORA_FAIL(Error::wrong_value, std::string("big_m must be positive and finite"));
    }
    // a disturbance and a noise have no set here
    if (!priv_zero_term(sys.E()) || !priv_zero_term(sys.F())) {
        CORA_FAIL(Error::not_supported,
                  "falsify has no set of a disturbance or a noise; make them inputs, with the "
                  "matrices [B E] and [D F]");
    }
    if ((*p.initial_set)->dim() != sys.dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the initial set must have " + std::to_string(sys.dim()) + " dimensions");
    }
    const int64_t m = sys.input_dim();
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
    if (priv_falsify_is_random(o)) {
        return; // the random algorithms also take temporal-logic specifications
    }
    const int64_t q = sys.output_dim();
    for (const Specification &s : specs) {
        priv_falsify_check_dim(priv_falsify_spec(s, p.t_start, p.t_final), q);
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


/// The candidate of the grid of N input intervals: one solve, then the simulation of its run.
FalsifyCandidate aux_solve_grid(const LinearSys &sys, const FalsifyProblem &p,
                                const std::vector<FalsifySpec> &specs, int64_t N) {
    // 1. the programs suggest the unknowns
    const int64_t n = sys.dim(), m = sys.input_dim();
    const FalsifyGrid grid = priv_falsify_grid(sys, p, N, aux_extra_times(sys, p, specs, N));
    const FalsifySolution s = priv_falsify_solve(n, m, priv_time_tol(sys, p), p, grid, specs, N);
    if (!s.found) {
        return {};
    }
    // 2. the run, simulated and evaluated without them
    const FalsifyModel model{
        n, m,
        [&](const std::vector<double> &z, int64_t M) { return priv_falsify_run(sys, p, z, M); },
        [&](const FalsifyRun &run) { return priv_falsify_replay(sys, p, run, specs, grid); },
        [&](const FalsifyRun &run) { return priv_falsify_proved(sys, p, run, specs, grid); }};
    return priv_falsify_candidate(model, p, s.z, N);
}

/// The halfspaces and windows of the specifications.
std::vector<FalsifySpec> aux_specs(const std::vector<Specification> &specs, const FalsifyProblem &p,
                                   double big_m) {
    std::vector<FalsifySpec> out;
    out.reserve(specs.size());
    for (const Specification &s : specs) {
        out.push_back(priv_falsify_spec(s, p.t_start, p.t_final));
        out.back().big_m = big_m;
    }
    return out;
}

/// multi_opt: the programs of the grids, one per specification and time.
FalsifyResult aux_multi(const LinearSys &sys, const FalsifyProblem &p,
                        const std::vector<FalsifySpec> &specs, const FalsifyOptions &o) {
    const int64_t n = sys.dim(), m = sys.input_dim();
    // the outputs of a linear system need no linearization point
    const auto grid = [&](int64_t N, const std::vector<double> &, int64_t) {
        return priv_falsify_grid(sys, p, N, aux_extra_times(sys, p, specs, N));
    };
    const auto candidate = [&](const std::vector<double> &z, int64_t N) {
        const FalsifyGrid g = grid(N, z, N);
        const FalsifyModel model{
            n, m,
            [&](const std::vector<double> &v, int64_t M) { return priv_falsify_run(sys, p, v, M); },
            [&](const FalsifyRun &run) { return priv_falsify_replay(sys, p, run, specs, g); },
            [&](const FalsifyRun &run) { return priv_falsify_proved(sys, p, run, specs, g); }};
        return priv_falsify_candidate(model, p, z, N);
    };
    const FalsifyPrograms programs{
        n, m, true, std::numeric_limits<int64_t>::max(), priv_time_tol(sys, p), grid, candidate};
    return priv_falsify_multi(programs, p, specs, o);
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

    // 1. the random algorithms simulate the system
    if (priv_falsify_is_random(options)) {
        return priv_falsify_linear_random(sys, problem, specs, options);
    }
    // 2. the halfspaces and windows of the specifications
    const std::vector<FalsifySpec> sets = aux_specs(specs, problem, options.big_m);
    // 3. multi_opt solves every specification and time on its own
    if (options.algorithm == "multi_opt") {
        return aux_multi(sys, problem, sets, options);
    }
    // 4. the grids of input intervals, refined until the optimum has converged
    return priv_falsify_refine(
        [&](int64_t N) {
            return aux_solve_grid(sys, problem, sets,
                                  options.n_const_inp ? *options.n_const_inp : N);
        },
        options, std::numeric_limits<int64_t>::max());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
