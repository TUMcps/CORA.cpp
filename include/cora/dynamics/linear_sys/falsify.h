// falsify - an initial state and an input of a linear system that violate a specification
//
// The system x' = A x + B u, y = C x runs from a state of the initial set with the input
// u(t) = u_nom(t) + w(t), w in the input set on each of N equal intervals; the output at the grid
// points must satisfy the specifications. The outputs are affine in the initial state and the
// values of w, so the least robustness (normalized rows: a distance) is one linear program per
// grid point and row. N starts at 5 and doubles until the optimum has converged, a violation is
// found or max_time has passed; with n_const_inp the grid is solved once. A temporal-logic formula
// is one mixed-integer program over the equal grid points (robustness_encoding_milp, M = big_m).
// monte_carlo and koopman simulate runs instead.
// The sets may be an Interval, Zonotope, Polytope, ConZonotope or ZonoBundle (a specification's
// set also any other bounded set, by its vertices).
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
//           specs - the safe and unsafe sets, each active in a window of time (default: all), and
//             temporal-logic formulas, whose windows count from t_start
//           options - the algorithm:
//             algorithm - "single_opt" (default): the least value over the grid points of one
//               linear program per point; "multi_opt": every specification and point on its own,
//               each refined until it has converged; "monte_carlo": random runs; "koopman": the
//               programs of a surrogate model identified from runs
//             max_time - the seconds after which the grid is not refined; default: 600
//             n_const_inp - solve once with this many input intervals; optional, default: refine
//               (the random algorithms: 10)
//             big_m - the big-M constant of a formula's program; default: 1000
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
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// What is falsified: the initial set, the input set, the time horizon and the nominal input.
struct FalsifyProblem {
    /// The initial set R0, required.
    std::optional<sets::Set> initial_set = std::nullopt;
    /// The set U of the deviation w from the nominal input; none: {0}.
    std::optional<sets::Set> input_set = std::nullopt;
    /// The start of the horizon.
    double t_start = 0;
    /// The end of the horizon, after t_start.
    double t_final = 0;
    /// The nominal input: (m) constant, or one row per equal piece (K, m); none: zero.
    std::optional<Tensor> input = std::nullopt;
};

/// How the falsification runs.
struct FalsifyOptions {
    /// The algorithm: "single_opt", "multi_opt", "monte_carlo" or "koopman".
    std::string algorithm = "single_opt";
    /// The wall time after which the refinement of the grid stops (seconds).
    double max_time = 600;
    /// Solve once for this many input intervals; none: refine from 5.
    std::optional<int64_t> n_const_inp = std::nullopt;
    /// The step of the grid of a continuous-time nonlinear system, required there; else unread.
    std::optional<double> time_step = std::nullopt;
    /// The big-M constant of the mixed-integer programs of temporal-logic formulas: more than any
    /// two distances of the outputs to the predicates differ; below that no run is found.
    double big_m = 1000;
    /// How a HybridAutomaton enters the programs: "lin" (linearized along the locations of a run)
    /// or "mix_int" (dynamics_encoding_milp: jumps on the steps, locations chosen by the solver).
    std::string dynamics = "lin";
};

/// The violating run: the initial state, and the input of each piece of the merged grid of the
/// nominal and the variable input (its start time and value).
struct FalsifyRun {
    /// The initial state (n).
    Tensor x0;
    /// The input of each piece (P, m): the nominal input plus the deviation.
    Tensor u;
    /// The start time of each piece (P).
    Tensor tu;
};

/// The outcome: whether a violation was found, the least robustness (infinity if no grid point
/// is in a specification's window or every program is infeasible), the intervals N of the last
/// grid and the run.
struct FalsifyResult {
    /// Whether the simulated run is admissible and violates a specification.
    bool falsified = false;
    /// The least robustness of the simulated run at the grid points.
    double robustness = 0;
    /// The number of input intervals of the last solve.
    int64_t n_const_inp = 0;
    /// The run attaining the robustness.
    FalsifyRun run;
};

/// An initial state and an input that violate the specifications, if the programs find them.
FalsifyResult falsify(const LinearSys &sys, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
