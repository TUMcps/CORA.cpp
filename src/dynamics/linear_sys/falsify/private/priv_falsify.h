// priv_falsify - the grid and the linear programs of the falsification of a linear system
//
// The outputs of the system at the points of a time grid are affine in the initial state and the
// values of the piecewise constant input deviation (priv_falsify_grid); the initial set, the input
// set and the specifications give linear constraints and costs on them (priv_falsify_solve). The
// run of the solver is simulated and evaluated before it counts (priv_falsify_replay).
//
// Syntax:
//           FalsifyGrid grid = priv_falsify_grid(sys, problem, N, extra_times);
//           FalsifySolution s = priv_falsify_solve(sys, problem, grid, rows, N);
//           double robustness = priv_falsify_replay(sys, problem, run, specs, grid);
//
// See also: falsify.cpp
//
// References: none (the method is a linear program per grid point)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/falsify.m
// CORA: global/functions/helper/dynamics/falsify/falsifySingleOpt.m
// CORA: global/functions/helper/dynamics/falsify/setContainmentEncoding.m
// CORA: global/functions/helper/dynamics/falsify/preprocessFalsify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/specification/stl.h"
#include "dynamics/dynamics/private/priv_refuted_run.h"
#include "global/priv_milp_builder.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The Programs of One Grid ------------------------------------------------------------------------

/// A dense row-major matrix on the host.
struct FalsifyMat {
    int64_t rows = 0, cols = 0;
    std::vector<double> a;
    FalsifyMat() = default;
    FalsifyMat(int64_t r, int64_t c) : rows(r), cols(c), a(size_t(r * c), 0.0) {}
    double &at(int64_t i, int64_t j) { return a[size_t(i * cols + j)]; }
    double at(int64_t i, int64_t j) const { return a[size_t(i * cols + j)]; }
};

/// The output at one time: y = P z + c for the variables z = (x0, w_0, ..., w_{N-1}).
struct FalsifyOutput {
    double t = 0;
    FalsifyMat P;
    std::vector<double> c;
};

/// The outputs at the grid times (the grid of N equal intervals and the extra times, sorted).
struct FalsifyGrid {
    std::vector<FalsifyOutput> outputs;
    int64_t variables = 0;
    double step = 0; ///< the spacing of the equal times, on which formulas are sampled
};

/// A halfspace a y <= b on the output, normalized to |a| = 1, of the sets of a specification.
struct FalsifyRow {
    std::vector<double> a;
    double b = 0;
};

/// A specification as the window of time and the halfspaces of its set, or as a formula (which
/// has no rows and is sampled on the equal times from the start).
struct FalsifySpec {
    bool unsafe = false;
    double t_lo = 0, t_hi = 0;
    std::vector<FalsifyRow> rows;
    std::optional<specification::Stl> formula = std::nullopt;
    double big_m = 1000; ///< of the formula's mixed-integer program
    RefutedSet set = {}; ///< the halfspaces as given, for the proof
};

/// The least robustness of the programs and the variables that attain it.
struct FalsifySolution {
    double robustness = 0;
    std::vector<double> z;
    bool found = false;
};

/// The tolerance of times of the horizon: default_tol of the data type of the system, times its
/// length.
inline double priv_time_tol(const LinearSys &sys, const FalsifyProblem &p) {
    return default_tol(sys.A().dtype()) * (p.t_final - p.t_start);
}

/// The matrices of a step of length dt: x+ = Ad x + Bd u + cd.
struct FalsifyDiscrete {
    FalsifyMat Ad, Bd;
    std::vector<double> cd; ///< empty without an offset
};

/// The step of length dt with a constant input, from the exponential of [A B c; 0 0 0] dt.
FalsifyDiscrete priv_falsify_discretize(const LinearSys &sys, double dt);

/// The outputs of the system at the N + 1 equal grid points and the extra times.
FalsifyGrid priv_falsify_grid(const LinearSys &sys, const FalsifyProblem &problem, int64_t N,
                              const std::vector<double> &extra_times);

/// The least robustness of the run at the grid times in the windows of the specifications, by a
/// simulation of the run on its own; infinity if no time is in a window.
double priv_falsify_replay(const LinearSys &sys, const FalsifyProblem &problem,
                           const FalsifyRun &run, const std::vector<FalsifySpec> &specs,
                           const FalsifyGrid &grid);

/// The outputs of a run at some times, q entries per time.
struct FalsifySamples {
    std::vector<double> times, ys;
};

/// Those of the run at the grid times, by a simulation on its own.
FalsifySamples priv_falsify_samples(const LinearSys &sys, const FalsifyProblem &problem,
                                    const FalsifyRun &run, const FalsifyGrid &grid);

/// Whether a violation of a set that the samples show is proved by prove(t, k, set), k the number
/// of the time: the three clearest are tried. A run that violates formulas alone is not proved,
/// and accepted.
bool priv_falsify_proved(
    const std::vector<FalsifySpec> &specs, double eps, const FalsifySamples &samples,
    const std::function<bool(double t, std::size_t k, const RefutedSet &)> &prove);

/// Whether a violation by the run of the linear system is proved.
bool priv_falsify_proved(const LinearSys &sys, const FalsifyProblem &problem, const FalsifyRun &run,
                         const std::vector<FalsifySpec> &specs, const FalsifyGrid &grid);

/// The least robustness over the specifications on the outputs of the grid, under the constraints
/// and integers of base.
FalsifySolution priv_falsify_least(const cora::detail::MilpBuilder &base, double eps,
                                   const FalsifyProblem &problem, const FalsifyGrid &grid,
                                   const std::vector<FalsifySpec> &specs);

/// The least robustness over the specifications at the grid times of their windows.
FalsifySolution priv_falsify_solve(int64_t n, int64_t m, double eps, const FalsifyProblem &problem,
                                   const FalsifyGrid &grid, const std::vector<FalsifySpec> &specs,
                                   int64_t N);


// The Specifications and Runs ---------------------------------------------------------------------

/// The least robustness of the formulas on the samples of the run at the times t_start + k step,
/// ys one output (q entries) per time; infinity without formulas or if a run stops early.
double priv_falsify_formulas(const std::vector<FalsifySpec> &specs, double t_start, double step,
                             const std::vector<double> &times, const std::vector<double> &ys);

/// Raises unless the specification fits q outputs.
void priv_falsify_check_dim(const FalsifySpec &spec, int64_t q);

/// The halfspaces and window of a specification (a safe or unsafe set of a supported class), or
/// its formula.
FalsifySpec priv_falsify_spec(const specification::Specification &spec, double t_start,
                              double t_final);

/// Whether the sequence of optima has stopped improving (its estimated limits stop falling).
bool priv_check_convergence(const std::vector<double> &y);

/// The run of the solution: the initial state and the input pieces.
FalsifyRun priv_falsify_run(const LinearSys &sys, const FalsifyProblem &problem,
                            const std::vector<double> &z, int64_t N);

/// The robustness of the output y: the largest a y - b over the rows of an unsafe set, the least
/// b - a y over those of a safe set; the least over the specifications active at the time t,
/// infinity if none is.
double priv_falsify_robustness(const std::vector<FalsifySpec> &specs, double t, double eps,
                               const std::vector<double> &y);

/// What a system contributes to a falsification: its sizes, the run of the unknowns z of N input
/// intervals and the least robustness of the simulation of a run.
struct FalsifyModel {
    int64_t n = 0, m = 0;
    std::function<FalsifyRun(const std::vector<double> &z, int64_t N)> run;
    std::function<double(const FalsifyRun &run)> replay;
    /// Whether a violation by the run is proved; read while results are checked. None: not proved.
    std::function<bool(const FalsifyRun &run)> proved = nullptr;
};

/// The run that the programs of one grid suggest, and what its simulation shows.
struct FalsifyCandidate {
    bool found = false;    ///< whether a program has a solution
    bool violates = false; ///< whether the run is admissible and violates a specification
    double robustness = std::numeric_limits<double>::infinity(); ///< least, by simulation
    FalsifyRun run; ///< the initial state and the input
};

/// The candidate of the unknowns z: its run, simulated; one that violates is kept only if it, or
/// one moved slightly into the sets, has its initial state and inputs in them exactly.
FalsifyCandidate priv_falsify_candidate(const FalsifyModel &model, const FalsifyProblem &problem,
                                        const std::vector<double> &z, int64_t N);

/// The result of the grids of 5, 10, 20, ... input intervals (at most max_N, or the one given),
/// solved by solve_grid until a violation is found, the optimum has converged or the time is up.
FalsifyResult priv_falsify_refine(const std::function<FalsifyCandidate(int64_t N)> &solve_grid,
                                  const FalsifyOptions &options, int64_t max_N);


// The Algorithms ----------------------------------------------------------------------------------

/// What multi_opt needs of a system: its sizes, the outputs at the grid times of N intervals,
/// linearized about the unknowns z_bar of M intervals (empty: the centres), and the candidate of z.
struct FalsifyPrograms {
    int64_t n = 0, m = 0;
    bool linear = true; ///< whether the outputs are affine in z, so that no linearization moves
    int64_t max_N = 0;  ///< the most intervals
    double eps = 0;     ///< the tolerance of the times
    std::function<FalsifyGrid(int64_t N, const std::vector<double> &z_bar, int64_t M)> grid;
    std::function<FalsifyCandidate(const std::vector<double> &z, int64_t N)> candidate;
};

/// The falsification "multi_opt": one program per specification and grid time, each until its own
/// optimum has converged.
FalsifyResult priv_falsify_multi(const FalsifyPrograms &programs, const FalsifyProblem &problem,
                                 const std::vector<FalsifySpec> &specs,
                                 const FalsifyOptions &options);

/// What the random algorithms need of a system: its sizes, the run of the unknowns z of N input
/// intervals and the simulation of a run, whose states x are the outputs.
struct FalsifyBlackBox {
    int64_t n = 0, m = 0;
    std::function<FalsifyRun(const std::vector<double> &z, int64_t N)> run;
    std::function<Trajectory(const FalsifyRun &run)> trace;
};

/// The falsification "monte_carlo" (random runs) or "koopman" (the programs of a surrogate model
/// identified from the runs).
FalsifyResult priv_falsify_random(const FalsifyBlackBox &box, const FalsifyProblem &problem,
                                  const std::vector<specification::Specification> &specs,
                                  const FalsifyOptions &options);

/// Whether the algorithm is one of the random ones.
inline bool priv_falsify_is_random(const FalsifyOptions &o) {
    return o.algorithm == "monte_carlo" || o.algorithm == "koopman";
}

/// monte_carlo or koopman of a linear system, discretized exactly on at least 100 steps.
FalsifyResult priv_falsify_linear_random(const LinearSys &sys, const FalsifyProblem &problem,
                                         const std::vector<specification::Specification> &specs,
                                         const FalsifyOptions &options);

/// Raises if the algorithm is unknown.
void priv_falsify_check_algorithm(const FalsifyOptions &options);

/// The number of equal pieces of the nominal input (1 if it is constant or none).
int64_t priv_falsify_nominal_pieces(const FalsifyProblem &problem);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
