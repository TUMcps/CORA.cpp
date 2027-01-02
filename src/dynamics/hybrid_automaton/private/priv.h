// priv - the private functions of hybrid_automaton: flows, regions and the steps of identify
//
// Not for callers of the class: simulate, best_initial_location and identify use them.
//
// Syntax:
//           Tensor x1 = priv_flow_step(loc, x, u, tau);
//           bool in = priv_region_contains(loc.invariant(), x, tol);
//
// See also: hybrid_automaton.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of hybrid_automaton.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/stl.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {
class SoundHybridReach;
class SoundPolyReach;


// The Flow and the Regions ------------------------------------------------------------------------

/// The state after the time tau of the flow of loc from x (n) under the constant input u (m): exact
/// for a linear flow (the exponential of [A, B u + c; 0, 0] tau), one Runge-Kutta-4 step for a
/// nonlinear one.
Tensor priv_flow_step(const Location &loc, const Tensor &x, const std::optional<Tensor> &u,
                      double tau);

/// Whether the region holds the point x (n), each inequality up to tol (relative to its bound)
/// and each equality up to tol as well; a level set is refused (op names the operation).
bool priv_region_contains(const Region &R, const Tensor &x, double tol);


// The Queue of Reach and the Runs of Simulate ----------------------------------------------------

/// The location of an index: of an automaton, or built when first asked (a parallel automaton).
using LocationAt = std::function<const Location &(int64_t)>;

/// The reachable sets from the initial set of the problem: a queue of the sets that enter a
/// location, each analysed in it (or jumped on at once by an instant transition); by the proven
/// visits of `sound`, if given.
HybridReachSet priv_reach_queue(const LocationAt &at, const HybridReachProblem &problem,
                                const alg::HybridStandard &a,
                                const std::vector<HybridSpecification> &specs,
                                SoundHybridReach *sound = nullptr, SoundPolyReach *poly = nullptr);

/// The runs of simulate from the start states X0 (M, n) in the locations starts, as a trajectory
/// with the location of every point; the problem is checked.
Trajectory priv_simulate_runs(const LocationAt &at, const Tensor &X0,
                              const std::vector<int64_t> &starts,
                              const HybridSimulationProblem &problem);

/// The problem of simulate from num_samples random points of X0, each run with a constant random
/// input of U (none: no input), from t_start to t_final at the multiples of time_step.
HybridSimulationProblem priv_random_problem(const sets::ContSet &X0,
                                            const std::optional<sets::Zonotope> &U,
                                            int64_t num_samples, Rng &rng, double t_start,
                                            double t_final, double time_step);


// The Steps of Identify ---------------------------------------------------------------------------

/// The data of hybrid identification: R runs of K points, states x (R, K, n), inputs u (R, K, m),
/// the valid points of every run, the sampling time, the jumps (R, K - 1) and the derivatives
/// dx (R, K, n) between jumps (NaN where none).
struct HybridData {
    Tensor x, u, dx;
    std::vector<int64_t> length;
    std::vector<char> jump;
    int64_t R = 0, K = 0, n = 0, m = 0;
    double time_step = 0;
};

/// The data of the trajectories: the runs of every sample, the jumps of steps longer than
/// jump_factor times the median step (in units of the spread of each state).
HybridData priv_hybrid_data(const Trajectory &trajectories, double jump_factor);

/// The affine models [A c B] (C, n, n + 1 + m) of the clusters and the label of every point (R K;
/// -1 where a point has no derivative), with the error of the runs simulated by them.
struct HybridClusters {
    Tensor models;
    std::vector<int64_t> labels;
    double error = 0;
};

/// The clustering of the points by their local affine models (k-means, then k-plane), the number
/// of clusters the least one whose error the next does not improve by more than `threshold`.
HybridClusters priv_hybrid_clusters(const HybridData &d, const alg::HybridIdentify &alg);

/// The labels (R K) of the clusters with the points without one given that of the nearest of their
/// run.
std::vector<int64_t> priv_filled_labels(const HybridData &d, const std::vector<int64_t> &labels);

/// The automaton of a decision tree of hyperplanes over the clustered points
/// (priv_identify_tree.cpp).
HybridAutomaton priv_hybrid_tree_automaton(const HybridData &d, const HybridClusters &c,
                                           const alg::HybridIdentify &alg);

/// The automaton of the clusters: one location per cluster with its affine flow; an exit surface
/// (a hyperplane) per observed switch or jump between two locations, which bounds the invariant of
/// the source and is the guard; the reset the identity, or for a jump the affine map fit to it.
HybridAutomaton priv_hybrid_automaton(const HybridData &d, const HybridClusters &c);

/// Whether the formula holds on the branches of a reach, by the model checking `method`; false if
/// a branch stopped early, as the runs beyond it are unknown.
bool priv_verify_branches(const HybridReachSet &R, const specification::Stl &spec,
                          const std::string &method);

/// priv_verify_branches of the reach by alg, and while it does not show the formula, of the reach
/// with half the time steps, at most `refinements` times; not if a flow names its own step size.
bool priv_verify_refined(const std::function<HybridReachSet(const alg::HybridReach &alg)> &reach,
                         const specification::Stl &spec, alg::HybridReach alg,
                         const std::string &method, int64_t refinements);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
