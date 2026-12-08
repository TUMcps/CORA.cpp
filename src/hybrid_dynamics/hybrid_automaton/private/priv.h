// priv - the private functions of hybrid_automaton: flows, regions and the steps of identify
//
// Not for callers of the class: simulate, best_initial_location and identify use them.
//
// Syntax:
//           Tensor x1 = priv_flow_step(loc, x, u, tau);
//           bool in = priv_region_contains(loc.invariant(), x, tol, "simulate");
//
// See also: hybrid_automaton.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of the private functions of hybrid_automaton.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/hybrid_identify.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/hybrid_dynamics/location/location.h"
#include "cora/hybrid_dynamics/region.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {
// The Flow and the Regions ------------------------------------------------------------------------

/// The state after the time tau of the flow of loc from x (n) under the constant input u (m): exact
/// for a linear flow (the exponential of [A, B u + c; 0, 0] tau), one Runge-Kutta-4 step for a
/// nonlinear one.
Tensor priv_flow_step(const Location &loc, const Tensor &x, const std::optional<Tensor> &u,
                      double tau);

/// Whether the region holds the point x (n), each inequality up to tol (relative to its bound)
/// and each equality up to tol as well; a level set is refused (op names the operation).
bool priv_region_contains(const Region &R, const Tensor &x, double tol, const char *op);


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

/// The automaton of the clusters: one location per cluster with its affine flow; an exit surface
/// (a hyperplane) per observed switch or jump between two locations, which bounds the invariant of
/// the source and is the guard; the reset the identity, or for a jump the affine map fit to it.
HybridAutomaton priv_hybrid_automaton(const HybridData &d, const HybridClusters &c);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
