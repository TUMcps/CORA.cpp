// priv_back_reach_point - the outer backward set at the end time with proven halfspaces
//
// The states that cannot avoid the target C x <= d after N steps satisfy C e^{A N dt} x <= d less
// what an input constant over each step takes off, plus what the disturbance gives back [1, Prop.
// 3]. The normals are products of C with a computed e^{A dt}; its proven distance to the exact one
// bounds their error, which the box of the set turns into offsets. All sums use directed rounding
// (global/directed_matrix.h). The disturbance is bounded by its values at the ends of a step and
// the bend between them, dt^2 |A|^2 e^{|A| dt} / 8 times its size.
//
// Syntax:
//           std::optional<BackReachRows> s = priv_back_reach_rows(data);
//           std::vector<double> d = priv_back_reach_offsets(s, rho);
//           std::optional<BackReachParts> p = priv_back_reach_parts(sys, problem, time_step);
//
// Inputs:
//           data - the system, the target and the sets
//           rho - the largest magnitude of a box that holds the set with the offsets d
//           sys - the canonical system
//           problem - the target, the input set, the disturbance set and t_final
//           time_step - the step size
//
// Outputs:
//           s - the halfspaces after the steps; empty if the matrices have no proven distance, or
//             |A| dt >= 256, or a number is not finite
//           d - the offsets with the error of the normals
//           p - the set and what proves it; empty if the halfspaces, a point of the set or its box
//             cannot be proven, as for an unbounded target
//
// See also: priv_reach_backward, priv_sampled_distance
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", IEEE Transactions on Automatic Control, 2026.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORALean: ContDynamics/LinearSys/Operations/BackReachRowsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/BackReachPointFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// A set B (c + G [-1, 1]) on the host: G has a column per generator, both row by row.
struct MappedSet {
    std::vector<double> B; ///< the matrix (n, m)
    std::vector<double> c; ///< the center (m)
    std::vector<double> G; ///< the generators (m, p)
};

/// What the halfspaces are computed from, n states and k halfspaces.
struct BackReachData {
    Tensor A, M, T;           ///< the system, a computed e^{A dt} and its integral, (n, n) each
    double time_step;         ///< the step size
    int64_t steps;            ///< the number of steps
    std::vector<double> C, d; ///< the target C x <= d, C row by row
    MappedSet U, W;           ///< the inputs and the disturbances in the state space
};

/// The halfspaces after some steps: the normals, the 1-norm of the error of each, the offsets.
struct BackReachRows {
    std::vector<double> normal, spread, offset;
};

/// The halfspaces after the steps; empty without a proof.
std::optional<BackReachRows> priv_back_reach_rows(const BackReachData &data);

/// The offsets plus the error of the normals over three times the magnitude rho of a box that holds
/// the set.
std::vector<double> priv_back_reach_offsets(const BackReachRows &s, double rho);

/// Whether the point z satisfies the halfspaces, rounded up.
bool priv_back_reach_holds(const BackReachRows &s, const std::vector<double> &z);

/// The set at -t_final and what proves it.
struct BackReachParts {
    BackReachData data;         ///< the system, the target and the sets
    BackReachRows rows;         ///< the halfspaces after the steps
    std::vector<double> z;      ///< a point that satisfies them; none: the set is empty
    sets::Interval Y;           ///< a box of the set, proven while linear programs are checked
    std::vector<double> offset; ///< the offsets of the set, whose normals are those of the rows
};

/// The outer backward set at the end time; empty without a proof.
std::optional<BackReachParts>
priv_back_reach_parts(const LinearSys &sys, const BackwardProblem &problem, double time_step);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
