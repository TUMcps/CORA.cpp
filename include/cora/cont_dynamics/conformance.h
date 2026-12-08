// conformance - the problems and results of reachset conformance and the general output model
//
// The discrete-time systems share them: LinearSysDT, NonlinearSysDT, LinearARX and NonlinearARX
// take a ReachProblem, return the GeneralOutputModel (the general output (GO) model: the outputs
// of a run as a function of its initial state and its inputs) of a run, and conform and isconform
// return a ConformResult and a ConformCheck.
//
// Syntax:
//           ReachProblem<> P{.initial_set = R0, .input_set = U};
//
// See also: cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the structs of CORA's params, p_GO and the results of conform.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {
// Problems and Results ----------------------------------------------------------------------------

/// The general output model of K time points: the maps from the initial state x(0) (n states) and
/// the inputs u(j) (m) to the states x(k + 1) and the outputs y(k) (p), k = 0, ..., K - 1, and the
/// nominal run of M initial states. An ARX model has its window of p outputs as the state.
struct GeneralOutputModel {
    /// The map from x(0) to x(k + 1) for each time point k, A^(k+1) for a linear system (K, n, n).
    Tensor A;
    /// The map from u(j) to x(k + 1), zero for j > k (K, K, n, m).
    Tensor B;
    /// The map from x(0) to the output y(k) (K, p, n).
    Tensor C;
    /// The map from u(j) to the output y(k) (K, K, p, m).
    Tensor D;
    /// The states x(0), ..., x(K) of the nominal run (M, K + 1, n), if the initial state was given.
    std::optional<Tensor> x = std::nullopt;
    /// The outputs y(0), ..., y(K - 1) of the nominal run (M, K, p), if the initial state was
    /// given.
    std::optional<Tensor> y = std::nullopt;
    /// The map from the linearization error l(j) to the window of a nonlinear ARX model at k (K, K,
    /// n, q); none for a linear model.
    std::optional<Tensor> F = std::nullopt;
    /// The map from the linearization error l(j) to the output y(k) of a nonlinear ARX model (K, K,
    /// p, q); none for a linear model.
    std::optional<Tensor> E = std::nullopt;
};

/// What conform returns: the conformant sets, the cost (with the gradient of the optimal value on
/// torch), the scaling factors, the deviations y - y_nom (M, S, K, p) of the new centers, whether
/// a solution exists, and the outliers.
struct ConformResult {
    /// The conformant sets, as the problem that reach takes.
    ReachProblem<> sets;
    /// The cost of the solution.
    Tensor cost;
    /// The scaling factors of the sets.
    Tensor scaling;
    /// The deviations y - y_nom (M, S, K, p) of the new centers.
    Tensor deviations;
    /// Whether a solution exists.
    bool feasible = false;
    std::vector<int64_t> outliers = {}; ///< the test cases left outside (num_outliers)
};

/// What isconform returns: whether every measurement lies in its reachable output set, the
/// deviations (M, S, K, p) and the flags (M, S, K), 1 inside (NaN measurements count as inside).
struct ConformCheck {
    /// Whether the system conforms.
    bool conform = false;
    /// The deviations of the test cases from the reachable sets.
    Tensor deviations;
    /// Whether each test case lies inside the reachable sets.
    Tensor inside;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
