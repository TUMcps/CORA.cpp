// conformance - the problems and the results of reachset conformance and of the GO model
//
// The discrete-time systems share them: LinearSysDT, NonlinearSysDT, LinearARX and NonlinearARX
// take a ReachProblem, return the GOModel of a run, and conform and isconform return a
// ConformResult and a ConformCheck.
//
// Syntax:
//           ReachProblem<> P{.initial_set = R0, .input_set = U};
//
// See also: cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the structs of CORA's params, p_GO and the results of conform.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {
// Problems and Results ----------------------------------------------------------------------------

/// The GO model (CORA's p_GO) of K time points: A (K, n, n), B (K, K, n, m), C (K, p, n) and
/// D (K, K, p, m) as compute_go.cpp states them, and the nominal run x (M, K + 1, n), y (M, K, p).
struct GOModel {
    /// The matrix A of the system.
    Tensor A;
    /// The matrix B of the system.
    Tensor B;
    /// The matrix C of the system.
    Tensor C;
    /// The matrix D of the system.
    Tensor D;
    /// The states of the test case, if it has them.
    std::optional<Tensor> x = std::nullopt;
    /// The outputs of the test case, if it has them.
    std::optional<Tensor> y = std::nullopt;
    /// The maps (K, K, ., q) of the linearization errors l(j) to the states and the outputs of a
    /// nonlinear ARX model (CORA's F and E); none for a linear model.
    std::optional<Tensor> F = std::nullopt, E = std::nullopt;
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
