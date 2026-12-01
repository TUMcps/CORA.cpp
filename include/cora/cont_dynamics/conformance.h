// conformance - the problems and the results of reachset conformance and of the GO model
//
// The discrete-time systems share them: LinearSysDT, NonlinearSysDT, LinearARX and NonlinearARX
// take a DiscreteProblem, return the GOModel of a run, and conform and isconform return a
// ConformResult and a ConformCheck.
//
// Syntax:
//           DiscreteProblem P{.initial_set = R0, .input_set = U};
//
// See also: cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the structs of CORA's params, p_GO and the results of conform.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora {

// Problems and Results ----------------------------------------------------------------------------

/// The uncertain sets of a discrete-time linear system (CORA's params), the nominal input of reach
/// and the horizon (conformance: 0 is the whole suite, infinity asks isconform for every horizon).
struct DiscreteProblem {
    std::optional<Zonotope> initial_set = std::nullopt;     ///< R0 (CORA's R0), required
    std::optional<Zonotope> input_set = std::nullopt;       ///< U (CORA's U)
    std::optional<Zonotope> disturbance_set = std::nullopt; ///< W (CORA's W)
    std::optional<Zonotope> noise_set = std::nullopt;       ///< V (CORA's V)
    std::optional<Tensor> input = std::nullopt;             ///< u_nom of reach (CORA's uTransVec)
    double t_final = 0;                                     ///< the horizon (CORA's tFinal)

    static constexpr auto fields() {
        return std::make_tuple(field("initial_set", &DiscreteProblem::initial_set),
                               field("input_set", &DiscreteProblem::input_set),
                               field("disturbance_set", &DiscreteProblem::disturbance_set),
                               field("noise_set", &DiscreteProblem::noise_set),
                               field("input", &DiscreteProblem::input),
                               field("t_final", &DiscreteProblem::t_final));
    }
};

/// The GO model (CORA's p_GO) of K time points: A (K, n, n), B (K, K, n, m), C (K, p, n) and
/// D (K, K, p, m) as compute_go.cpp states them, and the nominal run x (M, K + 1, n), y (M, K, p).
struct GOModel {
    Tensor A, B, C, D;
    std::optional<Tensor> x = std::nullopt, y = std::nullopt;
    /// The maps (K, K, ., q) of the linearization errors l(j) to the states and the outputs of a
    /// nonlinear ARX model (CORA's F and E); none for a linear model.
    std::optional<Tensor> F = std::nullopt, E = std::nullopt;
};

/// What conform returns: the conformant sets, the cost (with the gradient of the optimal value on
/// torch), the scaling factors, the deviations y - y_nom (M, S, K, p) of the new centers, whether
/// a solution exists, and the outliers.
struct ConformResult {
    DiscreteProblem sets;
    Tensor cost, scaling, deviations;
    bool feasible = false;
    std::vector<int64_t> outliers = {}; ///< the test cases left outside (num_outliers)
};

/// What isconform returns: whether every measurement lies in its reachable output set, the
/// deviations (M, S, K, p) and the flags (M, S, K), 1 inside (NaN measurements count as inside).
struct ConformCheck {
    bool conform = false;
    Tensor deviations, inside;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
