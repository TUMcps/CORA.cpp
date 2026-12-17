// observe_problem - the initial set, the noise sets and the measurements a set-based observer uses
//
// What an observer is asked: the initial set X0, the sets W of the disturbance and V of the noise,
// the measured outputs (one row per step) and the nominal input.
//
// Syntax:
//           ObserveProblem problem{.initial_set = X0, .disturbance_set = W, .noise_set = V,
//                                  .measurements = y};
//
// Fields:
//           initial_set - X0 (n), required
//           disturbance_set - W (r), mapped by E; none: no disturbance
//           noise_set - V (s), mapped by F; none: no noise
//           measurements - y(0), ..., y(K-1) (K, p), required
//           input - u (m) constant, or one row per step (K-1 or K, m); none: zero
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/executeObserver.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"

#include <optional>
#include <tuple>

namespace cora::dynamics {

/// What an observer is asked: the initial set X0, the sets W of the disturbance and V of the
/// noise, the measured outputs (one row per step) and the nominal input.
struct ObserveProblem {
    std::optional<sets::Set> initial_set = std::nullopt; ///< X0 (n), required
    /// W (r) mapped by E (the identity without E); none: no disturbance.
    std::optional<sets::Set> disturbance_set = std::nullopt;
    /// V (s) mapped by F (the identity without F); none: no noise.
    std::optional<sets::Set> noise_set = std::nullopt;
    /// The measured outputs y(0), ..., y(K-1) (K, p): one estimate per row.
    std::optional<Tensor> measurements = std::nullopt;
    /// The input u: (m) constant, or one row per step (K-1 or K, m); none: zero.
    std::optional<Tensor> input = std::nullopt;

    /// The fields Python fills by keyword.
    static constexpr auto fields() {
        return std::make_tuple(field("initial_set", &ObserveProblem::initial_set),
                               field("disturbance_set", &ObserveProblem::disturbance_set),
                               field("noise_set", &ObserveProblem::noise_set),
                               field("measurements", &ObserveProblem::measurements),
                               field("input", &ObserveProblem::input));
    }
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
