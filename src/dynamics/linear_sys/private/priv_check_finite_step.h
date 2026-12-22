// priv_check_finite_step - refuses a step whose sets have NaN or infinite entries
//
// Such a set encloses nothing, and a comparison with NaN could pass for "safe". The sets are not
// changed, and the entries are read where they are (priv_entries_finite).
//
// Syntax:
//           priv_check_finite_step(step);
//           priv_check_finite_entries(tensors);
//
// Inputs:
//           step - the set at the end of the step and the set over it
//           tensors - the tensors of its sets (...); undefined ones are skipped
//
// See also: priv_entries_finite.h, standard.cpp, priv_standard_stepper.h

// Authors:       ---
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean returns such sets

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstddef>
#include <span>

namespace cora::dynamics {

/// Raises Error::reach_set_explosion if an entry of the tensors is NaN or infinite.
void priv_check_finite_entries(std::span<const Tensor> tensors);

/// The same for the time point and the window of a step: the center and the generators of each, as
/// far as the class of the set has them.
template <class S>
void priv_check_finite_step(const alg::Step<S> &step) {
    std::array<Tensor, 6> tensors; // three of each set, no allocation
    const auto read = [&tensors](const S &set, std::size_t at) {
        if constexpr (requires { tensors[at] = set.center(); }) {
            tensors[at] = set.center();
        }
        if constexpr (requires { tensors[at] = set.generators(); }) {
            tensors[at + 1] = set.generators();
        }
        if constexpr (requires { tensors[at] = set.independent_generators(); }) {
            tensors[at + 2] = set.independent_generators();
        }
    };
    read(step.time_point, 0);
    if (step.time_interval) {
        read(*step.time_interval, 3);
    }
    priv_check_finite_entries(tensors);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
