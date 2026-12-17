// input_bind - where an input of a component of a parallel hybrid automaton comes from
//
// An input of a component is either an input of the whole automaton (component -1, the global
// input `index`) or an output of another component (`component`, its output `index`), all
// 0-based. CORA writes the binds of a component as a matrix of rows [component, index], 1-based,
// with 0 for a global input.
//
// Syntax:
//           InputBind b{-1, 0};
//           InputBind b{1, 2};
//
// Inputs:
//           component - the component whose output is bound, -1 for a global input
//           index - the global input or the output of the component, 0-based
//
// Outputs:
//           b - the bind of one input
//
// See also: ParallelHybridAutomaton, LinearReset::resolve, NonlinearReset::resolve

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's input binds are a matrix per component, here a struct per input

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>

namespace cora::dynamics {

/// The source of one input of a component: a global input or the output of a component.
struct InputBind {
    /// The component whose output is bound; -1 for a global input.
    int64_t component = -1;
    /// The global input, or the output of the component, 0-based.
    int64_t index = 0;

    /// Whether the input is a global input.
    bool is_global() const noexcept { return component < 0; }

    /// Whether two binds are the same.
    bool operator==(const InputBind &other) const = default;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
