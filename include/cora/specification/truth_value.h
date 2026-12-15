// truth_value - the truth values a logic signal can take
//
// A signal takes Boolean, Kleene or four-valued values (bool, Kleene, FourValued); the concept
// TruthValue names the three, and true_value and false_value give the two classical values of each.
//
// Syntax:
//           V t = true_value<V>();
//           V f = false_value<V>();
//
// Inputs:
//           V - bool, Kleene or FourValued
//
// Outputs:
//           t - the value true of V
//           f - the value false of V
//
// See also: kleene.h, four_valued.h, point_segment_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the value types of the signal templates, which CORA's classes fix one each

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"

#include <concepts>

namespace cora::specification {

/// The value types of a logic signal: bool, Kleene or FourValued.
template <class V>
concept TruthValue =
    std::same_as<V, bool> || std::same_as<V, Kleene> || std::same_as<V, FourValued>;

/// The value true of a truth-value type.
template <TruthValue V>
constexpr V true_value() noexcept {
    if constexpr (std::same_as<V, bool>) {
        return true;
    } else {
        return V::true_;
    }
}

/// The value false of a truth-value type.
template <TruthValue V>
constexpr V false_value() noexcept {
    if constexpr (std::same_as<V, bool>) {
        return false;
    } else {
        return V::false_;
    }
}

/// The negation of a truth value: true and false swap, unknown and inconclusive stay.
template <TruthValue V>
constexpr V negation(V a) noexcept {
    return a == true_value<V>() ? false_value<V>() : a == false_value<V>() ? true_value<V>() : a;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
