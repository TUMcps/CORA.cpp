// kleene - the three truth values of Kleene's logic
//
//           Kleene = {false_, unknown, true_}, ordered false_ < unknown < true_
//
// The values of a three-valued signal: true, false, or unknown when it can be either. The
// conjunction is the minimum in this order, the disjunction the maximum, and the negation swaps
// true and false and keeps unknown; on the values true and false they are the Boolean ones. The
// operators &, | and ~ name and_, or_ and not_. A value outside the three (a cast from a number) is
// Error::wrong_value.
//
// Syntax:
//           Kleene k = Kleene::true_;
//           Kleene k = kleene::from_bool(b);
//
// Inputs:
//           b - a Boolean value
//
// Outputs:
//           k - a Kleene value
//
// See also: four_valued.h, point_segment_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl, Florian Lercher
// CORA: specification/kleene.m:and
// CORA: specification/kleene.m:or
// CORA: specification/kleene.m:not
// CORA: specification/kleene.m:fromBool
// CORALean: Specification/Kleene/Kleene.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>

namespace cora::specification {

/// A truth value of Kleene's three-valued logic, coded 0, 1, 2.
enum class Kleene : uint8_t {
    /// The value false (code 0).
    false_ = 0,
    /// The value unknown: true or false (code 1).
    unknown = 1,
    /// The value true (code 2).
    true_ = 2,
};

/// The conjunction: true if both are true, false if one is false, else unknown.
Kleene and_(Kleene a, Kleene b);

namespace kleene {

/// The Kleene value of a Boolean value: true_ or false_.
Kleene from_bool(bool b);

} // namespace kleene

/// The negation: true and false swap, unknown stays.
Kleene not_(Kleene a);

/// The disjunction: true if one is true, false if both are false, else unknown.
Kleene or_(Kleene a, Kleene b);

/// The conjunction of two Kleene values.
Kleene operator&(Kleene a, Kleene b);

/// The disjunction of two Kleene values.
Kleene operator|(Kleene a, Kleene b);

/// The negation of a Kleene value.
Kleene operator~(Kleene a);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
