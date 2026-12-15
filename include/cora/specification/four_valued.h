// four_valued - the four truth values of a signal that may not have been observed yet
//
//           FourValued = {false_, unknown, inconclusive, true_}
//
// The values of a four-valued signal: the three of Kleene's logic, and inconclusive where the
// value is not known yet (a monitor has not seen the time). The conjunction is true if both
// values are, false if one is, inconclusive if one is and none is false, else unknown; the
// disjunction is its dual and the negation swaps true and false. The operators &, | and ~ name
// and_, or_ and not_. A value outside the four (a cast from a number) is Error::wrong_value.
//
// Syntax:
//           FourValued v = FourValued::inconclusive;
//           FourValued v = four_valued::from_bool(b);
//           FourValued v = from_kleene(k);
//
// Inputs:
//           b - a Boolean value
//           k - a Kleene value
//
// Outputs:
//           v - a four-valued truth value
//
// See also: kleene.h, point_segment_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:and
// CORA: specification/fourValued.m:or
// CORA: specification/fourValued.m:not
// CORA: specification/fourValued.m:fromBool
// CORA: specification/fourValued.m:fromKleene
// CORALean: Specification/FourValued/FourValued.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>

namespace cora::specification {

// Kleene's three truth values, declared in kleene.h
enum class Kleene : uint8_t;

/// A truth value of the four-valued logic of partial signals, coded 0 to 3.
enum class FourValued : uint8_t {
    /// The value false (code 0).
    false_ = 0,
    /// The value unknown: true or false (code 1).
    unknown = 1,
    /// The value not observed yet (code 2).
    inconclusive = 2,
    /// The value true (code 3).
    true_ = 3,
};

/// The conjunction: true if both are true, false if one is false, inconclusive if one is
/// inconclusive and none false, else unknown.
FourValued and_(FourValued a, FourValued b);

namespace four_valued {

/// The four-valued value of a Boolean value: true_ or false_.
FourValued from_bool(bool b);

} // namespace four_valued

/// The four-valued value of a Kleene value: the same value.
FourValued from_kleene(Kleene k);

/// The negation: true and false swap, unknown and inconclusive stay.
FourValued not_(FourValued a);

/// The disjunction: true if one is true, false if both are false, inconclusive if one is
/// inconclusive and none true, else unknown.
FourValued or_(FourValued a, FourValued b);

/// The conjunction of two four-valued values.
FourValued operator&(FourValued a, FourValued b);

/// The disjunction of two four-valued values.
FourValued operator|(FourValued a, FourValued b);

/// The negation of a four-valued value.
FourValued operator~(FourValued a);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
