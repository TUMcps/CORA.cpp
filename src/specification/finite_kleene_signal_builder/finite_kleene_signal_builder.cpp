// finite_kleene_signal_builder - the constructor of a builder of a Kleene signal, checked
//
//           s(t) = true_ if only possibly_true(t), false_ if only possibly_false(t), else unknown
//
// Both signals start false on [0, dur]. A negative or NaN duration is
// Error::wrong_input_in_constructor (of the signals).
//
// Syntax:
//           FiniteKleeneSignalBuilder b(dur);
//
// Inputs:
//           dur - the duration of the signal, non-negative
//
// Outputs:
//           b - the builder, with both signals false
//
// See also: finite_kleene_signal_builder.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/finiteKleeneSignalBuilder.m:finiteKleeneSignalBuilder
// CORALean: Specification/FiniteKleeneSignalBuilder/Operations/Mk.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// the two signals check the duration
FiniteKleeneSignalBuilder::FiniteKleeneSignalBuilder(double dur)
    : possibly_true_({dur}, {false}), possibly_false_({dur}, {false}) {}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
