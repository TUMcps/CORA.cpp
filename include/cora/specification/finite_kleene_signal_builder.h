// finite_kleene_signal_builder - a Kleene signal built from where a property can be true or false
//
//           s(t) = true_ if only possibly_true(t), false_ if only possibly_false(t), else unknown
//
// Two Boolean finite signals of one duration collect the time intervals at which the property can
// be true and those at which it can be false; kleene_signal reads them as a finite Kleene signal,
// unknown where both hold and also where neither does. An interval is read by its bounds,
// [lower, upper), closed at the duration.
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
// See also: finite_signal.h, kleene.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/finiteKleeneSignalBuilder.m
// CORALean: Specification/FiniteKleeneSignalBuilder/FiniteKleeneSignalBuilder.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"

namespace cora::specification {

/// Collects where a property can be true and where it can be false, then gives a Kleene signal.
class FiniteKleeneSignalBuilder {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The builder of a signal of duration dur, nothing set;
    /// Error::wrong_input_in_constructor for dur < 0.
    explicit FiniteKleeneSignalBuilder(double dur);


    // Basic ---------------------------------------------------------------------------------------

    /// Where the property can be true.
    const FiniteSignal<bool> &possibly_true_signal() const noexcept { return possibly_true_; }

    /// Where the property can be false.
    const FiniteSignal<bool> &possibly_false_signal() const noexcept { return possibly_false_; }


    // Operations ----------------------------------------------------------------------------------

    /// The Kleene signal: true_ where only true is possible, false_ where only false, else
    /// unknown.
    FiniteSignal<Kleene> kleene_signal() const;

    /// Marks the property as possibly false on I; Error::wrong_value for an empty or one-point I.
    void set_possibly_false(const StlInterval &I);

    /// Marks the property as possibly true on I; Error::wrong_value for an empty or one-point I.
    void set_possibly_true(const StlInterval &I);

  private:
    FiniteSignal<bool> possibly_true_;
    FiniteSignal<bool> possibly_false_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
