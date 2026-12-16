// tentative_kleene_signal - the observations of a Kleene value over time, collected
//
//           value(t) = true_ if only can_be_true(t), false_ if only can_be_false(t),
//                      unknown if both, inconclusive if neither
//
// Two Boolean signals say at each time whether the value can be true and whether it can be false.
// An observation only adds: true marks can_be_true, false can_be_false, unknown both, so values
// that contradict each other become unknown. A time with no observation is inconclusive; such
// times can be made again by set_invalid. get_interval reads the observations as a four-valued
// signal.
//
// Syntax:
//           TentativeKleeneSignal s(can_be_true, can_be_false);
//           TentativeKleeneSignal s = TentativeKleeneSignal::empty_signal();
//
// Inputs:
//           can_be_true - where the value can be true
//           can_be_false - where the value can be false
//
// Outputs:
//           s - the signal
//
// See also: point_segment_signal.h, four_valued.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m
// CORALean: Specification/TentativeKleeneSignal/TentativeKleeneSignal.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"

namespace cora::specification {

/// The observations of a Kleene value: where it can be true and where it can be false.
class TentativeKleeneSignal {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The signal of where the value can be true and where it can be false.
    TentativeKleeneSignal(PointSegmentSignal<bool> can_be_true,
                          PointSegmentSignal<bool> can_be_false);

    /// The signal that has observed nothing: inconclusive at every time.
    static TentativeKleeneSignal empty_signal();


    // Basic ---------------------------------------------------------------------------------------

    /// Where the value can be true.
    const PointSegmentSignal<bool> &can_be_true() const noexcept { return can_be_true_; }

    /// Where the value can be false.
    const PointSegmentSignal<bool> &can_be_false() const noexcept { return can_be_false_; }

    /// The observations as a four-valued signal: inconclusive where none was made.
    FourValuedSignal to_four_valued() const;


    // Operations ----------------------------------------------------------------------------------

    /// The observations on the times of I, inconclusive at every other time.
    FourValuedSignal get_interval(const StlInterval &I) const;

    /// The signal with the value observed on I, added to what was observed there.
    TentativeKleeneSignal observe(const StlInterval &I, Kleene value) const;

    /// The signal with the observations on I removed.
    TentativeKleeneSignal set_invalid(const StlInterval &I) const;

  private:
    PointSegmentSignal<bool> can_be_true_;
    PointSegmentSignal<bool> can_be_false_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
