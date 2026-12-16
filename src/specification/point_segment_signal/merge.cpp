// merge - a four-valued signal overwritten where another one is conclusive
//
// The value of other at the times at which it is not inconclusive, the value of this signal at the
// others: what other has observed replaces what this signal says.
//
// Syntax:
//           FourValuedSignal r = s.merge(other);
//
// Inputs:
//           other - a four-valued signal
//
// Outputs:
//           r - other where it is conclusive, this signal elsewhere
//
// Guarantee: exact
//
// See also: set, conclusive_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:merge
// CORALean: Specification/FourValuedSignal/Operations/Merge.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"


namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<FourValued>
PointSegmentSignal<FourValued>::merge(const PointSegmentSignal<FourValued> &other) const {
    // check inputs
    InputChecks checks;

    // 1. other's value where it is conclusive
    return priv_zip<FourValued>(*this, other, [](FourValued v, FourValued w) {
        return w == FourValued::inconclusive ? v : w;
    });
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
