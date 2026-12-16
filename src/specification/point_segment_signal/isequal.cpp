// isequal - whether two point-segment signals are equal
//
// The same values and time points equal up to tol. As the representation is minimal, two signals
// are equal at tol 0 exactly when they have the same value at every time.
//
// Syntax:
//           bool same = a.isequal(b);
//           bool same = a.isequal(b, tol);
//
// Inputs:
//           b - a signal of the same value type
//           tol - how far two time points may differ; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           same - whether the signals are equal
//
// See also: operator==

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:eq
// CORA: specification/signals/fourValuedSignal.m:eq
// CORALean: Specification/PointSegmentSignal/Theorems/EqIff.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"

#include <cstddef>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::isequal is wrong.
void aux_check_inputs(const Tol &tol) { check_tol(tol); }

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
bool PointSegmentSignal<V>::isequal(const PointSegmentSignal &other, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. tolerance
    const double tl = resolve_tol(tol);

    // 2. the same values, and as many time points
    if (values_ != other.values_) {
        return false;
    }
    // 3. the time points equal up to tol
    for (std::size_t i = 0; i < time_points_.size(); ++i) {
        if (!within_tol(time_points_[i], other.time_points_[i], tl)) {
            return false;
        }
    }
    // 4. equal
    return true;
}

template bool PointSegmentSignal<bool>::isequal(const PointSegmentSignal<bool> &, Tol) const;
template bool KleeneSignal::isequal(const KleeneSignal &, Tol) const;
template bool FourValuedSignal::isequal(const FourValuedSignal &, Tol) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
