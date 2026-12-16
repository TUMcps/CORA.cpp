// point_segment_signal - the constructor of a point-segment signal, checked
//
//           s(t_i) = values[2i],  s(t) = values[2i+1] for t in (t_i, t_{i+1}),  t_0 = 0 < t_1 < ...
//
// A signal of truth values V (bool, Kleene or FourValued) over [0, inf): a value at each time point
// and one on the open interval after it, the last up to infinity. The representation is minimal:
// no time point but 0 has the value of both intervals around it, so two signals are equal exactly
// when their values are equal at every time. Arrays that break a rule are
// Error::wrong_input_in_constructor: none, a number of values other than twice the time points, a
// first point other than 0, points that are not finite and increasing, a value outside V, a point
// that has the value of both intervals around it.
//
// Syntax:
//           PointSegmentSignal<V> s(time_points, values);
//
// Inputs:
//           time_points - the time points t_0 = 0 < t_1 < ... (n), finite
//           values - the value at each time point and on the interval after it (2n)
//
// Outputs:
//           s - the signal
//
// See also: point_segment_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/pointSegmentSignal.m
// CORA: specification/signals/kleeneSignal.m:kleeneSignal
// CORA: specification/signals/fourValuedSignal.m:fourValuedSignal
// CORALean: Specification/PointSegmentSignal/Definitions/IsValid.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/point_segment_signal.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/truth_value.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the time points of PointSegmentSignal::PointSegmentSignal are wrong.
void aux_check_times(const std::vector<double> &t, std::size_t num_values) {
    if (!(!t.empty() && num_values == 2 * t.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("there must be time points and two values for each"));
    }
    if (!(t[0] == 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("the first time point must be 0"));
    }
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!(std::isfinite(t[i]) && (i == 0 || t[i - 1] < t[i]))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("the time points must be finite and increasing"));
        }
    }
}

/// Raises if the values of PointSegmentSignal::PointSegmentSignal are wrong.
template <TruthValue V>
void aux_check_values(const std::vector<V> &v) {
    for (std::size_t p = 0; p < v.size(); ++p) {
        if constexpr (!std::is_same_v<V, bool>) {
            if (!(v[p] <= V::true_)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          std::string("the values must be values of their truth-value type"));
            }
        }
        if (!(p < 2 || p % 2 == 1 || v[p] != v[p - 1] || v[p] != v[p + 1])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("a time point after 0 must differ from an interval next to it"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V>::PointSegmentSignal(std::vector<double> time_points, std::vector<V> values)
    : time_points_(std::move(time_points)), values_(std::move(values)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_times(time_points_, values_.size());
        aux_check_values(values_);
    }
}

template PointSegmentSignal<bool>::PointSegmentSignal(std::vector<double>, std::vector<bool>);
template PointSegmentSignal<Kleene>::PointSegmentSignal(std::vector<double>, std::vector<Kleene>);
template PointSegmentSignal<FourValued>::PointSegmentSignal(std::vector<double>,
                                                            std::vector<FourValued>);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
