// finite_signal - the constructor of a finite signal, checked
//
//           s(t) = value[i] for t in [time[i-1], time[i]) (time[-1] = 0),  s(time[n-1]) =
//           value[n-1]
//
// A signal of Boolean or Kleene values on [0, duration]: value[i] holds from the end of the
// interval before it up to time[i], exclusive, and the last value also at the duration time[n-1].
// Arrays that break a rule are Error::wrong_input_in_constructor: none, of different lengths, times
// that are not non-negative and increasing, a value outside V, two equal neighbouring values.
//
// Syntax:
//           FiniteSignal<V> s(time, value);
//
// Inputs:
//           time - the ends of the cells, non-negative and increasing (n)
//           value - the value on each cell, no two neighbours equal (n)
//
// Outputs:
//           s - the signal
//
// See also: finite_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/finiteSignal.m
// CORALean: Specification/FiniteSignal/Operations/Mk.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/finite_signal.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/truth_value.h"

#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of FiniteSignal::FiniteSignal are wrong.
template <TruthValue V>
void aux_check_inputs(const std::vector<double> &t, const std::vector<V> &v) {
    if (!(!t.empty() && t.size() == v.size())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the time and value arrays must be non-empty and of one length"));
    }
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!(t[i] >= 0 && (i == 0 || t[i - 1] < t[i]))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("the times must be non-negative and increasing"));
        }
        if constexpr (!std::is_same_v<V, bool>) {
            if (!(v[i] <= V::true_)) {
                CORA_FAIL(Error::wrong_input_in_constructor,
                          std::string("the values must be values of their truth-value type"));
            }
        }
        if (!(i == 0 || v[i - 1] != v[i])) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("no two neighbouring values may be equal"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V>::FiniteSignal(std::vector<double> time, std::vector<V> value)
    : time_(std::move(time)), value_(std::move(value)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_, value_);
    }
}

template FiniteSignal<bool>::FiniteSignal(std::vector<double>, std::vector<bool>);
template FiniteSignal<Kleene>::FiniteSignal(std::vector<double>, std::vector<Kleene>);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
