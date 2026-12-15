// combine - the pointwise combination of signals by an operation on their values
//
// The result has at every time the value op takes on the values of the signals at that time. The
// time points of the signals are merged (equal ones compared exactly), and the time points at which
// the result does not change are dropped. No signal, or no operation, is Error::wrong_value; a
// value of op outside V is Error::wrong_input_in_constructor.
//
// Syntax:
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::combine(op, signals);
//
// Inputs:
//           op - the operation on the values of the signals at one time, in their order
//           signals - the signals, at least one
//
// Outputs:
//           s - the signal of op at every time
//
// Guarantee: exact
//
// See also: and_, or_, not_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/combine.m
// CORA: specification/signals/kleeneSignal.m:combine
// CORA: specification/signals/fourValuedSignal.m:combine
// CORALean: Specification/PointSegmentSignal/Operations/Combine.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <functional>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PointSegmentSignal::combine are wrong.
template <class Op, class Signals>
void aux_check_inputs(const Op &op, const Signals &signals) {
    if (!(op && !signals.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("there must be an operation and a signal"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V>
PointSegmentSignal<V>::combine(const std::function<V(const std::vector<V> &)> &op,
                               const std::vector<PointSegmentSignal> &signals) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(op, signals);
    }

    // 1. op on the values of every piece of the merged time points
    return priv_combine<V>(signals, op);
}

template PointSegmentSignal<bool>
PointSegmentSignal<bool>::combine(const std::function<bool(const std::vector<bool> &)> &,
                                  const std::vector<PointSegmentSignal<bool>> &);
template KleeneSignal
KleeneSignal::combine(const std::function<Kleene(const std::vector<Kleene> &)> &,
                      const std::vector<KleeneSignal> &);
template FourValuedSignal
FourValuedSignal::combine(const std::function<FourValued(const std::vector<FourValued> &)> &,
                          const std::vector<FourValuedSignal> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
