// combine - the combination of two finite signals by an operation on their values
//
// The result is op of the values of lhs and rhs at every time up to the shorter duration: the walk
// goes through the cells of both, a cell of the result ends where the earlier of the two current
// cells ends, and neighbouring cells of one value merge. At the shorter duration, if the longer
// signal has a cell end there, op takes its cell that ends there. No operation is
// Error::wrong_value.
//
// Syntax:
//           FiniteSignal<V> s = FiniteSignal<V>::combine(op, lhs, rhs);
//
// Inputs:
//           op - the operation on the values of lhs and rhs at one time
//           lhs - a signal
//           rhs - a signal
//
// Outputs:
//           s - op at every time, up to the shorter duration
//
// Guarantee: exact
//
// See also: and_, or_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/combine.m
// CORALean: Specification/FiniteSignal/Operations/Combine.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/truth_value.h"
#include "specification/finite_signal/private/priv.h"

#include <functional>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteSignal::combine is wrong.
template <class Op>
void aux_check_inputs(const Op &op) {
    if (!(op)) {
        CORA_FAIL(Error::wrong_value, std::string("there must be an operation"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V> FiniteSignal<V>::combine(const std::function<V(V, V)> &op, const FiniteSignal &lhs,
                                         const FiniteSignal &rhs) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(op);
    }

    // 1. op cell by cell through both signals
    return priv_finite_combine<V>(op, lhs, rhs);
}

template FiniteSignal<bool> FiniteSignal<bool>::combine(const std::function<bool(bool, bool)> &,
                                                        const FiniteSignal<bool> &,
                                                        const FiniteSignal<bool> &);
template FiniteSignal<Kleene>
FiniteSignal<Kleene>::combine(const std::function<Kleene(Kleene, Kleene)> &,
                              const FiniteSignal<Kleene> &, const FiniteSignal<Kleene> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
