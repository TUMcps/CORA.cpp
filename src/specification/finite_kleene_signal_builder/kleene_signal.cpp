// kleene_signal - the Kleene signal of where a property can be true and where it can be false
//
// true_ where only true is possible, false_ where only false is, and unknown where both are and
// also where neither is (an unconstrained time is unknown).
//
// Syntax:
//           FiniteSignal<Kleene> s = b.kleene_signal();
//
// Inputs:
//           b - a builder
//
// Outputs:
//           s - the Kleene signal of the builder's duration
//
// Guarantee: exact
//
// See also: set_possibly_true, set_possibly_false

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/finiteKleeneSignalBuilder.m:kleeneSignal
// CORALean: Specification/FiniteKleeneSignalBuilder/Operations/KleeneSignal.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/private/priv.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

FiniteSignal<Kleene> FiniteKleeneSignalBuilder::kleene_signal() const {
    // check inputs
    InputChecks checks;

    // 1. true or false where only one of them is possible, unknown elsewhere
    return priv_finite_combine<Kleene>(
        [](bool t, bool f) {
            return t == f ? Kleene::unknown : t ? Kleene::true_ : Kleene::false_;
        },
        possibly_true_, possibly_false_);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
