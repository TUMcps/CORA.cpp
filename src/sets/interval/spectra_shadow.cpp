// spectra_shadow - the spectrahedral shadow of an interval
//
// That of its zonotope, or of its polytope if a side has no bound.
//
// Syntax:
//           SpectraShadow S = I.spectra_shadow();
//
// Inputs:
//           I - an interval of dimension n, not a batch
//
// Outputs:
//           S - the same set
//
// Guarantee: exact
//
// See also: SpectraShadow::SpectraShadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@interval/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the set is one, not a batch.
void aux_check_inputs(const Tensor &c) {
    if (c.ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string("a spectrahedral shadow is made of one set, not of a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow Interval::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf());
    }

    // 1. the empty interval
    if (is_empty()) {
        return SpectraShadow::empty(dim());
    }
    // 2. by the zonotope if there is one, else by the finite bounds
    return is_bounded() ? zonotope().spectra_shadow() : polytope().spectra_shadow();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
