// spectra_shadow - the spectrahedral shadow of a zonotope bundle
//
// The intersection of the zonotopes, one after the other.
//
// Syntax:
//           SpectraShadow S = zB.spectra_shadow();
//
// Inputs:
//           zB - a zonotope bundle of dimension n, not a batch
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
// CORA: contSet/@zonoBundle/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless the bundle is of single sets, not of batches.
void aux_check_inputs(const Zonotope &first) {
    if (first.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string("a spectrahedral shadow is made of one set, not of a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow ZonoBundle::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(zonotopes().front());
    }

    // 1. the first zonotope
    SpectraShadow S = zonotopes().front().spectra_shadow();
    // 2. cut by the others
    for (std::size_t i = 1; i < zonotopes().size(); ++i) {
        S = S.intersect(zonotopes()[i].spectra_shadow());
    }
    // 3. the set
    return S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
