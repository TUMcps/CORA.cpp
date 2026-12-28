// spectra_shadow - the spectrahedral shadow of a constrained zonotope
//
// The inequality of the zonotope, and the rows b - A beta >= 0 and A beta - b >= 0.
//
// Syntax:
//           SpectraShadow S = cZ.spectra_shadow();
//
// Inputs:
//           cZ - a constrained zonotope of dimension n, not a batch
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
// CORA: contSet/@conZonotope/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/ConZonotope_to_SpectraShadow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/spectra_shadow/private/priv.h"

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

SpectraShadow ConZonotope::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c());
    }

    // 1. the zonotope without the constraints
    const SpectraShadow Z = Zonotope(c(), generators()).spectra_shadow();
    // 2. the constraints beside its inequality
    return b().size(0) == 0
               ? Z
               : SpectraShadow(priv_blocks({Z.A(), priv_equalities(b(), A())}), c(), generators());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
