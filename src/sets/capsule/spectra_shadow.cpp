// spectra_shadow - the spectrahedral shadow of a capsule
//
// The ball of the radius r as an ellipsoid, plus the segment as a zonotope.
//
// Syntax:
//           SpectraShadow S = C.spectra_shadow();
//
// Inputs:
//           C - a capsule of dimension n, not a batch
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
// CORA: contSet/@capsule/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/Capsule_to_SpectraShadow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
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

SpectraShadow Capsule::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c());
    }

    // 1. the empty capsule
    if (is_empty()) {
        return SpectraShadow::empty(dim());
    }
    // 2. the ball around 0
    const double radius = r().item();
    const Ellipsoid ball(c().zeros_like(), c().eye_like(dim()) * (radius * radius));
    // 3. the ball plus the segment
    const Zonotope segment(c(), generator().expand_dims(0));
    return ball.spectra_shadow().plus(segment.spectra_shadow());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
