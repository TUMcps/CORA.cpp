// unite - the convex hull of the union of two spectrahedral shadows
//
// The union itself is not convex, so that the result is its hull.
//
// Syntax:
//           SpectraShadow R = S1.unite(S2);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of dimension n
//
// Outputs:
//           R - the convex hull of the union
//
// Guarantee: outer
//
// See also: convex_hull

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/or.m
// CORALean: ContSet/SpectraShadow/Float/Operations/Or.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::unite(const SpectraShadow &S) const {
    // check inputs
    Validation checks;

    // 1. the hull
    return convex_hull(S);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
