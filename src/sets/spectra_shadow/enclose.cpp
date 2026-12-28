// enclose - the convex hull of a spectrahedral shadow and another set or its own image
//
// Syntax:
//           SpectraShadow R = S1.enclose(S2);
//           SpectraShadow R = S1.enclose(M, V);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of dimension n, or another set that converts
//           M - a matrix (n, n)
//           V - a spectrahedral shadow of dimension n
//
// Outputs:
//           R - the hull of S1 and S2, or of S1 and M S1 + V
//
// Guarantee: exact
//
// See also: convex_hull

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SpectraShadow::enclose are wrong.
void aux_check_inputs(const SpectraShadow &S1, const SpectraShadow &S2) {
    if (S1.dim() != S2.dim()) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the sets must have the same dimension"));
    }
}

/// The same for the image under M plus V.
void aux_check_inputs(const SpectraShadow &S, const Tensor &M, const SpectraShadow &V) {
    aux_check_inputs(S, V);
    if (!(M.ndim() == 2 && M.size(0) == S.dim() && M.size(1) == S.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "M must be a square matrix of the dimension " + std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::enclose(const SpectraShadow &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the hull
    return convex_hull(S);
}

SpectraShadow SpectraShadow::enclose(const Tensor &M, const SpectraShadow &V) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, V);
    }

    // 1. the image of the set
    const SpectraShadow image = linear_map(M).plus(V);
    // 2. the hull with it
    return convex_hull(image);
}

Set SpectraShadow::enclose_impl(const ContSet &S2) const {
    // 1. the hull of the pair of classes
    return sets::convex_hull(*this, S2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
