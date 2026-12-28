// plus - the Minkowski sum of two spectrahedral shadows
//
// Both inequalities hold together, each in variables of its own, and the generators join.
//
// Syntax:
//           SpectraShadow R = S1.plus(S2);
//           SpectraShadow R = S1.plus(v);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of dimension n
//           v - a vector (n)
//
// Outputs:
//           R - the result, exact
//
// Guarantee: exact
//
// See also: spectra_shadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/plus.m
// CORALean: ContSet/SpectraShadow/Float/Operations/Plus.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the sets have different dimensions.
void aux_check_inputs(int64_t n, int64_t other) {
    if (n != other) {
        CORA_FAIL(Error::dimension_mismatch, "the sets have the dimensions " + std::to_string(n) +
                                                 " and " + std::to_string(other));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::plus(const SpectraShadow &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), S.dim());
    }

    // 1. both inequalities, in the variables of both sets
    const Tensor A = priv_blocks({priv_with_variables(A_, 0, S.num_generators()),
                                  priv_with_variables(S.A_, num_generators(), 0)});
    // 2. the centers added, the generators of both
    return SpectraShadow(A, c_ + S.c_, Tensor::concat({G_, S.G_}, 0));
}

SpectraShadow SpectraShadow::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), v.ndim() == 1 ? v.size(0) : -1);
    }

    // 1. the center moved
    return SpectraShadow(A_, c_ + v, G_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
