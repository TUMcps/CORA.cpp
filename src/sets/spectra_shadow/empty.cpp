// empty - the empty set and the whole space as spectrahedral shadows
//
// The inequality -1 >= 0 has no solution, 1 >= 0 has them all.
//
// Syntax:
//           SpectraShadow S = SpectraShadow::empty(n);
//           SpectraShadow S = SpectraShadow::inf(n);
//
// Inputs:
//           n - the dimension, at least 0
//
// Outputs:
//           S - the empty set, or the whole space, of dimension n
//
// See also: spectra_shadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/empty.m
// CORA: contSet/@spectraShadow/Inf.m
// CORALean: ContSet/SpectraShadow/Float/Operations/Empty.lean
// CORALean: ContSet/SpectraShadow/Float/Operations/Inf.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/dimension_set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS SpectraShadow SpectraShadow::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_dimension(ClassId::spectra_shadow, n);
    }

    // 1. the row 0 x <= -1
    return SpectraShadow(priv_rows(Tensor({-1.0}), Tensor::zeros({1, n})));
}

CORA_FROM_NUMBERS SpectraShadow SpectraShadow::inf(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_dimension(ClassId::spectra_shadow, n);
    }

    // 1. the row 0 x <= 1
    return SpectraShadow(priv_rows(Tensor({1.0}), Tensor::zeros({1, n})));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
