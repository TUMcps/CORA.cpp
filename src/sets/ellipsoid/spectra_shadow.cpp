// spectra_shadow - the spectrahedral shadow of an ellipsoid
//
// The Schur complement [1, (x - q)'; x - q, Q] >= 0, which also holds for a singular Q.
//
// Syntax:
//           SpectraShadow S = E.spectra_shadow();
//
// Inputs:
//           E - an ellipsoid of dimension n, not a batch
//
// Outputs:
//           S - the same set
//
// Guarantee: exact
//
// See also: SpectraShadow::SpectraShadow
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex optimization", Cambridge University Press, 2004,
//        appendix A.5.5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@ellipsoid/spectraShadow.m
// CORALean: ContSet/Conversion/Float/Operations/Ellipsoid_to_SpectraShadow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>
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

SpectraShadow Ellipsoid::spectra_shadow() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(q());
    }

    // 1. the empty ellipsoid
    if (is_empty()) {
        return SpectraShadow::empty(dim());
    }
    // 2. the first column x - q as -q and the unit vectors, (n + 1, n, 1)
    const int64_t n = dim();
    const Tensor column =
        Tensor::concat({priv_negated(q().expand_dims(0)), q().eye_like(n)}, 0).expand_dims(-1);
    // 3. the diagonal blocks 1 and Q of the constant matrix, 0 of the others
    const Tensor corner =
        Tensor::concat({q().full_like({1, 1, 1}, 1.0), q().zeros_like({n, 1, 1})}, 0);
    const Tensor block = Tensor::concat({Q().expand_dims(0), q().zeros_like({n, n, n})}, 0);
    // 4. all together, in the point itself
    return SpectraShadow(Tensor::concat({Tensor::concat({corner, column.matrix_transpose()}, 2),
                                         Tensor::concat({column, block}, 2)},
                                        1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
