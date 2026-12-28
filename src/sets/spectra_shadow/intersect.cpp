// intersect - the intersection of two spectrahedral shadows
//
// A new point z is tied to c1 + G1' beta1 of the first set and to c2 + G2' beta2 of the second one,
// by two rows per dimension each, next to both inequalities.
//
// Syntax:
//           SpectraShadow R = S1.intersect(S2);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of dimension n
//
// Outputs:
//           R - the intersection, with the variables (beta1, beta2, z)
//
// Guarantee: exact
//
// See also: cart_prod

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/and_.m
// CORALean: ContSet/SpectraShadow/Float/Operations/Inter.lean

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

SpectraShadow SpectraShadow::intersect(const SpectraShadow &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), S.dim());
    }

    // 1. the sizes and the coefficients of z
    const int64_t n = dim(), m1 = num_generators(), m2 = S.num_generators();
    const Tensor E = c_.eye_like(n);
    // 2. the rows G1' beta1 - z = -c1 and G2' beta2 - z = -c2 in beta1, beta2 and z
    const Tensor R1 = Tensor::concat({G_.matrix_transpose(), c_.zeros_like({n, m2}), E * -1.0}, 1);
    const Tensor R2 =
        Tensor::concat({c_.zeros_like({n, m1}), S.G_.matrix_transpose(), E * -1.0}, 1);
    // 3. both inequalities and the rows
    const Tensor A =
        priv_blocks({priv_with_variables(A_, 0, m2 + n), priv_with_variables(S.A_, m1, n),
                     priv_equalities(priv_negated(c_), R1),
                     priv_equalities(priv_negated(S.c_), R2)});
    // 4. the point z
    return SpectraShadow(A, c_.zeros_like(), Tensor::concat({c_.zeros_like({m1 + m2, n}), E}, 0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
