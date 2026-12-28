// cart_prod - the Cartesian product of two spectrahedral shadows
//
// Both inequalities hold together, each in variables of its own.
//
// Syntax:
//           SpectraShadow R = S1.cart_prod(S2);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of any dimension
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
// CORA: contSet/@spectraShadow/cartProd_.m
// CORALean: ContSet/SpectraShadow/Float/Operations/CartProd.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::cart_prod(const SpectraShadow &S) const {
    // check inputs
    InputChecks checks;

    // 1. both inequalities, in the variables of both sets
    const int64_t m1 = num_generators(), m2 = S.num_generators();
    const Tensor A =
        priv_blocks({priv_with_variables(A_, 0, m2), priv_with_variables(S.A_, m1, 0)});
    // 2. the generators of each set in its dimensions
    const Tensor G = Tensor::concat({Tensor::concat({G_, G_.zeros_like({m1, S.dim()})}, 1),
                                     Tensor::concat({G_.zeros_like({m2, dim()}), S.G_}, 1)},
                                    0);
    // 3. the set
    return SpectraShadow(A, Tensor::concat({c_, S.c_}, 0), G);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
