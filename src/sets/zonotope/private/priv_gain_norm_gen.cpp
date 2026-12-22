// priv_gain_norm_gen - the gain "normGen" of intersect_strip
//
// Syntax:
//           Tensor L = priv_gain_norm_gen(Z, C, phi);
//
// Inputs:
//           Z - a zonotope with generators G (the columns)
//           C - the strip normals (k, n)
//           phi - the strip half-widths as a column (k, 1)
//
// Outputs:
//           L - the gain G G' C' (C G G' C' + diag(phi^2))^-1 (n, k)
//
// See also: Zonotope::intersect_strip, ConZonotope::intersect_strip
//
// References:
//    [1] V. T. H. Le, C. Stoica, T. Alamo, E. F. Camacho, D. Dumur. "Zonotope-based set-membership
//        estimation for multi-output uncertain systems", ISIC 2013, pp. 212-217.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_gain_norm_gen(const Zonotope &Z, const Tensor &C, const Tensor &phi) {
    // 1. the generators as columns
    const Tensor &G = Z.generators().matrix_transpose();
    // 2. G G' and G G' C'
    const Tensor GG = G.matmul(G.matrix_transpose());
    const Tensor numerator = GG.matmul(C.matrix_transpose());
    // 3. the gain
    const Tensor den = C.matmul(numerator) + phi.square().diag();
    return numerator.matmul(den.inv());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
