// generators - the probabilistic generators of a probabilistic zonotope
//
// The covariance is symmetrized, S = (Sigma + Sigma') / 2, and decomposed, S = V diag(w) V'; the
// generators are the columns sqrt(w_i) v_i of V diag(sqrt(w)), here one per row, so that their
// product G' G is S. A negative eigenvalue, which a covariance has only by rounding, counts as 0.
// Any other factor with G' G = S spans the same Gaussian; this one is the eigen root.
//
// Syntax:
//           G = P.generators();
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//
// Outputs:
//           G - the n probabilistic generators (n, n), one per row, in the ascending order of the
//             eigenvalues
//
// See also: sigma, zonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/generators.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ProbZonotope::generators() const {
    // check inputs
    InputChecks checks;

    // 1. the eigenpairs of the symmetric part of the covariance
    const auto [w, V] = ((Sigma_ + Sigma_.matrix_transpose()) * 0.5).eigh();
    // 2. result: row i is sqrt(w_i) v_i', a negative eigenvalue taken as 0
    return V.matrix_transpose().multiply(w.maximum(0.0).sqrt());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
