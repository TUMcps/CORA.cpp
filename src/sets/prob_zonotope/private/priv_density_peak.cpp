// priv_density_peak - the peak of the Gaussian density of a covariance
//
// The density of N(mu, Sigma) in n dimensions is largest at its mean, 1 / sqrt((2 pi)^n
// det(Sigma)); det(Sigma) is the product of the eigenvalues of the symmetric part of Sigma. A
// singular covariance has no density: the peak is inf.
//
// Syntax:
//           double f = priv_density_peak(Sigma);
//
// Inputs:
//           Sigma - covariance (n, n), symmetric and positive semidefinite
//
// Outputs:
//           f - the peak of the density; inf if det(Sigma) <= 0
//
// See also: max_density, pyramid, enclosing_probability

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the factor that CORA's max, pyramid and priv_gaussian each write out

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "sets/prob_zonotope/private/priv.h"

#include <cmath>
#include <limits>
#include <numbers>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

double priv_density_peak(const Tensor &Sigma) {
    // 1. the determinant: the product of the eigenvalues of the symmetric part
    const Tensor W = ((Sigma + Sigma.matrix_transpose()) * 0.5).eigh().first;
    const double det = W.prod(0).item();
    // 2. no density without a positive determinant
    if (!(det > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    // 3. result: 1 / sqrt((2 pi)^n det)
    const double n = static_cast<double>(Sigma.size(0));
    return 1.0 / std::sqrt(std::pow(2.0 * std::numbers::pi, n) * det);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
