// prob_zonotope - the constructors of a probabilistic zonotope, checked
//
//           P = {N(mu, Sigma) | mu in Z}
//
// The zonotope Z of the possible means is one vector zonotope, not a batch. The probabilistic
// generators g (q, n), one per row, give the covariance Sigma = g' g (CORA computes g g' of its
// columns through an eigendecomposition, the same matrix in exact arithmetic); from_covariance
// takes Sigma itself, which must be symmetric and positive semidefinite up to the repository
// tolerance (relative to its largest eigenvalue). All entries and gamma are finite, gamma is
// nonnegative.
//
// Syntax:
//           ProbZonotope P(Z, g);
//           ProbZonotope P(Z, g, gamma);
//           ProbZonotope P = ProbZonotope::from_covariance(Z, Sigma);
//           ProbZonotope P = ProbZonotope::from_covariance(Z, Sigma, gamma);
//
// Inputs:
//           Z - the zonotope of the possible means, of dimension n, not a batch
//           g - probabilistic generators (q, n), one per row, finite
//           Sigma - covariance (n, n), symmetric and positive semidefinite
//           gamma - the m of the m-sigma bound of the conversions, finite and nonnegative;
//             optional, default 2
//
// Outputs:
//           P - the probabilistic zonotope of the means Z and the covariance g' g, or Sigma
//
// See also: generators, sigma, mean

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/probZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv_finite.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless Z is one vector zonotope of a dimension n >= 1 with finite entries, and gamma is
/// a finite, nonnegative m.
void aux_check_means(const Zonotope &Z, double gamma) {
    if (!(Z.elem_rank() == 1 && Z.center().ndim() == 1 && Z.dim() >= 1)) {
        CORA_FAIL(Error::wrong_value, "the means must be one vector zonotope of dimension n >= 1, "
                                      "not a batch, got the center of the shape " +
                                          shape_text(Z.center().shape()));
    }
    if (!(priv_finite(Z.center()) && priv_finite(Z.generators()))) {
        CORA_FAIL(Error::wrong_value, std::string("the zonotope of the means must be finite"));
    }
    if (!(std::isfinite(gamma) && gamma >= 0.0)) {
        CORA_FAIL(Error::wrong_value,
                  "gamma must be finite and nonnegative, got " + std::to_string(gamma));
    }
}

/// Raises unless g is a finite matrix (q, n) of the dimension of Z.
void aux_check_inputs(const Zonotope &Z, const Tensor &g, double gamma) {
    aux_check_means(Z, gamma);
    if (!(g.defined() && g.ndim() == 2 && g.size(1) == Z.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the probabilistic generators must be a matrix (q, " + std::to_string(Z.dim()) +
                      "), one per row, got the shape " +
                      (g.defined() ? shape_text(g.shape()) : std::string("none")));
    }
    if (!(priv_finite(g))) {
        CORA_FAIL(Error::wrong_value, std::string("the probabilistic generators must be finite"));
    }
}

/// Raises unless Sigma is a finite, symmetric, positive semidefinite matrix (n, n).
void aux_check_covariance(const Zonotope &Z, const Tensor &Sigma, double gamma) {
    aux_check_means(Z, gamma);
    if (!(Sigma.defined() && Sigma.ndim() == 2 && Sigma.size(0) == Z.dim() &&
          Sigma.size(1) == Z.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the covariance must be a matrix (" + std::to_string(Z.dim()) + ", " +
                      std::to_string(Z.dim()) + "), got the shape " +
                      (Sigma.defined() ? shape_text(Sigma.shape()) : std::string("none")));
    }
    if (!(priv_finite(Sigma) && within_tol(Sigma, Sigma.matrix_transpose()).min().item() == 1.0)) {
        CORA_FAIL(Error::wrong_value, std::string("the covariance must be finite and symmetric"));
    }
    // the eigenvalues are nonnegative up to the tolerance relative to the largest
    const Tensor W = Sigma.eigh().first;
    const double low = W.min().item(), high = std::max(W.max().item(), 1.0);
    if (!(low >= -resolve_tol(std::nullopt, Sigma.dtype()) * high)) {
        CORA_FAIL(Error::wrong_value, "the covariance must be positive semidefinite, its least "
                                      "eigenvalue is " +
                                          std::to_string(low));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

ProbZonotope::ProbZonotope(Unchecked, Zonotope Z, Tensor Sigma, double gamma)
    : Z_(std::move(Z)), Sigma_(std::move(Sigma)), gamma_(gamma) {}

ProbZonotope::ProbZonotope(const Zonotope &Z, const Tensor &g, double gamma)
    : Z_(Z), gamma_(gamma) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, g, gamma);
    }

    // 1. covariance: the product g' g of the generators, one per row
    Sigma_ = g.matrix_transpose().matmul(g);
}

ProbZonotope ProbZonotope::from_covariance(const Zonotope &Z, const Tensor &Sigma, double gamma) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_covariance(Z, Sigma, gamma);
    }

    // 1. the parts as they are
    return {Unchecked{}, Z, Sigma, gamma};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
