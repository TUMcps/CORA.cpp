// linear_map - the image of a probabilistic zonotope under a matrix
//
// M P maps the means by M and the covariance to M Sigma M' [1, Eq. 4]: the laws N(M mu, M Sigma M')
// of the images of the laws of P. CORA's product with an interval matrix is not ported: it maps the
// means by an enclosure but not the covariance (docs/cora-differences.md).
//
// Syntax:
//           R = P.linear_map(M);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           M - matrix (m, n)
//
// Outputs:
//           R - the image, of dimension m
//
// Guarantee: exact
//
// See also: plus, project, operators
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless M is a matrix (m, n) of m >= 1 rows.
void aux_check_inputs(const Tensor &M, int64_t n) {
    if (!(M.ndim() == 2 && M.size(1) == n && M.size(0) >= 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix must be (m, " + std::to_string(n) +
                                                 "), m >= 1, got the shape " +
                                                 shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(M, dim());
    }

    // 1. result: the means map by M, the covariance to M Sigma M'
    return {Unchecked{}, Z_.linear_map(M), M.matmul(Sigma_).matmul(M.matrix_transpose()), gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
