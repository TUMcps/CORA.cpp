// matrix_power - the power of a square matrix zonotope, every product a matrix zonotope product
//
//           A^k = ((A A) A) ... with k factors,   A^1 = A,   A^0 = I
//
// The result encloses the k-th power of every matrix of A; each product is Zonotope::matmul. Raises
// Error::dimension_mismatch if A is not square, Error::wrong_value if k is negative.
//
// Syntax:
//           Zonotope P = mat_exp::matrix_power(A, k);
//           Polytope Q = mat_exp::matrix_power(P, k);
//
// Inputs:
//           A - a matrix zonotope with center (batch..., n, n), a square set
//           k - the exponent, a nonnegative integer
//           P - a square matrix polytope, for its form (mat_exp/polytope)
//
// Outputs:
//           P - the power as a matrix zonotope
//
// See also: powers, Zonotope::matmul

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/mpower.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <cstdint>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of matrix_power are wrong.
void aux_check_inputs(const Zonotope &A, int64_t exponent) {
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix zonotope must be square, got the shape " +
                                                 shape_text(A.center().shape()));
    }
    if (!(exponent >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the exponent must be nonnegative, got " + std::to_string(exponent));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope mat_exp::matrix_power(const Zonotope &A, int64_t exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, exponent);
    }

    // 1. the identity for the power zero
    if (exponent == 0) {
        return Zonotope::matrix(A.center().eye_like(A.center().size(-2)) + A.center().zeros_like(),
                                priv_no_generators(A.center()));
    }
    // 2. the power by repeated products
    Zonotope P = A;
    // 3. each product with A
    for (int64_t i = 2; i <= exponent; ++i) {
        P = P.matmul(A);
    }
    // 4. the power
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
