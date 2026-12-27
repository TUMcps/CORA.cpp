// expm - the enclosure of the matrix exponential of a matrix zonotope
//
// The enclosure is expm_independent: the powers are independent products, the dependency between
// the factors is not kept. Raises Error::dimension_mismatch if A is not square, Error::wrong_value
// if max_order is negative.
//
// Syntax:
//           mat_exp::ExpmResult R = mat_exp::expm(A);
//           mat_exp::ExpmResult R = mat_exp::expm(A, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm(A, r, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm(A, r, max_order, initial_order, initial_power);
//           Zonotope E = mat_exp::expm(Z, max_order);
//           Polytope E = mat_exp::expm(P, max_order);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           max_order - the order of the series, nonnegative; optional, default: 10
//           r - the step of an interval matrix, nonzero; default: 1
//           initial_order - the order of initial_power, nonnegative
//           initial_power - the power [A]^initial_order, an interval matrix (..., n, n)
//           P - a square matrix polytope, for its form (mat_exp/polytope)
//
// Outputs:
//           R - the result for an interval matrix:
//             R.enclosure - the enclosure of exp(M) for every matrix M of A
//             R.powers - the powers [A]^i that were multiplied, R.powers[k] of order R.first_order
//               + k
//             R.first_order - the order of the first stored power
//             R.remainder - the remainder box
//           E - the enclosure of exp(M) for every matrix M of Z, a matrix zonotope
//
// See also: expm_independent, expm_mixed

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: matrixSet/@matZonotope/expm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_check_expm.h"

#include <cstdint>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Zonotope mat_exp::expm(const Zonotope &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_expm(A, max_order);
    }

    // 1. the series with independent terms
    return expm_independent(A, max_order);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
