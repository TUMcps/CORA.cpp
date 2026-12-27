// expm_independent_mixed - the exponential of an interval matrix in two parts, independent powers
//
//           enclosure = I + sum_{i=1}^{k} [A]^i / i!
//           enclosure_rest = sum_{i=k+1}^{N} [A]^i / i! + [-W, W],   N = max_order
//
// k is the intermediate order. The powers are the interval matrix products of the previous power
// with [A]. The rest is expm_independent continued from [A] [A]^k, the power of order k + 1, with
// its remainder. The sum of the two parts encloses exp(M) for every M in [A]. Raises
// Error::dimension_mismatch if A is not square, Error::wrong_value if intermediate_order < 1 or
// max_order < 0.
//
// Syntax:
//           mat_exp::ExpmMixedResult R = mat_exp::expm_independent_mixed(A, intermediate_order,
//             max_order);
//           mat_exp::ZonotopeExpmMixedResult R = mat_exp::expm_independent_mixed(Z,
//             intermediate_order, max_order);
//           mat_exp::PolytopeExpmMixedResult R = mat_exp::expm_independent_mixed(P,
//             intermediate_order, max_order);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           intermediate_order - where the first part ends, at least 1
//           max_order - the order of the series, nonnegative
//           P - a square matrix polytope, for its form (mat_exp/polytope)
//
// Outputs:
//           R.enclosure - the first part: an interval matrix for A, a matrix zonotope for Z
//           R.enclosure_rest - the rest of the series with the remainder, an interval matrix
//           R.powers - the powers of orders 1 to the intermediate order: interval matrices, or
//             matrix zonotopes
//           R.powers2 - the powers of the second part, interval matrices
//           R.remainder - the remainder box of the second part
//
// See also: expm_independent, expm_mixed, powers

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_independent_mixed are wrong.
void aux_check_inputs(const Interval &A, int64_t intermediate_order, int64_t max_order) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix must be square, got the shape " + shape_text(A.inf().shape()));
    }
    if (!(intermediate_order >= 1 && max_order >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("needs intermediate_order >= 1, max_order >= 0"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmMixedResult
mat_exp::expm_independent_mixed(const Interval &A, int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, intermediate_order, max_order);
    }

    // 1. the powers up to the intermediate order
    std::vector<Interval> pow = powers(A, intermediate_order);
    // 2. the sum up to the intermediate order
    Interval first = priv_identity(A);
    // 3. the terms of the sum
    for (int64_t i = 1; i <= intermediate_order; ++i) {
        first = priv_sum(first, pow[i - 1] * (1.0 / priv_factorial(i)));
    }
    // 4. the series continued from the next power
    const mat_exp::ExpmResult rest = expm_independent(A, max_order, intermediate_order + 1,
                                                      A.matmul(pow[intermediate_order - 1]));
    // 5. the first part, the rest and the powers
    return {first, rest.enclosure, std::move(pow), rest.powers, rest.remainder};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
