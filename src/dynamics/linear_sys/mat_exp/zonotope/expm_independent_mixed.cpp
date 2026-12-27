// expm_independent_mixed - the exponential of a matrix zonotope in two parts, independent powers
//
//           enclosure = I + sum_{i=1}^{k} A^i / i!
//           enclosure_rest = sum_{i=k+1}^{N} [A]^i / i! + [-W, W],   N = max_order
//
// k is the intermediate order, [A] the box around A. The first part is a matrix zonotope of
// independent products; the rest is the interval matrix series (mat_exp::expm_independent) of the
// box around A, continued from the box of A times the box of A^k, with its remainder. The sum of
// the two parts encloses exp(M) for every M in A. Raises Error::dimension_mismatch if A is not
// square, Error::wrong_value if intermediate_order < 1 or max_order < 0.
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
// See also: expm_mixed, mat_exp::expm_independent

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "global/format.h"

#include <cstddef>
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
void aux_check_inputs(const Zonotope &A, int64_t intermediate_order, int64_t max_order) {
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix zonotope must be square, got the shape " +
                                                 shape_text(A.center().shape()));
    }
    if (!(intermediate_order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the intermediate order must be at least 1, got " +
                                          std::to_string(intermediate_order));
    }
    if (!(max_order >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be nonnegative, got " + std::to_string(max_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ZonotopeExpmMixedResult
mat_exp::expm_independent_mixed(const Zonotope &A, int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, intermediate_order, max_order);
    }

    // 1. the powers up to the intermediate order
    std::vector<Zonotope> zonotope_powers = powers(A, intermediate_order);
    // 2. the sum up to the intermediate order
    Zonotope first = matrix_power(A, 0);
    // 3. the terms of the sum
    for (int64_t order = 1; order <= intermediate_order; ++order) {
        first = first + zonotope_powers[std::size_t(order - 1)] * (1.0 / priv_factorial(order));
    }
    // 4. the box of the matrix
    const Interval box = A.interval();
    // 5. the next power
    const Interval start = box.matmul(zonotope_powers.back().interval());
    // 6. the series continued from the next power
    const mat_exp::ExpmResult rest =
        mat_exp::expm_independent(box, max_order, intermediate_order + 1, start);
    // 7. the first part, the rest and the powers
    return {first, rest.enclosure, std::move(zonotope_powers), rest.powers, rest.remainder};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
