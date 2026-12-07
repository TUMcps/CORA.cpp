// expm_independent_mixed - the matrix exponential of a matrix zonotope, independent powers
//
// The terms to the intermediate order are summed as matrix zonotopes without the dependent terms of
// expm_mixed (exp(A) ~ I + sum A^i / i!); the rest is the interval matrix series of the box around
// the set, continued from the box of A times the power of the intermediate order, with its
// remainder.
//
// Syntax:
//           auto R = mat_exp::expm_independent_mixed(A, intermediate_order, max_order);
//           auto R = mat_exp::expm_independent_mixed(A_zonotope, intermediate_order, max_order);
//
// Inputs:
//           intermediate_order - where the first part ends, at least 1
//           max_order - the order of the series, nonnegative;  A is square
//           A_zonotope - a zonotope
//
// Outputs:
//           R - enclosure: the first part; enclosure_rest: the rest to max_order; powers and
//             powers2 as
//             expm_mixed; remainder the box of the rest
//
// See also: expm_mixed,
//           mat_exp::expm_independent

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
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
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_independent_mixed: the matrix zonotope must be square, got the shape " +
                      shape_text(A.center().shape()));
    }
    if (!(intermediate_order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_independent_mixed: the intermediate order must be at least 1, got " +
                      std::to_string(intermediate_order));
    }
    if (!(max_order >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_independent_mixed: the order must be nonnegative, got " +
                      std::to_string(max_order));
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
