// expm_mixed - the matrix exponential of a matrix zonotope in two parts, as CORA's expmMixed
//
// The step is r; R is a matrix zonotope. The rest is for the interval matrix around A, continued
// from the box of A times the power of the intermediate order. The result also holds the powers
// of both parts and the remainder box.
//
// Syntax:
//           auto R = mat_exp::expm_mixed(A, r, intermediate_order, max_order);
//           auto R = mat_exp::expm_mixed(A_zonotope, r, intermediate_order, max_order);
//
// Inputs:
//           r - the step, positive
//           intermediate_order - where the first part ends, at least 2;
//           max_order - the order of the series, nonnegative;  A is square
//           A_zonotope - a zonotope
//
// Outputs:
//           R - enclosure: I + M + M^2 / 2 with dependent terms at step r, plus terms to order k
//           enclosure_rest - the series from the next order to max_order with the remainder
//
// See also: expm, dependent_terms, mat_exp::expm

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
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

/// Raises if the inputs of expm_mixed are wrong.
void aux_check_inputs(const Zonotope &A, double r, int64_t intermediate_order, int64_t max_order) {
    if (!(A.center().size(-2) == A.center().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm_mixed: the matrix zonotope must be square, got the shape " +
                      shape_text(A.center().shape()));
    }
    // CORA asks for a nonnegative step and divides by it, which fails for 0
    if (!(r > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_mixed: the step must be positive, got " + format_number(r));
    }
    if (!(intermediate_order >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_mixed: the intermediate order is too low, give at least 2, got " +
                      std::to_string(intermediate_order));
    }
    if (!(max_order >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "expm_mixed: the order must be nonnegative, got " + std::to_string(max_order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ZonotopeExpmMixedResult
mat_exp::expm_mixed(const Zonotope &A, double r, int64_t intermediate_order, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, r, intermediate_order, max_order);
    }

    // 1. the second order terms
    auto [square, H] = dependent_terms(A * (1.0 / r), r);
    // 2. the powers so far
    std::vector<Zonotope> zonotope_powers{A, square};
    // 3. the sum of the terms so far
    Zonotope first = H;
    // 4. the sum up to the intermediate order
    for (int64_t order = 3; order <= intermediate_order; ++order) {
        zonotope_powers.push_back(zonotope_powers.back() * A);
        first = first + zonotope_powers.back() * (1.0 / priv_factorial(order));
    }
    // 5. the box of the matrix
    const Interval box = A.interval();
    // 6. the next power
    const Interval start = box.matmul(zonotope_powers[intermediate_order - 1].interval());
    // 7. the series continued from the next power
    const mat_exp::ExpmResult rest =
        mat_exp::expm(box, r, max_order, intermediate_order + 1, start);
    // 8. the first part, the rest and the powers
    return {first, rest.enclosure, std::move(zonotope_powers), rest.powers, rest.remainder};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
