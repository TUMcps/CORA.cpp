// expm - the enclosure of the matrix exponential of an interval matrix
//
//           exp(M) in I + [A] + [A]^2 / 2 + sum_{i=3}^{N} [A]^i / i! + [-W, W],   N = max_order
//
// The terms up to order 2 use the dependent terms of [A] / r at the step r, which do not depend on
// r except by rounding; the powers [A]^i come from powers; W = exp(|A|) - sum_{i <= max_order}
// |A|^i / i! is the remainder box of exponential_remainder. With initial_order and initial_power
// the series is continued from initial_power = [A]^initial_order: its terms from that order on,
// with the remainder (the lower ones are the caller's), and r is not used. The result holds the
// powers that were multiplied and the remainder. The file also holds the shared checks
// check_square_order and check_continued_input.
//
// Syntax:
//           mat_exp::ExpmResult R = mat_exp::expm(A);
//           mat_exp::ExpmResult R = mat_exp::expm(A, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm(A, r, max_order);
//           mat_exp::ExpmResult R = mat_exp::expm(A, r, max_order, initial_order, initial_power);
//           Zonotope E = mat_exp::expm(Z);
//           Zonotope E = mat_exp::expm(Z, max_order);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           Z - a matrix zonotope with center (batch..., n, n), a square set
//           max_order - the order of the series, nonnegative; default: 10
//           r - the step of an interval matrix, nonzero; default: 1
//           initial_order - the order of initial_power, nonnegative
//           initial_power - the power [A]^initial_order, an interval matrix (..., n, n)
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
// Errors:
//           Error::dimension_mismatch - A or initial_power is not square, or they differ in size
//           Error::wrong_value - an order is negative, or r is zero
//
// See also: expm_independent, expm_mixed, exponential_remainder, dependent_terms

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/expm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/format.h"

#include <cstdint>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The series from order 2 with the dependent terms of [A] / r at the step r.
mat_exp::ExpmResult aux_dependent_series(const Interval &A, double r, int64_t max_order) {
    const auto [square, H] = mat_exp::dependent_terms(A * (1.0 / r), r);
    return priv_expm_series(A, H, 2, square, 3, max_order);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order) {
    mat_exp::check_square_order("expm", A, max_order);
}

/// Raises if the inputs of expm are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, double r) {
    mat_exp::check_square_order("expm", A, max_order);
    // r divides the matrix
    if (!(r != 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("expm: the step must be nonzero, it divides the matrix"));
    }
}

/// Raises if the inputs of expm are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, int64_t initial_order,
                      const Interval &initial_power) {
    mat_exp::check_continued_input("expm", A, max_order, initial_order, initial_power);
}

/// Raises if the inputs of check_square_order are wrong.
void aux_check_inputs(const Interval &A, const std::string &name, int64_t max_order) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch, name + ": the matrix must be square, got the shape " +
                                                 shape_text(A.inf().shape()));
    }
    if (!(max_order >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  name + ": the order must be nonnegative, got " + std::to_string(max_order));
    }
}

/// Raises if the inputs of check_continued_input are wrong.
void aux_check_inputs(const Interval &A, const Interval &initial_power, const std::string &name,
                      int64_t initial_order, int64_t max_order) {
    // the matrix and the power it continues from are square and of one size
    if (!(A.inf().size(-2) == A.inf().size(-1) &&
          initial_power.inf().size(-2) == A.inf().size(-2) &&
          initial_power.inf().size(-1) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  name + ": the matrix and the initial power must be square of one size, got " +
                      shape_text(A.inf().shape()) + " and " +
                      shape_text(initial_power.inf().shape()));
    }
    if (!(initial_order >= 0 && max_order >= 0)) {
        CORA_FAIL(Error::wrong_value, name + ": the orders must be nonnegative");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

mat_exp::ExpmResult mat_exp::expm(const Interval &A, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order);
    }

    // 1. the series with dependent terms
    return aux_dependent_series(A, 1.0, max_order);
}

mat_exp::ExpmResult mat_exp::expm(const Interval &A, double r, int64_t max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, r);
    }

    // 1. the series with dependent terms at the step r
    return aux_dependent_series(A, r, max_order);
}

// the series continued from a power the caller has computed
mat_exp::ExpmResult mat_exp::expm(const Interval &A, double, int64_t max_order,
                                  int64_t initial_order, const Interval &initial_power) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, initial_order, initial_power);
    }

    // 1. the series continued from the given power
    return priv_expm_continued(A, max_order, initial_order, initial_power);
}

void mat_exp::check_square_order(const std::string &name, const Interval &A, int64_t max_order) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(A, name, max_order);
    }
}

void mat_exp::check_continued_input(const std::string &name, const Interval &A, int64_t max_order,
                                    int64_t initial_order, const Interval &initial_power) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(A, initial_power, name, initial_order, max_order);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
