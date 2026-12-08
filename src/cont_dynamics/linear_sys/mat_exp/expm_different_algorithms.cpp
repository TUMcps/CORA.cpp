// expm_different_algorithms - the exponential of an interval matrix by a chosen algorithm
//
// Style 0, 1 and 2 are those of expm_taylor_horner_scaling; style 4 is the enclosure of expm at the
// step 1. No result where expm_taylor_horner_scaling has none.
//
// Syntax:
//           std::optional<Interval> E = mat_exp::expm_different_algorithms(A, max_order, style);
//           std::optional<Interval> E = mat_exp::expm_different_algorithms(A, max_order, style,
//             scaling_exponent);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           max_order - the order of the series, at least 1 for the styles 1 and 2
//           style - the algorithm, an integer:
//             0   the Taylor series
//             1   Horner's scheme
//             2   Horner's scheme on [A] / 2^p, raised to the power 2^p
//             4   the enclosure of expm at the step 1
//           scaling_exponent - the exponent p of style 2, between 0 and 20; default: 1
//
// Outputs:
//           E - the enclosure of exp(M) for every matrix M of A, or nothing
//
// Errors:
//           Error::dimension_mismatch - A is not square
//           Error::wrong_value - another style, an order that is too small, or p outside 0..20
//
// See also: expm_taylor_horner_scaling, expm

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Ivan Brkan
// CORA: matrixSet/@intervalMatrix/expmDifferentAlgorithms.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_different_algorithms are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, int64_t style,
                      int64_t scaling_exponent) {
    mat_exp::check_series_input(A, max_order, style, scaling_exponent, true);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Interval> mat_exp::expm_different_algorithms(const Interval &A, int64_t max_order,
                                                           int64_t style,
                                                           int64_t scaling_exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, style, scaling_exponent);
    }

    // 1. the interval matrix exponential for style 4
    if (style == 4) {
        return expm(A, 1.0, max_order).enclosure;
    }
    // 2. the Taylor, Horner or scaling algorithm
    return expm_taylor_horner_scaling(A, max_order, style, scaling_exponent);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
