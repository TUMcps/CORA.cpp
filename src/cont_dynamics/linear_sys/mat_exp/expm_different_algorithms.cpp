// expm_different_algorithms - the matrix exponential by one of CORA's algorithms, by style
//
// A is square. Style 4 gives the enclosure of expm. Another style is refused (CORA answers []).
// Nothing where expm_taylor_horner_scaling has none.
//
// Syntax:
//           std::optional<Interval> E = mat_exp::expm_different_algorithms(A, N, style);
//           E = mat_exp::expm_different_algorithms(A, N, 2, scaling_exponent);
//
// Inputs:
//           N - the order
//           style - 0, 1, 2 as expm_taylor_horner_scaling, or 4 for expm at step 1
//           scaling_exponent - for style 2
//
// Outputs:
//           E - the enclosure of exp(M) over the set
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
