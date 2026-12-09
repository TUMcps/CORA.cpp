// interval - the range of a Taylor model
//
// The remainder plus, monomial by monomial, the coefficient times the bound of the monomial over
// [-1, 1]^k: [0, 1] for even exponents, [-1, 1] otherwise. The bounds do not cancel between
// monomials, so a - a^2 is bounded by [-2, 1].
//
// Syntax:
//           [lo, hi] = T.bounds();
//           I = T.interval();
//
// Inputs:
//           T - a Taylor model
//
// Outputs:
//           lo - the lower bound of the range
//           hi - the upper bound of the range
//           I - the interval [lo, hi], of dimension 1
//
// See also: evaluate
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.
//    [2] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.
//    [3] K. Makino, M. Berz. "Verified global optimization with Taylor model-based range
//        bounders", 2005.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/taylm/taylm.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <array>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::array<double, 2> Taylm::bounds() const {
    // check inputs
    InputChecks checks;

    // 1. the bounds of the polynomial part
    const std::array<double, 2> p = polynomial_bounds();
    // 2. the remainder widens them
    return {rem_lo_ + p[0], rem_hi_ + p[1]};
}

CORA_FROM_NUMBERS Interval Taylm::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the bounds of the model
    const std::array<double, 2> b = bounds();
    // 2. the interval enclosure of the bounds
    return {Tensor::from_data({b[0]}, {1}), Tensor::from_data({b[1]}, {1})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
