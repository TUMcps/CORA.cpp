// interval - the constructor of an interval, checked, as CORA's interval constructor
//
// Syntax:
//           Interval I(inf, sup);
//           Interval A = Interval::matrix(inf, sup);
//
// Inputs:
//           inf, sup - the bounds of one shape: (..., n) for a box, (..., r, c) for a matrix
//
// Outputs:
//           I - the interval {x | inf <= x <= sup}
//
// See also: generate_random, Zonotope::Zonotope

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <cstdlib>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether inf <= sup everywhere (NaN bounds are left to the caller).
bool aux_ordered(const Tensor &inf, const Tensor &sup) {
    for (const double width : (sup - inf).data()) {
        if (width < 0) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::Interval are wrong.
void aux_check_inputs(const Tensor &inf_, const Tensor &sup_, int elem_rank_) {
    // tensors of one shape with the element axes
    if (!(inf_.defined() && sup_.defined())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Interval: the bounds must be tensors"));
    }
    if (!(inf_.ndim() >= elem_rank_ && inf_.shape() == sup_.shape())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Interval: the bounds must be ") +
                      (elem_rank_ == 1 ? "vectors (..., n)" : "matrices (..., r, c)") +
                      " of one shape, got " + shape_text(inf_.shape()) + " and " +
                      shape_text(sup_.shape()));
    }
    // the bounds must be ordered
    if (!(aux_ordered(inf_, sup_))) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            std::string(
                "Interval: the lower bound exceeds the upper one somewhere; give inf <= sup"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval::Interval(Tensor inf, Tensor sup) : Interval(std::move(inf), std::move(sup), 1, {}) {}

Interval Interval::matrix(Tensor inf, Tensor sup) {
    // 1. the matrix
    return {std::move(inf), std::move(sup), 2, {}};
}

Interval::Interval(Tensor inf, Tensor sup, int elem_rank, EmptyMask empty)
    : ContSet(kClassId, std::move(empty)), inf_(std::move(inf)), sup_(std::move(sup)),
      elem_rank_(elem_rank) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(inf_, sup_, elem_rank_);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
