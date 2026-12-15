// affine - affine arithmetic: the Taylor models of order 1 of an interval
//
//           x_i = mid_i + rad_i a_i + [rl, ru]
//
// Affine arithmetic is the Taylor model of order 1: the coordinates of the interval are their
// centers plus their radii times one variable each, and every product, quotient and elementary
// function keeps the part of order 1 and moves the rest into the remainder, the error term of
// affine arithmetic. The models are those of Taylm::from_interval(I, 1); the operations are those
// of Taylm. The bounds "linQuad" and "bernstein" are of no use on them: their polynomial is linear.
//
// Syntax:
//           x = Taylm::affine(I);
//
// Inputs:
//           I - a bounded interval of dimension n, not empty and not a batch (Error::wrong_value)
//
// Outputs:
//           x - one model of order 1 per coordinate, over n variables
//
// Guarantee: exact
//
// See also: from_interval, interval
//
// References:
//    [1] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@affine/affine.m
// CORALean: ContSet/Conversion/Real/Theorems/IntervalTaylmExact.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::affine are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(I.is_bounded().all() && !I.is_empty() && I.elem_rank() == 1 && I.inf().ndim() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must be one bounded interval"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::affine(const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. the models of the interval, of order 1
    return from_interval(I, 1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
