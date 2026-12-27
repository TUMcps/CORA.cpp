// affine - the interval as affine models
//
// Each coordinate of a bounded interval as a model of order 1 over one variable of its own
// (Taylm::affine): affine arithmetic.
//
// Syntax:
//           std::vector<Taylm> x = I.affine();
//
// Inputs:
//           I - a bounded interval, not a batch
//
// Outputs:
//           x - one model per coordinate
//
// Guarantee: outer
//
// See also: Taylm::affine

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/affine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Interval::affine() const {
    // check inputs
    InputChecks checks;

    // 1. Taylm::affine checks the bounds
    checks.hand_over();
    // 2. the models of this interval
    return Taylm::affine(*this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
