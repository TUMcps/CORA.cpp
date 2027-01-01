// box - the box around a zonotope, as a zonotope
//
// Syntax:
//           Zres = Z.box();
//
// Inputs:
//           Z - a zonotope of dimension n, with center c (batch..., n)
//
// Outputs:
//           Zres - the zonotope with center c and the n axis generators diag(sum_j |G_ij|), the
//             interval hull of Z (batch..., n, n)
//
// See also: interval, abs

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::box are wrong.
void aux_check_inputs(int64_t elem_rank) {
    if (!(elem_rank == 1)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::box() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(elem_rank_);
    }

    // 1. one axis generator per dimension: the radius, summed over the generators
    return with_shape_of(priv_untied({c_, G_.abs_sum_rows().diag()}, has_ids()), *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
