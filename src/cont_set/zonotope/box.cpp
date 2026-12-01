// box - the box around a zonotope, as a zonotope, as CORA's zonotope.box
//
// Syntax:
//           Zres = Z.box();
//
// Inputs:
//           -
//
// Outputs:
//           Zres - the center of Z with the n axis generators diag(sum_j |G_ij|): the interval hull
//
// See also: interval, abs

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::box() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(elem_rank_ == 1, Error::not_supported,
               [] { return std::string("box: not for a matrix zonotope"); });
    // end of input checks ---

    // the radius, summed over the generators, as one axis generator per dimension
    return {c_, G_.abs_sum_rows().diag()};
}


} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
