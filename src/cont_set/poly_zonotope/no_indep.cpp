// no_indep - a polynomial zonotope without its independent generators, as CORA's noIndep
//
// The dependent part over the factors alone: a subset of the set.
//
// Syntax:
//           S = pZ.no_indep();
//
// Inputs:
//           -
//
// Outputs:
//           S - the set with GI of no rows
//
// See also: only_id

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/noIndep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/settings.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::no_indep() const {
    // check inputs
    InputChecks checks;

    // 1. the dependent part
    return {c_, G_, GI_.zeros_like({0, dim()}), E_, id_, detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
