// split - the halves of the box around a polynomial zonotope
//
// The set is enclosed by the box of its zonotope enclosure (zonotope, then Zonotope::split), which
// is cut at its center along coordinate dim: the two halves have the
// centers c -+ r_dim e_dim / 2 and the half-width r_dim / 2 along dim. Each half is returned as a
// polynomial zonotope with one dependent generator per coordinate on new factors. The halves
// cover the set; they are boxes, so the dependency of the factors is lost. Without dim, the
// halves along every coordinate are returned.
//
// Syntax:
//           pieces = pZ.split();
//           [S1, S2] = pZ.split(dim);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           dim - the coordinate to cut, 0-based, below n (Error::wrong_value otherwise)
//
// Outputs:
//           pieces - the n pairs of halves, one per coordinate
//           S1 - the half below the center along dim
//           S2 - the half above the center along dim
//
// Guarantee: outer
//
// See also: split_dep_factor, split_longest_gen, Zonotope::split

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include "sets/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the coordinate is not one of the set.
void aux_check_inputs(const PolyZonotope &S, int64_t dim) {
    if (!(dim >= 0 && dim < S.dim())) {
        CORA_FAIL(Error::wrong_value,
                  "the coordinate " + std::to_string(dim) + " is not one of the set");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<PolyZonotope, PolyZonotope> PolyZonotope::split(int64_t dim) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dim);
    }

    // 1. the halves of the box of the zonotope enclosure along the coordinate
    const auto [Z1, Z2] = priv_zonotope(*this).split(dim);
    // 2. as polynomial zonotopes on new factors
    return {PolyZonotope(Z1), PolyZonotope(Z2)};
}

std::vector<std::pair<PolyZonotope, PolyZonotope>> PolyZonotope::split() const {
    // check inputs
    InputChecks checks;

    // 1. the list of the pairs
    std::vector<std::pair<PolyZonotope, PolyZonotope>> pieces;
    pieces.reserve(std::size_t(dim()));
    // 2. one pair per coordinate
    for (int64_t i = 0; i < dim(); ++i) {
        pieces.push_back(split(i));
    }
    // 3. the pairs
    return pieces;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
