// split - a constrained zonotope cut into two that cover it
//
// The pieces are the intersections of the set with the two halves of its interval enclosure cut at
// the middle (inf + sup) / 2 of coordinate N. Without N the result has one pair per coordinate. The
// pieces cover the set and are exact up to the linear programs of the interval enclosure. An empty
// set is Error::empty_set. Not a batch.
//
// Syntax:
//           [cZ1, cZ2] = cz.split(N);
//           pieces = cz.split();
//
// Inputs:
//           cz - constrained zonotope of dimension n, not empty
//           N - a coordinate of the interval enclosure of the set, 0-based
//
// Outputs:
//           cZ1 - the piece below the middle of coordinate N
//           cZ2 - the piece above the middle of coordinate N
//           pieces - the pair (cZ1, cZ2) of every coordinate
//
// See also: interval, intersect, Zonotope::split

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/cont_set/private/priv_coordinate.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the split is refused: a batch, or an empty set.
void aux_check_inputs(const ConZonotope &cz) {
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  std::string("split: it supports a single set, not a batch"));
    }
    if (priv_is_empty(priv_host_con_zonotope(cz))) {
        CORA_FAIL(Error::empty_set, std::string("split: the set is empty"));
    }
}

/// The set intersected with the two halves of the interval I at the middle of coordinate d
/// (Interval::split).
std::pair<ConZonotope, ConZonotope> aux_split_dim(const ConZonotope &cz, const Interval &I,
                                                  int64_t d) {
    const auto [lower, upper] = I.split(d);
    return {cz.intersect(lower), cz.intersect(upper)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::split are wrong.
void aux_check_inputs(const ConZonotope &self, int64_t N) {
    priv_check_coordinate(N, self.dim(), "split");
    aux_check_inputs(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<ConZonotope, ConZonotope> ConZonotope::split(int64_t N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N);
    }

    // 1. split along the dimension
    return aux_split_dim(*this, interval(), N);
}

std::vector<std::pair<ConZonotope, ConZonotope>> ConZonotope::split() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the interval
    const Interval I = interval();
    // 2. the pieces
    std::vector<std::pair<ConZonotope, ConZonotope>> pieces;
    // 3. room for every dimension
    pieces.reserve(std::size_t(dim()));
    // 4. one split per dimension
    for (int64_t d = 0; d < dim(); ++d) {
        pieces.push_back(aux_split_dim(*this, I, d));
    }
    // 5. all pieces
    return pieces;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
