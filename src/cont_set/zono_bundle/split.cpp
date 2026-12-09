// split - the two halves of a zonotope bundle cut at a coordinate
//
// The interval enclosure of the bundle is cut at the middle of the coordinate, and each half of the
// interval is intersected with the bundle, which adds a member. Without a coordinate every
// coordinate is cut. Directional cuts by a halfspace are not available. Not a batch.
//
// Syntax:
//           [left, right] = bundle.split(N);
//           pieces = bundle.split();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch and not empty (Error::empty_set)
//           N - the coordinate to cut, 0-based, in 0..n-1
//
// Outputs:
//           left - the part below the middle of the interval along N
//           right - the part above the middle of the interval along N
//           pieces - the pair (left, right) of every coordinate, a list of n pairs
//
// See also: intersect, ConZonotope::split

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/split.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_coordinate.h"
#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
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
void aux_check_inputs(const ZonoBundle &bundle) {
    if ((bundle.zonotopes().front()).center().expand_dims(-1).ndim() != 2) {
        CORA_FAIL(Error::not_supported,
                  std::string("split: it supports a single set, not a batch"));
    }
    if (priv_bundle_is_empty(bundle)) {
        CORA_FAIL(Error::empty_set, std::string("split: the set is empty"));
    }
}

/// The pieces of the interval I cut at the middle of coordinate d: the lower half has the middle as
/// its upper end there, the upper half as its lower end.
std::pair<ZonoBundle, ZonoBundle> aux_split_dim(const ZonoBundle &bundle, const Interval &I,
                                                int64_t d) {
    const Tensor &lower = I.inf(), &upper = I.sup();
    std::vector<double> unit(std::size_t(bundle.dim()), 0.0);
    unit[std::size_t(d)] = 1.0;
    const Tensor at = Tensor::like(lower, unit, {bundle.dim()});
    const Tensor middle = (lower + upper).multiply(at) * 0.5, keep = at * -1.0 + 1.0;
    const Tensor lower_end = upper.multiply(keep) + middle,
                 upper_start = lower.multiply(keep) + middle;
    return {bundle.intersect(Interval(lower, lower_end)),
            bundle.intersect(Interval(upper_start, upper))};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::split are wrong.
void aux_check_inputs(const ZonoBundle &self, int64_t N) {
    priv_check_coordinate(N, self.dim(), "split");
    aux_check_inputs(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<ZonoBundle, ZonoBundle> ZonoBundle::split(int64_t N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N);
    }

    // 1. the cut of the interval along the coordinate
    return aux_split_dim(*this, interval(), N);
}

std::vector<std::pair<ZonoBundle, ZonoBundle>> ZonoBundle::split() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the pieces
    std::vector<std::pair<ZonoBundle, ZonoBundle>> pieces;
    // 2. room for one result per member
    pieces.reserve(static_cast<std::size_t>(dim()));
    // 3. the pair of each coordinate, each cut from the interval enclosure of the bundle
    for (int64_t d = 0; d < dim(); ++d) {
        pieces.push_back(split(d));
    }
    // 4. the pieces
    return pieces;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
