// hausdorff_distance - the Hausdorff distance of a polynomial zonotope to points, approximated
//
// The set is halved `splits` times along the factor of its longest generator, giving 2^splits
// parts (a set without dependent generator is not split); the vertices of the zonotope enclosures
// of the parts are the points whose distance to the cloud is taken: the result is the largest over
// these vertices of the distance to the nearest point of the cloud. This approximates the largest
// distance of a point of the set to the cloud, neither above nor below it (the distance to a finite
// set is not convex, so the vertices need not be the farthest points); the distance of the cloud to
// the set is not taken (as in CORA).
//
// Syntax:
//           double d = P.hausdorff_distance(points);
//           double d = P.hausdorff_distance(points, splits);
//
// Inputs:
//           P - a polynomial zonotope of dimension n
//           points - the cloud (N, n), one point per row, N at least 1
//           splits - how often the set is halved; optional, default 4, at least 0
//
// Outputs:
//           d - the largest distance of a vertex of the enclosures to the cloud
//
// See also: split_longest_gen, zonotope, vertices

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Parts -------------------------------------------------------------------------------------------

/// The parts of the set after splitting every part along its longest generator `splits` times (a
/// part without dependent generator stays whole).
std::vector<PolyZonotope> aux_parts(const PolyZonotope &P, int64_t splits) {
    std::vector<PolyZonotope> parts{P};
    for (int64_t i = 0; i < splits; ++i) {
        std::vector<PolyZonotope> halves;
        for (const PolyZonotope &part : parts) {
            // a part without dependent generator cannot be split
            if (part.num_dependent() == 0) {
                halves.push_back(part);
                continue;
            }
            auto [first, second] = part.split_longest_gen();
            halves.push_back(std::move(first));
            halves.push_back(std::move(second));
        }
        parts = std::move(halves);
    }
    return parts;
}

/// The distance of the vertex v (n) to the nearest point of the cloud (N, n).
double aux_nearest(const Tensor &cloud, const Tensor &v) {
    const Tensor difference = cloud - v.expand_dims(0);
    return difference.square().sum(1).min().sqrt().item();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::hausdorff_distance are wrong.
void aux_check_inputs(const PolyZonotope &self, const Tensor &points, int64_t splits) {
    if (!(points.defined() && points.ndim() == 2 && points.size(0) >= 1 &&
          points.size(1) == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points must be (N, " + std::to_string(self.dim()) + ") with N at least 1");
    }
    if (!(splits >= 0)) {
        CORA_FAIL(Error::wrong_value, "splits must be nonnegative, got " + std::to_string(splits));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double PolyZonotope::hausdorff_distance(const Tensor &points, int64_t splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, points, splits);
    }

    // 1. the parts of the set
    double largest = 0.0;
    // 2. the vertices of the zonotope of every part, and their distance to the cloud
    for (const PolyZonotope &part : aux_parts(*this, splits)) {
        const Tensor V = priv_zonotope(part).vertices();
        for (int64_t i = 0; i < V.size(0); ++i) {
            largest = std::max(largest, aux_nearest(points, V.slice(0, i, i + 1).reshape({dim()})));
        }
    }
    // 3. the largest
    return largest;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
