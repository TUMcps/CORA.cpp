// ball_radius - a bound on the distance of the points of a zonotope from its center
//
// The bound is the smaller of the sum of the lengths of the generators and the 2-norm of the
// half-widths of the interval enclosure of the zonotope.
//
// Syntax:
//           r = Z.ball_radius();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           r - the bound (batch...): every point of Z lies within r of the center
//
// See also: generator_length, interval, norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      03-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises for a matrix zonotope.
void aux_check_vectors(int64_t elem_rank) {
    if (elem_rank == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::ball_radius() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_vectors(elem_rank_);
    }

    // 1. the generators' total length bounds the radius
    const Tensor lengths = G_.vector_norm(Tensor::Norm::two, -1).sum(-1);
    // 2. so does the diagonal of the interval enclosure
    const Tensor box = interval().half_width().vector_norm(Tensor::Norm::two, -1);
    // 3. radius: the smaller bound
    return lengths.minimum(box);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
