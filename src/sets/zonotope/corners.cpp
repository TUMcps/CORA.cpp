// corners - the corners of a zonotope: c + G s for every sign vector s
//
// The corners contain the vertices, so a convex set holds Z exactly if it holds them; the
// containment tests of other sets ask for them. Not every corner is a vertex (vertices removes the
// inner ones). At most 30 generators: there are 2^h corners.
//
// Syntax:
//           P = Z.corners();
//
// Inputs:
//           Z - a zonotope with center c (..., n) and generators G (..., h, n)
//
// Outputs:
//           P - c + G s for the 2^h sign vectors s in {-1, 1}^h, as rows (..., 2^h, n)
//
// See also: vertices, Capsule::contains, ConZonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA.cpp only: containment tests need only the corners, which MATLAB takes from vertices

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::corners are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (Z.elem_rank() == 2) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
    const int64_t m = Z.nr_generators();
    if (!(m <= 30)) {
        CORA_FAIL(Error::not_supported, std::to_string(m) + " generators give 2^" +
                                            std::to_string(m) +
                                            " corners, at most 30 generators are supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::corners() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. number of generators
    const int64_t m = nr_generators();
    // 2. number of corners
    const int64_t count = int64_t{1} << m;
    // 3. sign j of corner k is bit j of k
    std::vector<double> signs(std::size_t(m * count));
    // 4. fill the signs
    for (int64_t k = 0; k < count; ++k) {
        for (int64_t j = 0; j < m; ++j) {
            signs[k * m + j] = ((k >> j) & 1) ? 1.0 : -1.0;
        }
    }
    // 5. offsets of the corners from the center
    const Tensor rows = Tensor::like(c_, signs, {count, m}).matmul(G_);
    // 6. the corners as rows s' G + c' (..., 2^m, n)
    return c_.expand_dims(-2) + rows;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
