// project - the projection of a probabilistic zonotope onto some dimensions
//
// The means are projected and the covariance keeps the rows and columns of the dimensions: the
// laws of the projected points.
//
// Syntax:
//           R = P.project(dims);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           dims - the dimensions to keep, 0-based, in the order of the result, at least one
//
// Outputs:
//           R - the projected probabilistic zonotope
//
// Guarantee: exact
//
// See also: linear_map

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless dims is a nonempty list of dimensions in 0..n-1.
void aux_check_inputs(const std::vector<int64_t> &dims, int64_t n) {
    if (!(!dims.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("dims must name at least one dimension"));
    }
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < n)) {
            CORA_FAIL(Error::wrong_value, "the dimension " + std::to_string(d) + " is outside 0.." +
                                              std::to_string(n - 1) + " (dimensions are 0-based)");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::project(const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dims, dim());
    }

    // 1. the covariance of the kept dimensions: their rows, then their columns
    const Tensor Sigma = Sigma_.take(dims, 0).take(dims, 1);
    // 2. result: the projected means
    return {Unchecked{}, Z_.project(dims).as<Zonotope>(), Sigma, gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
