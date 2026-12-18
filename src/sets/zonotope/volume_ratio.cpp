// volume_ratio - how much larger a polytope is than a zonotope, in the volume of their projections
//
// The mean over the projections onto the dims consecutive coordinates i, ..., i + dims - 1 (i =
// 0, ..., n - dims) of the dims-th root of the ratio of the volume of the polytope to the volume of
// the zonotope. Not a batch.
//
// Syntax:
//           ratio = Z.volume_ratio(P);
//           ratio = Z.volume_ratio(P, dims);
//
// Inputs:
//           Z - a zonotope of dimension n
//           P - a polytope of dimension n
//           dims - the dimension of the projections, between 1 and n; optional, default n
//
// Outputs:
//           ratio - the mean ratio
//
// See also: volume, project

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/volumeRatio.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::volume_ratio are wrong.
void aux_check_inputs(const Zonotope &Z, const Polytope &P, std::optional<int64_t> dims) {
    if (!(P.dim() == Z.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(Z.dim()) + " and " +
                                                 std::to_string(P.dim()));
    }
    if (dims && !(*dims >= 1 && *dims <= Z.dim())) {
        CORA_FAIL(Error::wrong_value, "dims must be between 1 and " + std::to_string(Z.dim()) +
                                          ", got " + std::to_string(*dims));
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

/// The sum over the projections onto d consecutive coordinates, `steps` of them, of the d-th root
/// of the volume of the polytope's projection over the volume of the zonotope's.
double aux_ratio_sum(const Zonotope &Z, const Polytope &P, int64_t d, int64_t steps) {
    double sum = 0.0;
    for (int64_t i = 0; i < steps; ++i) {
        std::vector<int64_t> projected(static_cast<std::size_t>(d));
        std::iota(projected.begin(), projected.end(), i);
        const Set projection = Z.project(projected);
        const double volume_zonotope = static_cast<const Zonotope &>(*projection).volume().item();
        sum += std::pow(P.project(projected).volume() / volume_zonotope, 1.0 / double(d));
    }
    return sum;
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Zonotope::volume_ratio(const Polytope &P, std::optional<int64_t> dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P, dims);
    }

    // 1. the dimension of the projections, and how many there are
    const int64_t n = dim(), d = dims.value_or(n), steps = n - d + 1;
    // 2. the sum of the ratios of the projections onto the coordinates i, ..., i + d - 1
    const double sum = aux_ratio_sum(*this, P, d, steps);
    // 3. the mean
    return sum / double(steps);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
