// rotate - the zonotope turned in the plane of two states
//
// The two rows are multiplied by [cos(angle) -sin(angle); sin(angle) cos(angle)]; the other states
// are unchanged.
//
// Syntax:
//           Zr = Z.rotate(dims, angle);
//
// Inputs:
//           Z - a zonotope of dimension n
//           dims - the two states that span the plane, 0-based, different
//           angle - the angle in radians
//
// Outputs:
//           Zr - the zonotope with the center and every generator rotated on those two rows
//
// See also: linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/rotate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries dims of the rows (..., k, n) turned by R (2, 2), the other entries as they are.
Tensor aux_rotate_rows(const Tensor &M, const Tensor &R, const std::vector<int64_t> &dims) {
    const int64_t n = M.size(-1);
    const Tensor turned = M.take(dims, -1).matmul(R.matrix_transpose());
    std::vector<int64_t> source(n);
    for (int64_t i = 0; i < n; ++i) {
        source[i] = i;
    }
    source[dims[0]] = n;
    source[dims[1]] = n + 1;
    return Tensor::concat({M, turned}, -1).take(source, -1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::rotate are wrong.
void aux_check_inputs(const Zonotope &self, const std::vector<int64_t> &dims, double angle) {
    if (!(dims.size() == 2 && dims[0] != dims[1])) {
        CORA_FAIL(Error::wrong_value, std::string("dims must be two different states"));
    }
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < self.dim())) {
            CORA_FAIL(Error::wrong_value, "the state " + std::to_string(d) + " is not in [0, " +
                                              std::to_string(self.dim()) + ")");
        }
    }
    if (!(!std::isnan(angle))) {
        CORA_FAIL(Error::wrong_value, std::string("the angle must not be NaN"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::rotate(const std::vector<int64_t> &dims, double angle) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dims, angle);
    }

    // 1. cosine and sine of the angle
    const double cosine = std::cos(angle), sine = std::sin(angle);
    // 2. rotation matrix
    const Tensor R = Tensor::like(c_, {cosine, -sine, sine, cosine}, {2, 2});
    // 3. zonotope: center and generators rotated in the plane of the dimensions
    return priv_keep_ids(
        {aux_rotate_rows(c_.expand_dims(-2), R, dims).squeeze(-2), aux_rotate_rows(G_, R, dims)},
        *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
