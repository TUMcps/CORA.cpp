// enclose_many - a box, oriented along a direction, around many zonotopes
//
// The first axis of the frame is the direction, the other axes are standard axes (the one most
// aligned with the direction is left out). Each zonotope is reduced to order 1 first (Girard).
//
// Syntax:
//           [Zenclose, rot_inv] = Zonotope::enclose_many(Zs, direction);
//
// Inputs:
//           Zs - zonotopes of one dimension n
//           direction - a nonzero vector (n)
//
// Outputs:
//           Zenclose - the smallest box in the frame of the direction that contains every zonotope,
//             as a zonotope
//           rot_inv - the inverse of that frame (n, n)
//
// See also: enclose, reduce

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/encloseMany.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

// Steps -------------------------------------------------------------------------------------------

/// The frame of the direction (n): the direction, then the standard axes by growing alignment,
/// without the last; an orthonormal-like n x n matrix.
Tensor aux_frame(const Tensor &direction, int64_t n) {
    const Tensor column = direction.expand_dims(-1);
    const Tensor length = column.vector_norm(Tensor::Norm::two, -2, true);
    const Tensor new_gen = column.divide(length);
    const Tensor order = new_gen.abs().reshape({n}).argsort();
    const Tensor axes = new_gen.eye_like(n).take(order.slice(0, 0, n - 1), -1);
    return Tensor::concat({new_gen, axes}, -1);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::enclose_many are wrong.
void aux_check_inputs(const std::vector<Zonotope> &Zs, const Tensor &direction) {
    if (!(!Zs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("enclose_many: at least one zonotope is needed"));
    }
    const int64_t n = Zs.front().dim();
    if (!(is_vector(direction, n) && direction.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "enclose_many: the direction must be a vector (" +
                                                 std::to_string(n) + "), got the shape " +
                                                 shape_text(direction.shape()));
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.dim() == n && Z.center().ndim() == 1)) {
            CORA_FAIL(Error::dimension_mismatch,
                      "enclose_many: the zonotopes must be single sets of one dimension, " +
                          std::to_string(n));
        }
    }
    const Tensor length = direction.expand_dims(-1).vector_norm(Tensor::Norm::two, -2, true);
    if (!(length.detach().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("enclose_many: the direction must not be zero"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Tensor> Zonotope::enclose_many(const std::vector<Zonotope> &Zs,
                                                   const Tensor &direction) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Zs, direction);
    }

    // 1. rotation: a frame built from the direction
    const Tensor rotation = aux_frame(direction, Zs.front().dim());
    // 2. its inverse
    const Tensor rotation_inverse = rotation.inv();
    // 3. the box around the cells in that frame
    std::optional<Interval> hull;
    // 4. widen it by the box of each cell
    for (const Zonotope &Z : Zs) {
        const Interval box = Z.reduce(1).linear_map(rotation_inverse).interval();
        hull =
            hull ? Interval(hull->inf().minimum(box.inf()), hull->sup().maximum(box.sup())) : box;
    }
    // 5. zonotope: the box rotated back, and the frame
    return {hull->zonotope().linear_map(rotation), rotation_inverse};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
