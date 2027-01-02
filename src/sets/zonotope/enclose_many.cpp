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

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/encloseMany.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

/// The frame of a direction and its inverse, both (n, n).
struct Frame {
    Tensor rotation, inverse;
};

/// The frame of the direction (n): the unit direction, then every standard axis but the one along
/// which it is longest (the first such), in order; and the inverse in closed form, whose only
/// nontrivial column is that of the left-out axis, w / g_d with w = (1, -g of the other axes).
Frame aux_frame(const Tensor &direction, int64_t n) {
    const Tensor column = direction.expand_dims(-1);
    const Tensor length = column.vector_norm(Tensor::Norm::two, -2, true);
    const Tensor unit = column.divide(length);
    // the axis left out, and the others
    const std::vector<double> g = unit.detach().data();
    int64_t dropped = 0;
    for (int64_t k = 0; k < n; ++k) {
        if (!(std::abs(g[std::size_t(k)]) <= std::abs(g[std::size_t(dropped)]))) {
            dropped = k;
        }
    }
    std::vector<int64_t> others;
    for (int64_t k = 0; k < n; ++k) {
        if (k != dropped) {
            others.push_back(k);
        }
    }
    const Tensor identity = unit.eye_like(n), axes = identity.take(others, -1);
    // the inverse: the rows of the other axes, and the column w / g_d
    const Tensor w = Tensor::concat({unit.ones_like({1, 1}), unit.take(others, -2).negative()}, -2);
    const Tensor col = w.divide(unit.take({dropped}, -2));
    const Tensor unit_rows = Tensor::concat({unit.zeros_like({1, n}), axes.matrix_transpose()}, -2);
    return {Tensor::concat({unit, axes}, -1),
            unit_rows + col.multiply(identity.take({dropped}, -2))};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::enclose_many are wrong.
void aux_check_inputs(const std::vector<Zonotope> &Zs, const Tensor &direction) {
    if (!(!Zs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("at least one zonotope is needed"));
    }
    const int64_t n = Zs.front().dim();
    if (!(is_vector(direction, n) && direction.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, "the direction must be a vector (" +
                                                 std::to_string(n) + "), got the shape " +
                                                 shape_text(direction.shape()));
    }
    for (const Zonotope &Z : Zs) {
        if (!(Z.dim() == n && Z.center().ndim() == 1)) {
            CORA_FAIL(Error::dimension_mismatch,
                      "the zonotopes must be single sets of one dimension, " + std::to_string(n));
        }
    }
    const Tensor length = direction.expand_dims(-1).vector_norm(Tensor::Norm::two, -2, true);
    if (!(length.detach().item() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the direction must not be zero"));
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
    const Frame frame = aux_frame(direction, Zs.front().dim());
    // 2. its inverse
    const Tensor rotation_inverse = frame.inverse;
    // 3. the box around the cells in that frame
    std::optional<Interval> hull;
    // 4. widen it by the box of each cell
    for (const Zonotope &Z : Zs) {
        const Interval box =
            with_tensor_shape(Z, {}).reduce(1).linear_map(rotation_inverse).interval();
        hull =
            hull ? Interval(hull->inf().minimum(box.inf()), hull->sup().maximum(box.sup())) : box;
    }
    // 5. zonotope: the box rotated back, new factors, and the frame
    const bool tied =
        std::any_of(Zs.begin(), Zs.end(), [](const Zonotope &Z) { return Z.has_ids(); });
    return {priv_untied(hull->zonotope().linear_map(frame.rotation), tied), rotation_inverse};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
