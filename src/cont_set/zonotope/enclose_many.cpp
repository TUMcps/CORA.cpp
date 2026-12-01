// enclose_many - a box, oriented along a direction, around many zonotopes
//
// The first axis of the frame is the direction, the other axes are standard axes (the one most
// aligned with the direction is left out). CORA reduces each Z with reduce(Z, 'parallelpiped'), a
// method that does not exist and makes CORA fail; CORA.cpp reduces to order 1 (Girard).
//
// Syntax:
//           [Zenclose, rot_inv] = Zonotope::enclose_many(Zs, direction);
//
// Inputs:
//           Zs - zonotopes of one dimension n
//           direction - a nonzero vector (n)
//
// Outputs:
//           Zenclose - the smallest box in the frame of the direction containing every Z
//           rot_inv - the inverse of that frame (n, n)
//
// See also: enclose, reduce

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/encloseMany.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "global/format.h"

#include <optional>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Tensor> Zonotope::enclose_many(const std::vector<Zonotope> &Zs,
                                                   const Tensor &direction) {
    detail::InputChecks checks; // ---
    CORA_CHECK(!Zs.empty(), Error::wrong_value,
               [] { return std::string("enclose_many: at least one zonotope is needed"); });
    const int64_t n = Zs.front().dim();
    CORA_CHECK(is_vector(direction, n) && direction.ndim() == 1, Error::dimension_mismatch, [&] {
        return "enclose_many: the direction must be a vector (" + std::to_string(n) +
               "), got the shape " + shape_text(direction.shape());
    });
    for (const Zonotope &Z : Zs)
        CORA_CHECK(Z.dim() == n && Z.center().ndim() == 1, Error::dimension_mismatch, [&] {
            return "enclose_many: the zonotopes must be single sets of one dimension, " +
                   std::to_string(n);
        });
    // the frame is built from CORA's column of the direction
    const Tensor column = direction.expand_dims(-1);
    const Tensor length = column.vector_norm(Tensor::Norm::two, -2, true);
    CORA_CHECK(length.detach().item() > 0, Error::wrong_value,
               [] { return std::string("enclose_many: the direction must not be zero"); });
    // end of input checks ---

    // the frame: the direction, then the standard axes by growing alignment, without the last
    const Tensor new_gen = column.divide(length);
    const Tensor order = new_gen.abs().reshape({n}).argsort();
    const Tensor axes = new_gen.eye_like(n).take(order.slice(0, 0, n - 1), -1);
    const Tensor rotation = Tensor::concat({new_gen, axes}, -1);
    const Tensor rotation_inverse = rotation.inv();

    // the box around the cells in that frame
    std::optional<Interval> hull;
    for (const Zonotope &Z : Zs) {
        const Interval box = Z.reduce(1).linear_map(rotation_inverse).interval();
        hull =
            hull ? Interval(hull->inf().minimum(box.inf()), hull->sup().maximum(box.sup())) : box;
    }
    return {hull->zonotope().linear_map(rotation), rotation_inverse};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
