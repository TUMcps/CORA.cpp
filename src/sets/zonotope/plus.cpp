// plus - the Minkowski sum of a zonotope with a zonotope, an interval or a point
//
// Syntax:
//           Zres = Z.plus(Z2);
//           Zres = Z.plus(I);
//           Zres = Z.plus(v);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           I - an interval of dimension n
//           v - a point (..., n)
//
// Outputs:
//           Zres - the sum: center c + c2, the generators of both; a point shifts the center
//
// See also: linear_map, linear_combination
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/plus.m
// CORA: matrixSet/@matZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Points ------------------------------------------------------------------------------------------

/// Whether v is a point (..., elem...) of Z: its last axes are the shape of Z's elements.
bool aux_is_point(const Tensor &v, const Zonotope &Z) {
    if (v.numel() == 1) {
        return true; // one number for every entry
    }
    const Shape elem = Z.elem_shape();
    if (v.ndim() < elem.size()) {
        return false;
    }
    for (int64_t i = 0; i < elem.size(); ++i) {
        if (v.size(int(v.ndim() - elem.size() + i)) != elem[i]) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::plus are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, int64_t elem_rank) {
    if (self.tensor_elements() && Z2.tensor_elements() && Z2.dim() != self.dim()) {
        return; // two shapes, which broadcast_shape checks
    }
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(Z2.elem_rank() == elem_rank && Z2.elem_shape() == self.elem_shape())) {
        CORA_FAIL(Error::dimension_mismatch, "the elements differ in shape, " +
                                                 shape_text(self.elem_shape()) + " and " +
                                                 shape_text(Z2.elem_shape()));
    }
}

/// Raises if the inputs of Zonotope::plus are wrong.
void aux_check_inputs(const Zonotope &self, int64_t elem_rank, const Interval &I) {
    if (self.tensor_elements() && I.tensor_elements() && I.dim() != self.dim()) {
        return; // two shapes, which broadcast_shape checks
    }
    priv_check_box(self, I, elem_rank == 1);
}

/// Raises if the inputs of Zonotope::plus are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &v) {
    if (!(aux_is_point(v, self) ||
          (self.tensor_elements() && aux_is_point(self.broadcast_operand(v), self)))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the point must be (..., ") +
                                                 shape_text(self.elem_shape()).substr(1) +
                                                 ", got the shape " + shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): a hot path, the shapes of the generators in an aux_ helper cost 5 %
Zonotope Zonotope::plus(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, elem_rank_);
    }

    // 1. tensors: see sum_of_tensors; the sum of vectors below is built in place
    if (tensor_elements() || Z2.tensor_elements()) {
        return sum_of_tensors(Z2);
    }

    // 2. center: the batch dims broadcast
    const Tensor c = c_ + Z2.center();
    // 3. the axis the generators join along
    const int64_t axis = c.ndim() - elem_rank_;
    // 4. generators broadcast to the batch of the sum
    const auto widen = [&](const Tensor &G) {
        Shape s;
        for (int64_t i = 0; i < axis; ++i) {
            s.push_back(c.shape()[i]);
        }
        for (int64_t i = G.ndim() - elem_rank_ - 1; i < G.ndim(); ++i) {
            s.push_back(G.shape()[i]);
        }
        return G.shape() == s ? G : G.broadcast_to(s);
    };
    // 5. zonotope: the generators of both
    return {elem_rank_, c, Tensor::concat({widen(G_), widen(Z2.generators())}, int(axis)),
            // with identifiers, the second set adds new factors
            id_ || Z2.id_ ? priv_joined_list(*this, Z2) : nullptr};
}

Zonotope Zonotope::shifted_tensors(const Tensor &p) const {
    // check inputs
    InputChecks checks;

    // 1. the set shifted by the point with the axes of the elements
    return with_shape_of(priv_keep_ids({elem_rank_, c_ + broadcast_operand(p), G_}, *this), *this);
}

Zonotope Zonotope::sum_of_tensors(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;

    // 1. elements of two shapes broadcast, each generator as a whole
    const std::optional<Shape> full = broadcast_shape(Z2);
    const auto vectors = [&full](const Zonotope &Z) -> Zonotope {
        // a generator broadcasts as a whole, so each keeps its identifier
        return full ? priv_keep_ids(
                          {Z.broadcast_elements(Z.c_, *full), Z.broadcast_elements(Z.G_, *full)}, Z)
                    : with_tensor_shape(Z, {});
    };
    // 2. the sum of the vectors
    Zonotope S = vectors(*this).plus(vectors(Z2));
    // 3. with the shape of both, or that of the one that holds tensors
    if (full) {
        S.set_tensor_shape(*full);
    } else {
        S.share_tensor_shape(Z2);
        S.share_tensor_shape(*this);
    }
    // 4. the sum
    return S;
}

Zonotope Zonotope::sum_of_tensors(const Interval &I) const {
    // check inputs
    InputChecks checks;

    // 1. elements of two shapes: the interval as a zonotope, whose generators broadcast
    if (broadcast_shape(I)) {
        return plus(I.zonotope());
    }
    // 2. else the sum of the vectors
    Zonotope S = with_tensor_shape(*this, {}).plus(with_tensor_shape(I, {}));
    // 3. with the shape of the one that holds tensors
    S.share_tensor_shape(I);
    S.share_tensor_shape(*this);
    return S;
}

Zonotope Zonotope::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, I);
    }

    // 1. tensors: see sum_of_tensors
    if (tensor_elements() || I.tensor_elements()) {
        return sum_of_tensors(I);
    }
    // 2. the interval as a zonotope: its center, and its radius as one generator per axis
    return priv_lead_ids(
        {c_ + I.center(), Tensor::concat({G_, I.half_width().expand_dims(-1).diag()}, -2)}, *this);
}

Set Zonotope::translate_impl(const Tensor &v) const { return *this + v; }

Zonotope Zonotope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. tensors: a point with the axes of the elements
    if (tensor_elements()) {
        return shifted_tensors(v);
    }
    // 2. zonotope: shifted center
    return priv_keep_ids({elem_rank_, c_ + v, G_}, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
