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

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/plus.m
// CORA: matrixSet/@matZonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(Z2.elem_rank() == elem_rank && Z2.elem_shape() == self.elem_shape())) {
        CORA_FAIL(Error::dimension_mismatch, "plus: the elements differ in shape, " +
                                                 shape_text(self.elem_shape()) + " and " +
                                                 shape_text(Z2.elem_shape()));
    }
}

/// Raises if the inputs of Zonotope::plus are wrong.
void aux_check_inputs(const Zonotope &self, int64_t elem_rank, const Interval &I) {
    priv_check_box(self, I, "plus", elem_rank == 1);
}

/// Raises if the inputs of Zonotope::plus are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &v) {
    if (!(aux_is_point(v, self))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("plus: the point must be (..., ") +
                                                 shape_text(self.elem_shape()).substr(1) +
                                                 ", got the shape " + shape_text(v.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::plus(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, elem_rank_);
    }

    // 1. center: the batch dims broadcast
    const Tensor c = c_ + Z2.center();
    // 2. the axis the generators join along
    const int64_t axis = c.ndim() - elem_rank_;
    // 3. generators broadcast to the batch of the sum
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
    // 4. zonotope: the generators of both
    return {c, Tensor::concat({widen(G_), widen(Z2.generators())}, int(axis)), elem_rank_};
}

Zonotope Zonotope::plus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, I);
    }

    // 1. the interval as a zonotope: its center, and its radius as one generator per axis
    return {c_ + I.center(), Tensor::concat({G_, I.half_width().expand_dims(-1).diag()}, -2)};
}

Set Zonotope::translate_impl(const Tensor &v) const { return *this + v; }

Zonotope Zonotope::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. zonotope: shifted center
    return {c_ + v, G_, elem_rank_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
