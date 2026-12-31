// tensor_shape - sets whose elements are tensors, such as images (3, H, W)
//
// A set keeps its elements as vectors of the dimension n; it may remember that they stand for
// tensors of another shape, in C order. Every operation computes on the vectors, as for any other
// set, and those that keep the elements keep the shape: scaling, the Minkowski sum, reduce,
// interval and the conversions between intervals, zonotopes and constrained zonotopes. An operation
// that does not know the shape is still right; its result is a set of vectors. No data are copied.
//
// Syntax:
//           S = with_tensor_shape(S, shape);
//           shape = S.tensor_shape();
//           y = S.shaped(x);
//           x = S.flattened(y);
//
// Inputs:
//           S - a set of dimension n, or a batch
//           shape - the shape (elem...) of n entries; () or (n) for vectors
//           x - points or generators (..., n)
//           y - the same with the shape of the elements (..., elem...)
//
// Outputs:
//           S, shape, y, x - as the inputs; flattened leaves a tensor of another shape as it is
//
// See also: Zonotope::tensor, Interval::tensor, ConZonotope::tensor, Zonotope::matrix

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_flat.h"
#include "sets/cont_set/private/priv_noops.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shape of x with its last `drop` axes replaced by `tail`.
Shape aux_with_tail(const Tensor &x, int64_t drop, const Shape &tail) {
    Shape out;
    for (int64_t i = 0; i + drop < x.ndim(); ++i) {
        out.push_back(x.shape()[i]);
    }
    for (const int64_t size : tail) {
        out.push_back(size);
    }
    return out;
}

/// Whether the last axes of x are the shape.
bool aux_ends_with(const Tensor &x, const Shape &shape) {
    const int64_t before = x.ndim() - shape.size();
    for (int64_t i = 0; before >= 0 && i < shape.size(); ++i) {
        if (x.shape()[before + i] != shape[i]) {
            return false;
        }
    }
    return before >= 0;
}

/// Raises if the shape has not the entries of a set of dimension n.
void aux_check_inputs(int64_t n, const Shape &shape) {
    if (!shape.empty() && shape.numel() != n) {
        CORA_FAIL(Error::dimension_mismatch, "elements of the shape " + shape_text(shape) +
                                                 " have " + std::to_string(shape.numel()) +
                                                 " entries, the set has the dimension " +
                                                 std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Shape ContSet::tensor_shape() const {
    // 1. none for vectors
    return shape_ ? *shape_ : Shape();
}

Tensor ContSet::shaped(const Tensor &x) const {
    // 1. vectors stay as they are, the others get the axes of the elements
    return shape_ ? x.reshape(aux_with_tail(x, 1, *shape_)) : x;
}

Tensor ContSet::flattened(const Tensor &x) const {
    // 1. only a tensor that ends in the shape of the elements has axes to join
    if (!shape_ || !aux_ends_with(x, *shape_)) {
        return x;
    }
    // 2. one axis for the entries
    return x.reshape(aux_with_tail(x, shape_->size(), Shape{shape_->numel()}));
}

Tensor ContSet::broadcast_operand(const Tensor &p) const {
    // 1. vectors and numbers as they are
    if (!shape_ || p.numel() == 1 || p.size(-1) == shape_->numel()) {
        return p;
    }
    // 2. the axes before the elements stay, each other one is of its size or 1
    const int64_t rank = shape_->size(), before = p.ndim() - rank;
    Shape full;
    for (int64_t i = 0; i < before; ++i) {
        full.push_back(p.shape()[i]);
    }
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t size = before + i < 0 ? 1 : p.shape()[before + i];
        if (size != 1 && size != (*shape_)[i]) {
            return p; // the operation refuses it
        }
        full.push_back((*shape_)[i]);
    }
    // 3. every entry
    return flattened(p.broadcast_to(full));
}

Tensor priv_flat(const Tensor &y, const Shape &shape) {
    // 1. the last axes are those of the elements
    if (!y.defined() || !aux_ends_with(y, shape)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the last axes must be the shape of the elements " + shape_text(shape) +
                      ", got " + (y.defined() ? shape_text(y.shape()) : "no tensor"));
    }
    // 2. one axis for the entries
    return y.reshape(aux_with_tail(y, shape.size(), Shape{shape.numel()}));
}

void ContSet::set_tensor_shape(const Shape &shape) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), shape);
    }

    // 1. vectors have none
    shape_ = shape.size() > 1 ? std::make_shared<const Shape>(shape) : nullptr;
}

void ContSet::share_tensor_shape(const ContSet &like) {
    // 1. of the other set, if it has as many entries
    if (like.shape_ && like.shape_->numel() == dim()) {
        shape_ = like.shape_;
    }
}

std::string ContSet::shape_note() const {
    // 1. nothing for vectors
    return shape_ ? " (" + dims_text(*shape_) + ")" : "";
}

std::optional<Shape> ContSet::broadcast_shape(const ContSet &S) const {
    // 1. nothing to do for equal shapes, and for a set of vectors
    if (!shape_ || !S.shape_ || shape_ == S.shape_ || *shape_ == *S.shape_) {
        return std::nullopt;
    }
    // 2. axis by axis from the last one: equal sizes, or one of them 1
    const int64_t a = shape_->size(), b = S.shape_->size(), rank = std::max(a, b);
    Shape full;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t p = i < rank - a ? 1 : (*shape_)[i - (rank - a)];
        const int64_t q = i < rank - b ? 1 : (*S.shape_)[i - (rank - b)];
        if (p != q && p != 1 && q != 1) {
            CORA_FAIL(Error::dimension_mismatch, "the elements of the shapes " +
                                                     shape_text(*shape_) + " and " +
                                                     shape_text(*S.shape_) + " do not broadcast");
        }
        full.push_back(std::max(p, q));
    }
    // 3. the shape of both
    return full;
}

Tensor ContSet::broadcast_elements(const Tensor &x, const Shape &full) const {
    // 1. the elements with axes of size 1 in front
    Shape ones, wide;
    for (int64_t i = 0; i + 1 < x.ndim(); ++i) {
        ones.push_back(x.shape()[i]);
        wide.push_back(x.shape()[i]);
    }
    const int64_t more = full.size() - shape_->size();
    for (int64_t i = 0; i < full.size(); ++i) {
        ones.push_back(i < more ? 1 : (*shape_)[i - more]);
        wide.push_back(full[i]);
    }
    // 2. broadcast, as vectors
    return x.reshape(ones).broadcast_to(wide).reshape(aux_with_tail(x, 1, Shape{full.numel()}));
}

Set ContSet::map_of_entries(const Tensor &M) const {
    // 1. tensors as their vectors
    return shape_ ? vectors_impl()->linear_map_impl(M) : linear_map_impl(M);
}

Set ContSet::vectors_impl() const { priv_noops("with_elem_shape", *this); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
