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
//           S - the set with the shape
//           shape - the shape of the elements
//           y - x with the axes of the elements
//           x - y as vectors; flattened leaves a tensor of another shape as it is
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
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes ------------------------------------------------------------------------------------------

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

/// The shape that p broadcasts to for elements of the shape: the axes before the elements stay,
/// each other one is of its size or 1; none if p does not broadcast.
std::optional<Shape> aux_operand_shape(const Tensor &p, const Shape &shape) {
    const int64_t rank = shape.size(), before = p.ndim() - rank;
    Shape full;
    for (int64_t i = 0; i < before; ++i) {
        full.push_back(p.shape()[i]);
    }
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t size = before + i < 0 ? 1 : p.shape()[before + i];
        if (size != 1 && size != shape[i]) {
            return std::nullopt;
        }
        full.push_back(shape[i]);
    }
    return full;
}

/// The shape of elements of the shapes A and B, axis by axis from the last one: equal sizes, or one
/// of them 1; none if there is none.
std::optional<Shape> aux_common_shape(const Shape &A, const Shape &B) {
    const int64_t a = A.size(), b = B.size(), rank = std::max(a, b);
    Shape full;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t p = i < rank - a ? 1 : A[i - (rank - a)];
        const int64_t q = i < rank - b ? 1 : B[i - (rank - b)];
        if (p != q && p != 1 && q != 1) {
            return std::nullopt;
        }
        full.push_back(std::max(p, q));
    }
    return full;
}

/// The shapes that reshape x (..., n) to elements of the shape with the rank of `full`, and
/// broadcast these to `full`.
std::pair<Shape, Shape> aux_element_shapes(const Tensor &x, const Shape &shape, const Shape &full) {
    Shape ones, wide;
    for (int64_t i = 0; i + 1 < x.ndim(); ++i) {
        ones.push_back(x.shape()[i]);
        wide.push_back(x.shape()[i]);
    }
    const int64_t more = full.size() - shape.size();
    for (int64_t i = 0; i < full.size(); ++i) {
        ones.push_back(i < more ? 1 : shape[i - more]);
        wide.push_back(full[i]);
    }
    return {ones, wide};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the shape has not the entries of a set of dimension n.
void aux_check_inputs(int64_t n, const Shape &shape) {
    for (const int64_t size : shape) {
        if (size < 0) {
            CORA_FAIL(Error::dimension_mismatch,
                      "a shape has no negative size, got " + shape_text(shape));
        }
    }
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
    // 1. vectors as they are; the shape of the elements comes first, as (1, 1, n) ends with n
    if (!shape_ || (p.ndim() > 0 && p.size(-1) == shape_->numel() && !aux_ends_with(p, *shape_))) {
        return p;
    }
    // 2. one number, such as of the shape (1, 1, 1), must not become a batch
    if (p.numel() == 1 && p.ndim() <= shape_->size()) {
        return p.reshape(Shape{1});
    }
    // 3. the shape with every entry
    const std::optional<Shape> full = aux_operand_shape(p, *shape_);
    // 4. broadcast; what does not broadcast the operation refuses
    return full ? flattened(p.broadcast_to(*full)) : p;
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
        aux_check_inputs(entries_impl(), shape);
    }

    // 1. a class with matrix sets holds two axes as matrices
    const bool matrices = matrix_storage_impl(shape);
    // 2. vectors and matrices have none
    shape_ = !matrices && shape.size() > 1 ? std::make_shared<const Shape>(shape) : nullptr;
}

void ContSet::share_shape_of(const ContSet &like) {
    // 1. the shape of the other set
    const std::shared_ptr<const Shape> shape = like.shape_;
    // 2. taken over, if it has as many entries
    if (shape->numel() == entries_impl()) {
        shape_ = matrix_storage_impl(*shape) ? nullptr : shape;
    }
}

std::string ContSet::shape_note() const {
    // 1. nothing for vectors
    return shape_ ? " (" + dims_text(*shape_) + ")" : "";
}

std::optional<Shape> ContSet::broadcast_shapes_of(const ContSet &S) const {
    // 1. nothing to do for equal shapes
    if (shape_ == S.shape_ || *shape_ == *S.shape_) {
        return std::nullopt;
    }
    // 2. the shape of both
    const std::optional<Shape> full = aux_common_shape(*shape_, *S.shape_);
    // 3. there must be one
    if (!full) {
        CORA_FAIL(Error::dimension_mismatch, "the elements of the shapes " + shape_text(*shape_) +
                                                 " and " + shape_text(*S.shape_) +
                                                 " do not broadcast");
    }
    // 4. the shape of both
    return full;
}

Tensor ContSet::broadcast_elements(const Tensor &x, const Shape &full) const {
    // 1. the elements with axes of size 1 in front
    const auto [ones, wide] = aux_element_shapes(x, *shape_, full);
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
