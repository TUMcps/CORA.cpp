// priv_join - intervals joined along a dimension: the work of cat and cart_prod
//
// An interval joins as the column (n, 1); intervals stacked are an interval, anything else an
// interval matrix, and one interval is itself. priv_join does not check the shapes.
//
// Syntax:
//           bool ok = priv_joinable(I, I2, 1);
//           Interval J = priv_join({I1, I2}, 1);
//
// Inputs:
//           I - an interval
//           I2 - an interval
//           Is - intervals
//           dim - 1: stacked (rows), 2: side by side (columns)
//
// Outputs:
//           priv_joinable - whether the shapes agree in every dimension but dim
//           priv_join - the interval of the joined bounds
//
// See also: cat, cart_prod

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@interval/cat.m
// CORA: contSet/@interval/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/interval/private/priv_join.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds of the intervals as matrices, whether all are intervals, none a matrix, and the
/// members where one of them is empty.
struct Bounds {
    std::vector<Tensor> inf, sup;
    bool boxes = true;
    EmptyMask empty;
};

Bounds aux_bounds(const std::vector<Interval> &Is) {
    Bounds parts;
    for (const Interval &I : Is) {
        parts.inf.push_back(priv_matrix_bounds(I, false));
        parts.sup.push_back(priv_matrix_bounds(I, true));
        parts.boxes = parts.boxes && I.elem_rank() == 1;
        parts.empty = parts.empty.either(I.empty_mask());
    }
    return parts;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The bounds of I as matrices: an interval is a column.
Tensor priv_matrix_bounds(const Interval &I, bool upper) {
    // 1. the upper or the lower bounds
    const Tensor &t = upper ? I.sup() : I.inf();
    // 2. an interval as a column
    return I.elem_rank() == 1 ? t.expand_dims(-1) : t;
}

bool priv_joinable(const Interval &I, const Interval &I2, int dim) {
    // 1. the lower bounds as matrices
    const Tensor A = priv_matrix_bounds(I, false), B = priv_matrix_bounds(I2, false);
    // 2. the same number of axes
    if (A.ndim() != B.ndim()) {
        return false;
    }
    // 3. the axis of dim: dim 1 is the rows (-2) of the matrix, dim 2 the columns (-1)
    const int64_t joined = A.ndim() - 3 + dim;
    // 4. every other axis has one size
    for (int64_t i = 0; i < A.ndim(); ++i) {
        if (i != joined && A.shape()[i] != B.shape()[i]) {
            return false;
        }
    }
    // 5. the shapes agree
    return true;
}

Interval priv_join(const std::vector<Interval> &Is, int dim) {
    // 1. one interval is itself, an interval stays an interval
    if (Is.size() == 1) {
        return Is[0];
    }
    // 2. the lower and the upper bounds of every interval as matrices, and whether none is a matrix
    const Bounds parts = aux_bounds(Is);
    // 3. the axis of dim: -2 for the rows, -1 for the columns
    const int axis = dim - 3;
    // 4. the bounds joined along it
    Tensor lo = Tensor::concat(parts.inf, axis), hi = Tensor::concat(parts.sup, axis);
    // 5. intervals stacked are an interval
    if (parts.boxes && dim == 1) {
        return {lo.squeeze(-1), hi.squeeze(-1), 1, parts.empty};
    }
    // 6. anything else is an interval matrix
    return {std::move(lo), std::move(hi), 2, parts.empty};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
