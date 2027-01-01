// matrix_storage_impl - the storage of the elements as matrices or as vectors
//
// A shape of two axes makes a set of matrices of it (Zonotope::matrix), another shape one of
// vectors; the entries stay in C order.
//
// Syntax:
//           matrices = set.matrix_storage_impl(shape);
//
// Inputs:
//           set - the set, whose center and generators change their shape
//           shape - the shape (elem...) of an element; () keeps the storage
//
// Outputs:
//           matrices - whether the set holds matrices of this shape now
//
// See also: ContSet::set_tensor_shape

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA keeps matrix sets in classes of their own.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_flat.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Zonotope::matrix_storage_impl(const Shape &shape) {
    // 1. without a shape the storage stays
    if (shape.empty()) {
        return false;
    }
    // 2. matrices are of two axes
    const bool matrices = shape.size() == 2;
    // 3. center and generators with the new axes of the elements, in C order
    if (matrices || elem_rank_ == 2) {
        const Shape elem = matrices ? shape : Shape{shape.numel()};
        c_ = priv_with_elements(c_, elem_rank_, elem);
        G_ = priv_with_elements(G_, elem_rank_, elem);
        elem_rank_ = matrices ? 2 : 1;
    }
    // 4. whether it holds matrices now
    return matrices;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
