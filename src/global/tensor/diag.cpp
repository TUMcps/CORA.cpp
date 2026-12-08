// diag - the diagonal matrices of columns
//
// The column's entry i stands at (i, i) of its matrix, zeros elsewhere; the batch axes stay. A
// tensor that is no column (fewer than two axes, or a last axis other than 1) raises
// Error::dimension_mismatch. libtorch uses diag_embed; eigen and lean put the entries on the
// diagonal. The backends agree exactly.
//
// Syntax:
//           D = v.diag();
//
// Inputs:
//           v - columns (..., n, 1)
//
// Outputs:
//           D - the diagonal matrices (..., n, n)
//
// See also: diagonal, eye_like, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_text.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::diag() const {
    // 1. a column is needed
    if (ndim() < 2 || shape().back() != 1) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::diag: needs a column (..., n, 1), got " + priv_text(shape()));
    }
    // 2. the backend puts it on the diagonal
    return Tensor(impl_->diag());
}

Tensor::Ptr Tensor::Impl::diag() const { return derived::diag(Tensor(self())).ptr(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
