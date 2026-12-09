// volume - the volume of an interval
//
// The product of the widths sup - inf. It is 0 if the interval is empty or some width is 0, also if
// another is infinite. An interval matrix multiplies the widths of its entries stacked column by
// column; one without rows has the volume 0. The widths multiply nested to the right.
//
// Syntax:
//           v = I.volume();
//
// Inputs:
//           I - an interval with bounds (batch..., n), or an interval matrix (batch..., r, c)
//
// Outputs:
//           v - the volume (batch...)
//
// See also: half_width, ball_radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/volume_.m
// CORA: matrixSet/@intervalMatrix/volume.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_vec.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::volume() const {
    // check inputs
    InputChecks checks;

    // 1. an interval matrix is the interval of its entries, stacked column by column
    const Interval box = elem_rank_ == 2 ? priv_vec(*this) : *this;
    // 2. the widths
    const Tensor width = box.sup_ - box.inf_;
    // 3. their product
    const Tensor product = width.prod(-1);
    // 4. empty or no coordinates
    if (is_empty() || width.size(-1) == 0) {
        return product.zeros_like();
    }
    // 5. a flat interval
    const Tensor degenerate = width.equal(width.zeros_like()).any(-1);
    // 6. the volume
    return Tensor::where(degenerate, product.zeros_like(), product);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
