// volume - the volume of a box, as CORA's interval.volume_
//
// 0 if the box is empty or some width is 0, also next to an infinite one. The widths multiply
// nested to the right, as CORALean's volume, so the roundings agree with it. An interval matrix
// multiplies the entries stacked column by column (CORA's intervalMatrix volume), 0 without rows.
//
// Syntax:
//           Tensor v = I.volume();
//
// Inputs:
//           -
//
// Outputs:
//           v - the product of the widths of all entries, (batch...)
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

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::volume() const {
    // check inputs
    InputChecks checks;

    // 1. an interval matrix is the box of its entries, stacked column by column
    const Interval box = elem_rank_ == 2 ? priv_vec(*this) : *this;
    // 2. the widths
    const Tensor width = box.sup_ - box.inf_;
    // 3. their product
    const Tensor product = width.prod(-1);
    // 4. empty or no coordinates
    if (is_empty() || width.size(-1) == 0) {
        return product.zeros_like();
    }
    // 5. a flat box
    const Tensor degenerate = width.equal(width.zeros_like()).any(-1);
    // 6. the volume
    return Tensor::where(degenerate, product.zeros_like(), product);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
