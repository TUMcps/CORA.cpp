// priv_join - intervals joined along a dimension: the work of cat and cart_prod
//
// Syntax:
//           bool ok = priv_joinable(A, B, 1);
//           Interval J = priv_join({I1, I2}, 1);
//
// Inputs:
//           A - an interval
//           B - an interval
//           Is - intervals
//           dim - 1: stacked (rows), 2: side by side (columns)
//
// Outputs:
//           ok - whether the shapes agree in every dimension but dim
//           J - the interval of the joined bounds (the shapes are not checked)
//
// See also: cat, cart_prod

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {

Tensor priv_matrix_bounds(const Interval &I, bool upper);

bool priv_joinable(const Interval &I, const Interval &I2, int dim);

Interval priv_join(const std::vector<Interval> &Is, int dim);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
