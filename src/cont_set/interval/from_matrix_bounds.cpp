// from_matrix_bounds - an interval of matrix bounds, an interval if they are a column
//
// A private helper of the operations on interval matrices: they compute the bounds as matrices and
// return them in the kind of the operand. An interval with column bounds (batch..., n, 1) becomes
// the interval (batch..., n) again, anything else an interval matrix. The empty members of the
// operand are kept. The bounds are not checked.
//
// Syntax:
//           R = I.from_matrix_bounds(inf, sup);
//
// Inputs:
//           I - the operand: an interval or an interval matrix, whose kind and empty members the
//             result takes
//           inf - lower bounds as matrices (batch..., r, c)
//           sup - upper bounds as matrices (batch..., r, c)
//
// Outputs:
//           R - the interval (batch..., n) if I is an interval and c is 1, else the interval matrix
//             (batch..., r, c)
//
// See also: interval, matmul

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Interval, split from interval.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstdlib>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::from_matrix_bounds(Tensor inf, Tensor sup) const {
    // 1. a column interval
    if (elem_rank_ == 1 && inf.shape().back() == 1) {
        return {inf.squeeze(-1), sup.squeeze(-1), 1, empty_};
    }
    // 2. a matrix
    return {std::move(inf), std::move(sup), 2, empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
