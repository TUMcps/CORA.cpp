// from_matrix - the from_matrix of Interval
//
// Syntax:
//           res = I.from_matrix(inf, sup);
//
// Inputs:
//           inf - a Tensor
//           sup - a Tensor
//
// Outputs:
//           res - an Interval
//
// See also: interval

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Interval, split from interval.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

#include <cstdlib>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::from_matrix(Tensor inf, Tensor sup) const {
    // 1. a column box
    if (elem_rank_ == 1 && inf.shape().back() == 1) {
        return {inf.squeeze(-1), sup.squeeze(-1), 1, empty_};
    }
    // 2. a matrix
    return {std::move(inf), std::move(sup), 2, empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
