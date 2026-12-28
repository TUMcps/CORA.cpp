// priv_operand - a number or an interval as an operand of a zoo
//
// The interval [s, s] of a number on the backend of the zoo's interval member, or on the current
// one if it has none, and the check of an interval operand.
//
// Syntax:
//           Interval J = priv_point(Z, s);
//           priv_check_operand(I);
//
// Inputs:
//           Z - the zoo of the operation
//           s - the value of the operand, a number
//           I - the operand to check, an interval
//
// Outputs:
//           J - the interval [s, s], of dimension 1
//           priv_check_operand - raises Error::wrong_value unless I is one bounded interval of
//             dimension 1
//
// See also: cora/sets/zoo/zoo.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA hands a number or an interval to the operation of every object

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/zoo/private/priv_operand.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"

#include <string>
#include <variant>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval priv_point(const Zoo &Z, double s) {
    // 1. like the interval member, if there is one
    for (const Zoo::Member &m : Z.members()) {
        if (const auto *I = std::get_if<Interval>(&m.object)) {
            const Tensor p = Tensor::like(I->inf(), {s}, {1});
            return {p, p};
        }
    }
    // 2. else on the current backend
    const Tensor p = Tensor::from_data({s}, {1});
    return {p, p};
}

void priv_check_operand(const Interval &I) {
    // 1. one bounded interval of dimension 1
    if (!(I.is_bounded().all() && !I.is_empty() && I.inf().numel() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the interval operand must be one bounded interval of dimension 1"));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
