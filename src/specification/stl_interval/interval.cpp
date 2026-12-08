// interval - the closed Interval of the bounds of the interval
//
// Syntax:
//           Interval J = I.interval();
//
// Inputs:
//           (none)
//
// Outputs:
//           J - the closed one-dimensional Interval
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl_interval.h"

using namespace cora::sets;

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// The empty interval gives the empty Interval, as CORALean's [1, 0].
CORA_FROM_NUMBERS Interval StlInterval::interval() const {
    // check inputs
    InputChecks checks;

    // 1. the empty interval is the empty Interval
    if (empty_) {
        return Interval::empty(1);
    }
    // 2. the bounds as an Interval
    return {Tensor::from_data({lower_}, {1}), Tensor::from_data({upper_}, {1})};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
