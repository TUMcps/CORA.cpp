// priv_check_nan - raises the out-of-domain error for a result with a NaN bound
//
// Error::out_of_domain if a bound of the result is NaN.
//
// Syntax:
//           priv_check_nan("power", lo, hi, "base >= 0");
//
// Inputs:
//           name - any string: the operation, for the message
//           lo - lower bounds of the result (batch..., n)
//           hi - upper bounds of the result (batch..., n)
//           domain - any string: the valid domain, for the message
//
// See also: priv_check_nan.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's out-of-domain check of an interval result.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_nan.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/error.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_nan(const std::string &name, const Tensor &lo, const Tensor &hi,
                    const std::string &domain) {
    // 1. a result without a NaN bound is fine
    if (lo.numel() == 0 || lo.isnan().maximum(hi.isnan()).max().item() == 0) {
        return;
    }
    // 2. else the out-of-domain error
    CORA_FAIL(Error::out_of_domain, name + ": a bound is NaN (validDomain " + domain + ")");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
