// embedded - a Taylor model over more variables
//
// The model with room for some variables before and after its own: every monomial gets exponent 0
// for the new variables, the polynomial and the remainder stay.
//
// Syntax:
//           W = T.embedded(before, after);
//
// Inputs:
//           T - a Taylor model over k variables
//           before - the number of new variables in front of the variables of T
//           after - the number of new variables behind them
//
// Outputs:
//           W - the same model over before + k + after variables
//
// See also: from_zonotope_and_box

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp
// CORA.cpp: coracpp/taylm/embedded

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"

#include <cstddef>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Taylm Taylm::embedded(int64_t before, int64_t after) const {
    // 1. the model with room for the variables around
    Taylm out(before + vars_ + after, max_order_);
    // 2. every monomial gets zero exponents for the variables around
    for (const auto &[m, c] : terms_) {
        Monomial wide(std::size_t(before), 0);
        wide.insert(wide.end(), m.begin(), m.end());
        wide.resize(std::size_t(before + vars_ + after), 0);
        out.terms_[wide] = c;
    }
    // 3. the lower end of the remainder
    out.rem_lo_ = rem_lo_;
    // 4. the upper end
    out.rem_hi_ = rem_hi_;
    // 5. the wider model
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
