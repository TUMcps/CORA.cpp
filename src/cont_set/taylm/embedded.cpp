// embedded - the embedded of Taylm
//
// Syntax:
//           res = T.embedded(before, after);
//
// Inputs:
//           before - a int64_t
//           after - a int64_t
//
// Outputs:
//           res - a Taylm
//
// See also: taylm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"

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
