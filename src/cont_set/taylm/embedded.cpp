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
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Taylm, split from taylm.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Taylm Taylm::embedded(int64_t before, int64_t after) const {
    Taylm out(before + vars_ + after, max_order_);
    // every monomial gets zero exponents for the variables around
    for (const auto &[m, c] : terms_) {
        Monomial wide(std::size_t(before), 0);
        wide.insert(wide.end(), m.begin(), m.end());
        wide.resize(std::size_t(before + vars_ + after), 0);
        out.terms_[wide] = c;
    }
    out.rem_lo_ = rem_lo_;
    out.rem_hi_ = rem_hi_;
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
