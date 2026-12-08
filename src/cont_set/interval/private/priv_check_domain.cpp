// priv_check_domain - raises the out-of-domain error for an interval beyond a function's domain
//
// Error::out_of_domain if a bound of a nonempty member lies outside the domain; a NaN bound
// is outside.
//
// Syntax:
//           priv_check_domain("acos", I, -1, 1);
//
// Inputs:
//           name - any string: the function, for the message
//           I - an interval (its empty members are not checked)
//           low - the lower end of the domain [low, high]
//           high - the upper end of the domain (may be +Inf)
//
// See also: acos, acosh

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: CORA's out-of-domain check of an interval function.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_domain.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the bounds of every nonempty member lie in [low, high]; a NaN bound fails both
/// comparisons, so it lies outside.
bool aux_inside(const Interval &I, double low, double high) {
    if (!I.empty_mask().any()) {
        return I.inf().min().item() >= low && I.sup().max().item() <= high;
    }
    const std::vector<uint8_t> empty = I.empty_mask().flags(I.batch_shape());
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const std::size_t per = lo.size() / empty.size(); // the entries of one member
    bool inside = true;
    for (std::size_t k = 0; k < lo.size(); ++k) {
        if (!empty[k / per] && !(lo[k] >= low && hi[k] <= high)) {
            inside = false;
        }
    }
    return inside;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_domain(const std::string &name, const Interval &I, double low, double high) {
    // 1. an empty interval has no bounds to check
    if (I.is_empty()) {
        return;
    }
    // 2. whether every bound lies in the domain [low, high]
    const bool inside = aux_inside(I, low, high);
    // 3. then there is nothing to report
    if (inside) {
        return;
    }
    // 4. else the out-of-domain error
    CORA_FAIL(Error::out_of_domain, name + ": the bounds must lie in [" + std::to_string(low) +
                                        ", " + std::to_string(high) + "] (validDomain)");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
