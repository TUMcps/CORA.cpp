// priv_broadcastable - whether two shapes broadcast to one, and whether numbers fit the elements
//
// See also: priv_broadcastable.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB broadcasts implicitly; the shape check is explicit.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_broadcastable(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    // 1. the number of axes both shapes have
    const std::size_t common = a.size() < b.size() ? a.size() : b.size();
    // 2. from the last axis on, each pair of sizes is equal or has a 1
    for (std::size_t i = 1; i <= common; ++i) {
        const int64_t x = a[a.size() - i], y = b[b.size() - i];
        if (x != y && x != 1 && y != 1) {
            return false;
        }
    }
    // 3. all pairs fit
    return true;
}

// numbers of the shape of the elements of I, with batch dimensions or without
bool priv_fits_elements(const Tensor &x, const Interval &I) {
    // 1. the shape of the elements of I
    const Shape elem = I.elem_shape();
    // 2. x has at least as many axes as an element
    if (x.ndim() < elem.size()) {
        return false;
    }
    // 3. its last axes are the shape of an element
    for (int64_t a = 1; a <= elem.size(); ++a) {
        if (x.size(static_cast<int>(-a)) != elem[elem.size() - a]) {
            return false;
        }
    }
    // 4. all axes fit
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
