// vertices - the corners of an interval, exactly
//
// The coordinates of positive width take the lower or the upper bound, the others their single
// value: 2^f corners for f such coordinates. Corner k takes the upper bound in the free coordinate
// i if bit i of the Gray code k ^ (k >> 1) is set, so neighbouring corners differ in one coordinate
// and the four corners of a rectangle run counter-clockwise from the lower left. An empty member is
// rows of NaN, and a member with fewer corners repeats its last (ContSet::vertices).
//
// Syntax:
//           V = I.vertices();
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//
// Outputs:
//           V - the corners (batch..., p, n)
//
// See also: ContSet::vertices, Zonotope::vertices

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_vertex_tensor.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The corners of the member whose bounds start at lo and hi (n each), as rows.
std::vector<double> aux_corners(const double *lo, const double *hi, std::size_t n) {
    std::vector<std::size_t> free;
    for (std::size_t i = 0; i < n; ++i) {
        if (lo[i] < hi[i]) {
            free.push_back(i);
        }
    }
    std::vector<double> rows;
    rows.reserve((std::size_t{1} << free.size()) * n);
    for (std::size_t k = 0; k < (std::size_t{1} << free.size()); ++k) {
        // the free coordinates at the bits of the Gray code of k, the others at their value
        const std::size_t gray = k ^ (k >> 1), first = rows.size();
        rows.insert(rows.end(), lo, lo + n);
        for (std::size_t j = 0; j < free.size(); ++j) {
            if ((gray >> j) & 1U) {
                rows[first + free[j]] = hi[free[j]];
            }
        }
    }
    return rows;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::vertices_impl() const {
    // 1. the bounds and the dimension
    const std::vector<double> lo = inf_.data(), hi = sup_.data();
    const auto n = static_cast<std::size_t>(dim());
    // 2. the empty members
    const std::vector<uint8_t> empty = empty_.flags(batch_shape());
    // 3. no corners yet, which an empty member keeps
    std::vector<std::vector<double>> members(empty.size());
    // 4. the corners of each nonempty member
    for (std::size_t b = 0; b < empty.size(); ++b) {
        if (!empty[b]) {
            members[b] = aux_corners(&lo[b * n], &hi[b * n], n);
        }
    }
    // 5. one tensor, a member with fewer corners repeating its last
    return priv_vertex_tensor(members, inf_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
