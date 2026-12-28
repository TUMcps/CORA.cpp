// priv - what the road functions share: index checks and the separation test of rectangles
//
// See also: private/priv.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA indexes its arrays directly.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/road/private/priv.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

void priv_check_indices(const std::vector<int64_t> &indices, int64_t count,
                        const std::string &what) {
    // 1. every index within the count
    for (const int64_t i : indices) {
        if (i < 0 || i >= count) {
            CORA_FAIL(Error::out_of_domain,
                      "no " + what + " " + std::to_string(i) + " among " + std::to_string(count));
        }
    }
}

void priv_check_rectangle(const Rectangle &body) {
    // 1. positive, finite sizes
    if (!(body.width > 0.0 && body.height > 0.0 && std::isfinite(body.width + body.height))) {
        CORA_FAIL(Error::wrong_value, "a rectangle needs a positive, finite width and height");
    }
}

Corners priv_corners(const Rectangle &body) {
    // 1. the corners about the origin
    const double w = body.width / 2.0, h = body.height / 2.0;
    const double c = std::cos(body.orientation), s = std::sin(body.orientation);
    const std::array<std::array<double, 2>, 4> local{{{w, h}, {w, -h}, {-w, -h}, {-w, h}}};
    // 2. turned and moved
    Corners out{};
    // 3. each corner turned and moved
    for (std::size_t k = 0; k < 4; ++k) {
        out[2 * k] = c * local[k][0] - s * local[k][1] + body.position[0];
        out[2 * k + 1] = s * local[k][0] + c * local[k][1] + body.position[1];
    }
    // 4. the corners
    return out;
}

Axes priv_axes(double first, double second) {
    // 1. a direction along and across each
    const double quarter = 0.5 * std::numbers::pi;
    Axes axes{};
    // 2. their unit vectors
    std::size_t k = 0;
    // 3. the unit vector of each direction
    for (const double angle : {first, first + quarter, second, second + quarter}) {
        axes[k++] = {std::cos(angle), std::sin(angle)};
    }
    // 4. the four axes
    return axes;
}

Extent priv_extent(const Corners &corners, const Axes &axes) {
    // 1. nothing projected yet
    Extent e{};
    // 2. the least and largest projection on each axis
    for (std::size_t a = 0; a < 4; ++a) {
        std::array<double, 4> p{};
        for (std::size_t k = 0; k < 4; ++k) {
            p[k] = axes[a][0] * corners[2 * k] + axes[a][1] * corners[2 * k + 1];
        }
        const auto [low, high] = std::minmax_element(p.begin(), p.end());
        e.low[a] = *low;
        e.high[a] = *high;
    }
    // 3. the extent
    return e;
}

bool priv_meet(const Extent &a, const Extent &b) {
    // 1. separated on one axis is enough
    for (std::size_t k = 0; k < 4; ++k) {
        if (a.low[k] > b.high[k] || a.high[k] < b.low[k]) {
            return false;
        }
    }
    // 2. met on all
    return true;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
