// probability - the entry of the intersection database for two poses
//
//           a = rem(a2 - a1, pi),   r = R(-a1) (pos2 - pos1),   p = table(|a|', |r_x|, |r_y|)
//
// The sign of a changes where r_x r_y < 0, a negative a is shifted by pi, and each of a, |r_x|
// and |r_y| is rounded to the nearest step; outside of the table p = 0.
//
// Syntax:
//           double p = D.probability(pos1, angle1, pos2, angle2);
//           double p = D.probability(pos1, angle1, pos2, angle2, bicycle);
//
// Inputs:
//           D - an intersection database
//           pos1 - the position of the first vehicle (2)
//           angle1 - its orientation
//           pos2 - the position of the second vehicle (2)
//           angle2 - its orientation
//           bicycle - optional, whether to take the table of a bicycle; default: false
//
// Outputs:
//           p - the probability of an overlap
//
// See also: cora/dynamics/road/intersection_database.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection_database.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pose of the second vehicle relative to the first: |x|, |y| and the angle in [0, pi).
std::array<double, 3> aux_relative(const std::vector<double> &a, double angle1,
                                   const std::vector<double> &b, double angle2) {
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    const double c = std::cos(-angle1), s = std::sin(-angle1);
    const double x = c * dx - s * dy, y = s * dx + c * dy;
    double angle = std::fmod(angle2 - angle1, std::numbers::pi);
    if (x * y < 0.0) {
        angle = -angle;
    }
    if (angle < 0.0) {
        angle += std::numbers::pi;
    }
    return {std::abs(x), std::abs(y), angle};
}

/// The entry (i, j, k) of the table.
double aux_entry(const Tensor &table, double i, double j, double k) {
    return table.slice(0, int64_t(i), int64_t(i) + 1)
        .slice(1, int64_t(j), int64_t(j) + 1)
        .slice(2, int64_t(k), int64_t(k) + 1)
        .item();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the positions are (2) and the table is (angles, x, y).
void aux_check_inputs(const Tensor &table, const Tensor &pos1, const Tensor &pos2) {
    if (!(table.defined() && table.ndim() == 3)) {
        CORA_FAIL(Error::wrong_value, "the database has no table (angles, x, y)");
    }
    if (!(pos1.ndim() == 1 && pos1.size(0) == 2 && pos2.ndim() == 1 && pos2.size(0) == 2)) {
        CORA_FAIL(Error::dimension_mismatch, "the positions must be (2)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double IntersectionDatabase::probability(const Tensor &pos1, double angle1, const Tensor &pos2,
                                         double angle2, bool bicycle_table) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(bicycle_table ? bicycle : car, pos1, pos2);
    }

    // 1. the relative pose, mirrored into the quadrant of positive positions
    const Tensor &table = bicycle_table ? bicycle : car;
    const auto [x, y, angle] = aux_relative(pos1.data(), angle1, pos2.data(), angle2);
    // 2. the nearest entry
    const double i = std::round(angle / angle_step);
    const double j = std::round(x / x_step);
    const double k = std::round(y / y_step);
    // 3. which is 0 outside of the table
    const bool inside =
        i < double(table.size(0)) && j < double(table.size(1)) && k < double(table.size(2));
    return inside ? aux_entry(table, i, j, k) : 0.0;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
