// intersection_database - computes the overlap probabilities of vehicle bodies
//
//           p(a, i, j) = #{(u, v) : B(a, (i dx, j dy) + u) meets B(0, v)} / 256
//
// u runs over the 4 x 4 grid of the cell of the own center, turned by a, v over that of the cell
// of the other; B is the body of a car or bicycle. dx = dy = (r_ego + r_comb_car) / nr_x.
//
// Syntax:
//           IntersectionDatabase D = intersection_database();
//           IntersectionDatabase D = intersection_database(parameters);
//
// Inputs:
//           parameters - optional, the sizes of the cells, the bodies and the grid; default:
//                        those of IntersectionParameters
//
// Outputs:
//           D - the tables, their steps and the radii
//
// See also: cora/dynamics/road/intersection_database.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/intersectionDatabase.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/private/priv.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Tables --------------------------------------------------------------------------------------

/// The number of grid points of a cell per dimension.
constexpr int kGrid = 4;

/// The 16 grid points of the box of the given sides about the origin, turned by the angle.
std::vector<std::array<double, 2>> aux_grid(double length, double width, double angle) {
    std::vector<std::array<double, 2>> points;
    const double c = std::cos(angle), s = std::sin(angle);
    for (int j = 0; j < kGrid; ++j) {
        const double y = (-0.5 * width + 0.5 * (width / kGrid)) + j * (width / kGrid);
        for (int i = 0; i < kGrid; ++i) {
            const double x = (-0.5 * length + 0.5 * (length / kGrid)) + i * (length / kGrid);
            points.push_back({c * x - s * y, s * x + c * y});
        }
    }
    return points;
}

/// The extents of the bodies of the given size at the centers, on the axes.
std::vector<Extent> aux_extents(double length, double width, double angle,
                                const std::vector<std::array<double, 2>> &centers,
                                const Axes &axes) {
    std::vector<Extent> extents;
    extents.reserve(centers.size());
    for (const std::array<double, 2> &center : centers) {
        extents.push_back(priv_extent(priv_corners({length, width, angle, center}), axes));
    }
    return extents;
}

/// The share of the pairs of an own and another body that meet.
double aux_share(const std::vector<Extent> &own, const std::vector<Extent> &other) {
    int64_t count = 0;
    for (const Extent &a : own) {
        for (const Extent &b : other) {
            count += priv_meet(a, b) ? 1 : 0;
        }
    }
    return double(count) / double(own.size() * other.size());
}

/// The table (angles, x, y) of one body against the own car.
std::vector<double> aux_table(const IntersectionParameters &P, const IntersectionDatabase &D,
                              double length, double width) {
    std::vector<double> table;
    const std::vector<std::array<double, 2>> others =
        aux_grid(P.segment_length, P.center_width / double(P.deviation_segments), 0.0);
    for (int64_t a = 0; a < P.nr_of_angle_segments; ++a) {
        const double angle = double(a) * D.angle_step;
        const Axes axes = priv_axes(angle, 0.0);
        const auto other = aux_extents(length, width, 0.0, others, axes);
        const auto grid = aux_grid(P.ego_segment_length, P.ego_segment_width, angle);
        for (int64_t i = 0; i < P.nr_of_x_segments; ++i) {
            for (int64_t j = 0; j < P.nr_of_y_segments; ++j) {
                std::vector<std::array<double, 2>> centers = grid;
                for (std::array<double, 2> &c : centers) {
                    c = {double(i) * D.x_step + c[0], double(j) * D.y_step + c[1]};
                }
                const auto own = aux_extents(P.car_length, P.car_width, angle, centers, axes);
                table.push_back(aux_share(own, other));
            }
        }
    }
    return table;
}

/// A tensor of numbers on the current backend.
CORA_FROM_NUMBERS Tensor aux_numbers(const std::vector<double> &v, const Shape &shape) {
    return Tensor::from_data(v, shape);
}

/// The radius of a body of length x width.
double aux_radius(double length, double width) { return Rectangle{length, width}.radius(); }

/// The radii and the steps of the grid.
IntersectionDatabase aux_grid_of(const IntersectionParameters &P) {
    const double lane = P.center_width / double(P.deviation_segments);
    IntersectionDatabase D;
    D.r_car = aux_radius(P.car_length + P.segment_length, P.car_width + lane);
    D.r_bicycle = aux_radius(P.bicycle_length + P.segment_length, P.bicycle_width + lane);
    D.r_ego = aux_radius(P.car_length + P.ego_segment_length, P.car_width + P.ego_segment_width);
    D.r_comb_car = aux_radius(P.car_length + P.segment_length, P.car_width + P.center_width);
    D.r_comb_bicycle =
        aux_radius(P.bicycle_length + P.segment_length, P.bicycle_width + P.center_width);
    D.x_step = (D.r_ego + D.r_comb_car) / double(P.nr_of_x_segments);
    D.y_step = D.x_step;
    D.angle_step = std::numbers::pi / double(P.nr_of_angle_segments);
    return D;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless every size and number is positive.
void aux_check_inputs(const IntersectionParameters &P) {
    for (const double v :
         {P.segment_length, P.center_width, P.ego_segment_length, P.ego_segment_width, P.car_length,
          P.car_width, P.bicycle_length, P.bicycle_width}) {
        if (!(v > 0.0 && std::isfinite(v))) {
            CORA_FAIL(Error::wrong_value, "the lengths and widths must be positive and finite");
        }
    }
    for (const int64_t n :
         {P.deviation_segments, P.nr_of_x_segments, P.nr_of_y_segments, P.nr_of_angle_segments}) {
        if (n < 1) {
            CORA_FAIL(Error::wrong_value, "the numbers of segments must be at least 1");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

IntersectionDatabase intersection_database(const IntersectionParameters &parameters) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(parameters);
    }

    // 1. radii and grid
    IntersectionDatabase D = aux_grid_of(parameters);
    // 2. the tables of a car and of a bicycle
    const Shape shape{parameters.nr_of_angle_segments, parameters.nr_of_x_segments,
                      parameters.nr_of_y_segments};
    D.car =
        aux_numbers(aux_table(parameters, D, parameters.car_length, parameters.car_width), shape);
    D.bicycle = aux_numbers(
        aux_table(parameters, D, parameters.bicycle_length, parameters.bicycle_width), shape);
    // 3. the database
    return D;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
