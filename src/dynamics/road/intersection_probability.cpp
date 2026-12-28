// intersection_probability - the probability that the vehicles on two roads overlap
//
//           p = sum p1(i) dev1(k) p2(j) dev2(l) Theta(pose(i, k), pose(j, l))
//
// over the deviation segments (i, k) and (j, l). Pairs farther apart than the radii of the two
// bodies and their cells (r_ego + r_car) have Theta = 0 and are skipped. "bicycle" takes the table
// and radius of a bicycle for the second vehicle; "carCons" counts every pair of positive Theta
// fully.
//
// Syntax:
//           double p = R.intersection_probability(S, p1, p2, dev1, dev2, database);
//           double p = R.intersection_probability(S, p1, p2, dev1, dev2, database, type);
//
// Inputs:
//           R - the road of the first vehicle
//           S - the road of the second vehicle
//           p1 - the probabilities of the segments of R (N)
//           p2 - the probabilities of the segments of S (M)
//           dev1 - the probabilities of the deviation segments of R (D)
//           dev2 - the probabilities of the deviation segments of S (E)
//           database - the intersection database
//           type - optional; the second vehicle and how overlaps count:
//             "car" (default)   a car
//             "carCons"         a car, every possible overlap counted fully
//             "bicycle"         a bicycle
//
// Outputs:
//           p - the probability of an overlap
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Which table, whether an overlap counts fully, and the distance beyond which it is 0.
struct Kind {
    bool bicycle;
    bool conservative;
    double reach;
};

/// The kind of a type; a positive entry has bodies whose radii add up to at least the offset of
/// its grid point, which rounding moves by half a step diagonal at most.
Kind aux_kind(const std::string &type, const IntersectionDatabase &D) {
    const double rounding = 0.5 * std::hypot(D.x_step, D.y_step);
    if (type == "car" || type == "carCons") {
        return {false, type == "carCons", D.r_ego + D.r_car + rounding};
    }
    if (type == "bicycle") {
        return {true, false, D.r_ego + D.r_bicycle + rounding};
    }
    CORA_FAIL(Error::wrong_value, "type must be 'car', 'carCons' or 'bicycle', not '" + type + "'");
}

/// A deviation segment that a vehicle may be in: its pose and probability.
struct Place {
    Tensor position;
    std::vector<double> xy;
    double angle;
    double probability;
};

/// The places of positive probability of a vehicle.
std::vector<Place> aux_places(const Road &R, const std::vector<double> &segments,
                              const std::vector<double> &deviations) {
    std::vector<Place> places;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        for (std::size_t k = 0; k < deviations.size(); ++k) {
            if (segments[i] > 0.0 && deviations[k] > 0.0) {
                const auto [position, angle] = R.segment_pose(int64_t(i), int64_t(k));
                places.push_back({position, position.data(), angle, segments[i] * deviations[k]});
            }
        }
    }
    return places;
}


/// The sum of the probabilities of the overlapping pairs of places.
double aux_sum(const std::vector<Place> &first, const std::vector<Place> &second, const Kind &kind,
               const IntersectionDatabase &database) {
    double p = 0.0;
    for (const Place &a : first) {
        for (const Place &b : second) {
            if (std::hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]) > kind.reach) {
                continue;
            }
            const double theta =
                database.probability(a.position, a.angle, b.position, b.angle, kind.bicycle);
            if (theta > 0.0) {
                p += (kind.conservative ? 1.0 : theta) * a.probability * b.probability;
            }
        }
    }
    return p;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the probabilities fit the road.
void aux_check_vehicle(const Road &R, const Tensor &p, const Tensor &dev) {
    if (!(p.ndim() == 1 && p.size(0) == R.nr_of_segments())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per segment of the road");
    }
    if (!(dev.ndim() == 1 && dev.size(0) == R.nr_of_deviations())) {
        CORA_FAIL(Error::dimension_mismatch, "one probability per deviation segment");
    }
}

/// Raises unless the probabilities of both vehicles fit their roads.
void aux_check_inputs(const Road &R, const Tensor &p1, const Tensor &dev1, const Road &S,
                      const Tensor &p2, const Tensor &dev2) {
    aux_check_vehicle(R, p1, dev1);
    aux_check_vehicle(S, p2, dev2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Road::intersection_probability(const Road &other, const Tensor &p1, const Tensor &p2,
                                      const Tensor &dev1, const Tensor &dev2,
                                      const IntersectionDatabase &database,
                                      const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p1, dev1, other, p2, dev2);
    }

    // 1. the kind and the places of both vehicles
    const Kind kind = aux_kind(type, database);
    const std::vector<Place> first = aux_places(*this, p1.data(), dev1.data());
    const std::vector<Place> second = aux_places(other, p2.data(), dev2.data());
    // 2. the sum over the pairs that are close enough to overlap
    return aux_sum(first, second, kind, database);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
