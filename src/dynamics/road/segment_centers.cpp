// segment_centers - the middle of the chords of segments, or of their deviation segments
//
//           c = (p_k + p_(k+1)) / 2 + (d + 1/2 - D/2) (w / D) n((a_k + a_(k+1)) / 2)
//
// n(a) = (cos(a - pi/2), sin(a - pi/2)) points to the right of the heading a.
//
// Syntax:
//           Tensor c = R.segment_centers(segments);
//           Tensor c = R.segment_centers(segments, deviations);
//
// Inputs:
//           R - a road
//           segments - the numbers of segments (K), 0 ... N - 2: the last has no chord
//           deviations - the numbers of deviation segments (L), 0 ... D - 1
//
// Outputs:
//           c - the centers (K, 2), with deviations (K L, 2) segment by segment
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segCenter.m
// CORA: discrDynamics/ProbOccupancyPrediction/segmentCenter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The centers of the deviation segments about the chord centers (K, 2) of the segments.
std::vector<double> aux_across(const std::vector<double> &chords, const std::vector<double> &angle,
                               const std::vector<int64_t> &segments,
                               const std::vector<int64_t> &deviations, double width,
                               int64_t count) {
    const double step = width / double(count);
    std::vector<double> centers;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto i = std::size_t(segments[s]);
        const double mean = angle[i] + 0.5 * (angle[i + 1] - angle[i]);
        const double across = mean - 0.5 * std::numbers::pi;
        for (const int64_t d : deviations) {
            const double offset = double(d) + 0.5 - 0.5 * double(count);
            centers.push_back(chords[2 * s] + offset * (std::cos(across) * step));
            centers.push_back(chords[2 * s + 1] + offset * (std::sin(across) * step));
        }
    }
    return centers;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Road::segment_centers(const std::vector<int64_t> &segments) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_indices(segments, nr_of_segments() - 1, "segment");
    }

    // 1. the middle of each chord
    std::vector<double> centers;
    // 2. one center per segment
    for (const int64_t k : segments) {
        const auto i = std::size_t(k);
        centers.push_back(x_[i] + 0.5 * (x_[i + 1] - x_[i]));
        centers.push_back(y_[i] + 0.5 * (y_[i + 1] - y_[i]));
    }
    // 3. as a tensor
    return Tensor::like(like_, centers, {int64_t(segments.size()), 2});
}

Tensor Road::segment_centers(const std::vector<int64_t> &segments,
                             const std::vector<int64_t> &deviations) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_indices(segments, nr_of_segments() - 1, "segment");
        priv_check_indices(deviations, deviations_, "deviation segment");
    }

    // 1. the centers of the chords
    const std::vector<double> chords = segment_centers(segments).data();
    // 2. moved across the lane by the mean of the two headings
    const std::vector<double> centers =
        aux_across(chords, angle_, segments, deviations, width_, deviations_);
    const auto rows = int64_t(segments.size() * deviations.size());
    return Tensor::like(like_, centers, {rows, 2});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
