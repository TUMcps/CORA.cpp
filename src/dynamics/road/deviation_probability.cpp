// deviation_probability - where across the lane a vehicle drives, also during a lane change
//
//           q(t) = sum_i lc(t, i) sum_j s(j) share(cells, [y_i + I_j])
//
// s = (0, 0, 1, 2, 2, 1, 0, 0) / 6 is the deviation of constant driving, I_j its 8 cells of
// [-2, 2], and y_i the 11 offsets of a lane change from -2 m to 2 m; the cells of q cut [-4, 4]
// into two lanes of 8. The displayed probabilities are spread over a body of 2 m.
//
// Syntax:
//           DeviationProbability q = R.deviation_probability(runs);
//           DeviationProbability q = R.deviation_probability(lane_change);
//
// Inputs:
//           R - a road with 8 deviation segments
//           runs - the number of steps of constant driving
//           lane_change - the states of the lane change of every step (T, 11)
//
// Outputs:
//           q - the probabilities per step (steps or runs, ...); right only with a lane change
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/deviationProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Fields ------------------------------------------------------------------------------------------

/// The deviation of constant driving.
const std::vector<double> kStandard{0.0, 0.0, 1.0 / 6, 2.0 / 6, 2.0 / 6, 1.0 / 6, 0.0, 0.0};

/// A tensor of numbers on the current backend.
CORA_FROM_NUMBERS Tensor aux_numbers(const std::vector<double> &v, const Shape &shape) {
    return Tensor::from_data(v, shape);
}

/// The interval [a, b] cut into n cells.
CORA_FROM_NUMBERS Partition aux_field(double a, double b, int64_t n) {
    return {sets::Interval(Tensor({a}), Tensor({b})), {n}};
}

/// The offsets of the 11 states of a lane change from the old lane to the new.
std::vector<double> aux_offsets() {
    const double acceleration = 4.0 / (2.5 * 2.5);
    std::vector<double> y;
    for (int j = 0; j < 5; ++j) {
        const double t = j * 0.5;
        y.push_back(0.5 * acceleration * t * t - 2.0);
    }
    for (int j = 0; j < 6; ++j) {
        const double t = j * 0.5;
        y.push_back(4.0 / 2.5 * t - 0.5 * acceleration * t * t);
    }
    return y;
}

/// The probabilities of the 16 cells of [-4, 4] in every state of a lane change.
CORA_FROM_NUMBERS std::vector<std::vector<double>> aux_states() {
    const Partition field = aux_field(-4.0, 4.0, 16);
    const Partition standard = aux_field(-2.0, 2.0, 8);
    std::vector<std::vector<double>> states;
    for (const double y : aux_offsets()) {
        std::vector<double> total(16, 0.0);
        for (std::size_t j = 0; j < 8; ++j) {
            const double low = standard.dividers()[0][j] + y;
            const double high = standard.dividers()[0][j + 1] + y;
            const CellShares shares =
                field.exact_intersecting_cells(sets::Interval(Tensor({low}), Tensor({high})));
            for (std::size_t k = 0; k < total.size(); ++k) {
                total[k] += shares.shares[k + 1] * kStandard[j];
            }
        }
        states.push_back(total);
    }
    return states;
}

/// The rows of `width` entries from `first` on, as a tensor (rows, width).
Tensor aux_rows(const std::vector<std::vector<double>> &rows, std::size_t first, std::size_t width,
                const Tensor &like) {
    std::vector<double> values;
    for (const std::vector<double> &row : rows) {
        values.insert(values.end(), row.begin() + std::ptrdiff_t(first),
                      row.begin() + std::ptrdiff_t(first + width));
    }
    return Tensor::like(like, values, {int64_t(rows.size()), int64_t(width)});
}

/// The rows spread over the body of a vehicle, from the 16 (or 8) cells to 14 (or 7).
CORA_FROM_NUMBERS std::vector<std::vector<double>>
aux_spread(const std::vector<std::vector<double>> &rows, const Partition &centers,
           const Partition &body) {
    std::vector<std::vector<double>> spread;
    for (const std::vector<double> &row : rows) {
        const Tensor p = aux_numbers(row, {int64_t(row.size())});
        spread.push_back(vehicle_body_distribution(centers, body, 2.0, p).data());
    }
    return spread;
}


/// The rows of the steps: the states weighted by their probabilities lc (steps, 11).
std::vector<std::vector<double>> aux_weighted(const std::vector<double> &lc, std::size_t steps) {
    const std::vector<std::vector<double>> states = aux_states();
    std::vector<std::vector<double>> rows(steps, std::vector<double>(16, 0.0));
    for (std::size_t t = 0; t < steps; ++t) {
        for (std::size_t i = 0; i < states.size(); ++i) {
            for (std::size_t k = 0; k < 16; ++k) {
                rows[t][k] += lc[11 * t + i] * states[i][k];
            }
        }
    }
    return rows;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the road has 8 deviation segments.
void aux_check_road(int64_t deviations) {
    if (deviations != 8) {
        CORA_FAIL(Error::not_supported,
                  "deviation probabilities are defined for 8 deviation segments, not " +
                      std::to_string(deviations));
    }
}

/// Raises unless the road fits and there is a run.
void aux_check_runs(int64_t deviations, int64_t runs) {
    aux_check_road(deviations);
    if (runs < 1) {
        CORA_FAIL(Error::wrong_value, "runs must be at least 1");
    }
}

/// Raises unless the road fits and the lane change is (steps, 11).
void aux_check_inputs(int64_t deviations, const Tensor &lane_change) {
    aux_check_road(deviations);
    if (!(lane_change.ndim() == 2 && lane_change.size(1) == 11)) {
        CORA_FAIL(Error::dimension_mismatch, "lane_change must be (steps, 11)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

DeviationProbability Road::deviation_probability(int64_t runs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_runs(deviations_, runs);
    }

    // 1. the same probabilities in every run
    const std::vector<std::vector<double>> rows(std::size_t(runs), kStandard);
    // 2. and spread over the body
    const auto spread = aux_spread(rows, aux_field(-2.0, 2.0, 8), aux_field(-2.0, 2.0, 7));
    return {aux_rows(rows, 0, 8, like_), aux_rows(spread, 0, 7, like_), Tensor(), Tensor()};
}

DeviationProbability Road::deviation_probability(const Tensor &lane_change) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(deviations_, lane_change);
    }

    // 1. the 16 cells in every step, the states weighted by their probabilities
    const std::vector<std::vector<double>> rows =
        aux_weighted(lane_change.data(), std::size_t(lane_change.size(0)));
    // 2. spread over the body, and split into the two lanes
    const auto spread = aux_spread(rows, aux_field(-4.0, 4.0, 16), aux_field(-4.0, 4.0, 14));
    return {aux_rows(rows, 0, 8, like_), aux_rows(spread, 0, 7, like_), aux_rows(rows, 8, 8, like_),
            aux_rows(spread, 7, 7, like_)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
