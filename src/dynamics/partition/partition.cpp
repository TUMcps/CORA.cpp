// partition - the constructors of Partition
//
//           cell(k) = [d_1(k_1), d_1(k_1 + 1)] x ... x [d_n(k_n), d_n(k_n + 1)]
//
// Dimension j is cut at its dividers d_j into nr_of_segments[j] segments; a cell is a box of one
// segment per dimension. Cells are numbered 0, ..., nr_of_cells() - 1 with the first dimension
// fastest, their segments from 0 in each dimension; -1 stands for the outside of the state space
// (docs/cora-differences.md). An even cut puts divider k of dimension j at
// inf_j + k (sup_j - inf_j) / segments_j, the last one at sup_j.
//
// Syntax:
//           Partition C(I, segments);
//           Partition C(bounds, segments);
//           Partition C(dividers);
//
// Inputs:
//           I - the state space, a bounded interval of dimension n
//           bounds - the state space as a matrix (n, 2) of lower and upper bounds
//           segments - the number of segments of each dimension, each at least 1
//           dividers - for each dimension its finite dividers, at least two, not decreasing
//
// Outputs:
//           C - the partition
//
// See also: Interval::partition

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/partition.m
// CORALean: DiscrDynamics/GridPartition/Operations/OfInterval.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dtype of the sets of a partition given by numbers: double on the current backend.
CORA_FROM_NUMBERS Tensor aux_double() { return Tensor::from_data({0.0}, Shape{1}); }

/// The dividers of every dimension of an even cut.
std::vector<std::vector<double>> aux_even_cuts(const std::vector<double> &lo,
                                               const std::vector<double> &hi,
                                               const std::vector<int64_t> &segments) {
    std::vector<std::vector<double>> dividers;
    for (std::size_t j = 0; j < segments.size(); ++j) {
        const double width = (hi[j] - lo[j]) / double(segments[j]);
        std::vector<double> d;
        d.reserve(std::size_t(segments[j]) + 1);
        for (int64_t k = 0; k < segments[j]; ++k) {
            d.push_back(lo[j] + double(k) * width);
        }
        d.push_back(hi[j]);
        dividers.push_back(std::move(d));
    }
    return dividers;
}


// Checks ------------------------------------------------------------------------------------------

/// The interval of the bounds (n, 2).
Interval aux_interval(const Tensor &bounds) {
    if (!(bounds.defined() && bounds.ndim() == 2 && bounds.size(1) == 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the bounds must be a matrix (n, 2) of lower and upper bounds"));
    }
    return {bounds.slice(-1, 0, 1).squeeze(-1), bounds.slice(-1, 1, 2).squeeze(-1)};
}

/// Raises if the state space or the segments are wrong.
void aux_check_inputs(const Interval &I, const std::vector<int64_t> &segments) {
    if (!(I.elem_rank() == 1 && I.inf().ndim() == 1 && !I.is_empty() && I.is_bounded().all())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the state space must be one nonempty bounded interval"));
    }
    if (!(segments.size() == std::size_t(I.dim()) && I.dim() >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "one number of segments per dimension is needed, got " +
                      std::to_string(segments.size()) + " for dimension " +
                      std::to_string(I.dim()));
    }
    for (const int64_t s : segments) {
        if (!(s >= 1 && s <= numerics::kMaxPieces)) {
            CORA_FAIL(Error::wrong_value, std::string("every dimension needs at least 1 segment"));
        }
    }
}

/// Raises if the dividers are wrong.
void aux_check_inputs(const std::vector<std::vector<double>> &dividers) {
    if (dividers.empty()) {
        CORA_FAIL(Error::wrong_input_in_constructor, std::string("no dimension given"));
    }
    for (const std::vector<double> &d : dividers) {
        bool ok = d.size() >= 2;
        for (std::size_t k = 0; k < d.size(); ++k) {
            ok = ok && std::isfinite(d[k]) && (k == 0 || d[k - 1] <= d[k]);
        }
        if (!ok) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("the dividers of a dimension must be at least two finite, "
                                  "not decreasing numbers"));
        }
    }
}

/// Raises if there are more cells than a list may hold.
void aux_check_size(const std::vector<std::vector<double>> &dividers) {
    int64_t cells = 1;
    for (const std::vector<double> &d : dividers) {
        const int64_t segments = int64_t(d.size()) - 1;
        if (!(cells <= numerics::kMaxPieces / segments)) {
            CORA_FAIL(Error::out_of_memory,
                      "a partition has at most " + std::to_string(numerics::kMaxPieces) + " cells");
        }
        cells *= segments;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Partition::Partition(const Interval &I, const std::vector<int64_t> &segments) : like_(I.inf()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I, segments);
    }

    // 1. even cuts of every dimension
    dividers_ = aux_even_cuts(I.inf().data(), I.sup().data(), segments);
    // 2. the number of cells must stay small
    aux_check_size(dividers_);
}

Partition::Partition(const Tensor &bounds, const std::vector<int64_t> &segments)
    : Partition(aux_interval(bounds), segments) {}

Partition::Partition(std::vector<std::vector<double>> dividers)
    : dividers_(std::move(dividers)), like_(aux_double()) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dividers_);
    }

    // 1. the number of cells must stay small
    aux_check_size(dividers_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
