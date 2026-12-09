// partition - an interval cut into intervals of an equal grid
//
// Each coordinate is cut into `splits` pieces, which gives splits^n intervals in the order of
// nested loops over the coordinates, the first coordinate slowest. Piece k of a coordinate runs
// from inf + f_lo(k) w to inf + f_hi(k + 1) w for the width w = sup - inf. The fractions at the cut
// k are the smaller (f_lo) and the larger (f_hi) of k / splits and 1 - (splits - k) / splits, so
// that neighbouring pieces overlap or touch and the pieces cover the interval whatever the
// rounding.
//
// Syntax:
//           P = I.partition(splits);
//
// Inputs:
//           I - a nonempty interval of dimension n (Error::not_supported for an empty interval or
//             an interval matrix)
//           splits - the number of pieces per coordinate, at least 1 (Error::wrong_value); splits^n
//             above numerics::kMaxPieces is Error::out_of_memory
//
// Outputs:
//           P - the splits^n intervals, each with bounds (batch..., n)
//
// See also: split, enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/partition.m
// CORALean: ContSet/Interval/Float/Operations/Partition.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The fractions of the width at the cuts 0..splits: the smaller and the larger of k/splits and
/// 1 - (splits-k)/splits.
std::pair<std::vector<double>, std::vector<double>> aux_fractions(int64_t splits) {
    std::vector<double> smaller, larger;
    for (int64_t k = 0; k <= splits; ++k) {
        const double up = double(k) / double(splits);
        const double down = 1.0 - double(splits - k) / double(splits);
        smaller.push_back(std::fmin(up, down));
        larger.push_back(std::fmax(up, down));
    }
    return {smaller, larger};
}

/// The number of pieces: splits^n.
int64_t aux_count(int64_t n, int64_t splits) {
    int64_t count = 1;
    for (int64_t i = 0; i < n; ++i) {
        count *= splits;
    }
    return count;
}

/// The cuts of the piece number `piece` in every coordinate, as the lower and upper fraction of the
/// width; the first coordinate counts slowest.
std::pair<std::vector<double>, std::vector<double>> aux_cuts(int64_t piece, int64_t n,
                                                             int64_t splits,
                                                             const std::vector<double> &smaller,
                                                             const std::vector<double> &larger) {
    std::vector<int64_t> cut(n, 0);
    std::vector<double> from(n), to(n);
    for (int64_t i = 0, rest = piece; i < n; ++i) {
        const int64_t j = n - 1 - i;
        cut[j] = rest % splits;
        rest /= splits;
    }
    for (int64_t i = 0; i < n; ++i) {
        from[i] = smaller[cut[i]];
        to[i] = larger[cut[i] + 1];
    }
    return {from, to};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the number of splits is not positive, the interval is empty or a matrix, or the pieces
/// are too many.
void aux_check_inputs(const Interval &self, int64_t splits, int elem_rank) {
    if (!(splits >= 1)) {
        CORA_FAIL(Error::wrong_value, "partition: the number of splits must be positive, got " +
                                          std::to_string(splits));
    }
    if (!(!self.is_empty() && elem_rank == 1)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("partition: only a nonempty interval (not a matrix) can be partitioned"));
    }

    // splits^n pieces
    const int64_t n = self.dim();
    int64_t count = 1;
    for (int64_t i = 0; i < n; ++i) {
        if (!(count <= numerics::kMaxPieces / splits)) {
            CORA_FAIL(Error::out_of_memory, "partition: " + std::to_string(splits) + "^" +
                                                std::to_string(n) + " intervals are more than " +
                                                std::to_string(numerics::kMaxPieces));
        }
        count *= splits;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Interval> Interval::partition(int64_t splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, splits, elem_rank_);
    }

    // 1. dimension
    const int64_t n = dim();
    // 2. the number of pieces
    const int64_t count = aux_count(n, splits);
    // 3. the fractions of the cuts
    const auto [smaller, larger] = aux_fractions(splits);
    // 4. the widths
    const Tensor width = sup_ - inf_;
    // 5. the pieces
    std::vector<Interval> pieces;
    // 6. one piece per cell
    for (int64_t piece = 0; piece < count; ++piece) {
        const auto [from, to] = aux_cuts(piece, n, splits, smaller, larger);
        pieces.push_back(with(inf_ + width.multiply(Tensor::like(inf_, from, {n})),
                              inf_ + width.multiply(Tensor::like(inf_, to, {n}))));
    }
    // 7. the pieces
    return pieces;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
