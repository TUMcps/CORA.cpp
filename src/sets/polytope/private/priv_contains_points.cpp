// priv_contains_points - which points of a cloud a polytope in halfspace form holds, exactly
//
// The flags of priv_contains_exact, on every backend. The offsets of all points from the rows are
// computed at once where the points are, in units of a proven bound of their rounding error
// (priv_offset_ratios): beyond it a row holds or fails for certain. The points left open, near a
// face or on an equality, are decided on the host in exact arithmetic, and so are a few points
// (kFewRows), where that is faster. The offsets are in double precision, where float32 data are
// exact: torch may multiply float32 with fewer bits (autocast, TF32). Without double precision
// (mps) every point is open. No gradient.
//
// Syntax:
//           Tensor flags = priv_contains_points(C, points);
//           Tensor states = priv_point_states(C, points);
//
// Inputs:
//           C - the constraints of a single polytope
//           points - points (N, n), one per row, on the backend of C
//
// Outputs:
//           flags - (N) per point 1 if it lies in the polytope, else 0
//           states - (N) what the offsets prove: 1 inside, 0 outside, 2 open
//
// See also: priv_contains_exact, priv_offset_ratios, Polytope::contains

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance
// CORALean: ContSet/HPolytope/Float/Operations/ContainsPoint.lean (its verdict)
// CORA.cpp: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The precision of the offsets.
constexpr DType kPrecision = DType::float64; // NOLINT(backend): torch may cut a float32 product

/// The state of a point that the offsets leave open.
constexpr double kOpen = 2.0;

/// The rows of all points together up to which the exact arithmetic is faster than the tensors.
constexpr int64_t kFewRows = 512;

/// Per point the ratio of the row that is violated most, NaN if one is NaN. An equality counts by
/// its magnitude, so it can only fail: rounded numbers never prove one.
Tensor aux_worst(const Polytope::Constraints &C, const Tensor &x) {
    Tensor worst = x.full_like(Shape{x.size(0)}, -2.0); // without rows a point is inside
    if (C.b.numel() > 0) {
        worst = worst.maximum(priv_offset_ratios(C.A, C.b, x).max(-1));
    }
    if (C.be.numel() > 0) {
        worst = worst.maximum(priv_offset_ratios(C.Ae, C.be, x).abs().max(-1));
    }
    return worst;
}

/// The flags of the points in exact arithmetic, on the host.
std::vector<double> aux_exact(const Polytope::Constraints &C, const Tensor &points) {
    return priv_contains_exact(priv_host_h(C), priv_host_points(points.detach()));
}

/// The flags of the points from their states: the open points alone decided in exact arithmetic.
std::vector<double> aux_decide(const Polytope::Constraints &C, const Tensor &points,
                               std::vector<double> states) {
    std::vector<int64_t> open;
    for (std::size_t k = 0; k < states.size(); ++k) {
        if (states[k] == kOpen) {
            open.push_back(int64_t(k));
        }
    }
    const std::vector<double> exact = aux_exact(C, points.detach().take(open, 0));
    for (std::size_t k = 0; k < open.size(); ++k) {
        states[std::size_t(open[k])] = exact[k];
    }
    return states;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_point_states(const Polytope::Constraints &C, const Tensor &points) {
    // 1. without double precision nothing is proven
    if (points.device_id().name().starts_with("mps")) {
        return points.full_like(Shape{points.size(0)}, kOpen);
    }
    // 2. the worst row of every point
    const Tensor worst = aux_worst(C, points.detach().to(kPrecision));
    // 3. it holds, or it fails
    const Tensor inside = worst.scalar_op(Tensor::Binary::less, -1.0);
    const Tensor outside = worst.scalar_op(Tensor::Binary::greater, 1.0);
    // 4. 1 inside, 0 outside, else open
    return kOpen - inside - outside * kOpen;
}

Tensor priv_contains_points(const Polytope::Constraints &C, const Tensor &points) {
    // 1. one flag per point
    const Shape count{points.size(0)};
    // 2. a few points are decided at once
    if (points.size(0) * (C.b.numel() + C.be.numel()) <= kFewRows) {
        return Tensor::like(points, aux_exact(C, points), count);
    }
    // 3. what the offsets prove
    const Tensor states = priv_point_states(C, points);
    // 4. the flags, if that is every point
    if (states.max().item() < kOpen) {
        return states.to(points.dtype());
    }
    // 5. else the open points are decided on the host
    return Tensor::like(points, aux_decide(C, points, states.data()), count);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
