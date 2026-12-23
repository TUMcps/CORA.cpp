// boundary_point - the point where a ray leaves an interval
//
// The ray start + s dir, s >= 0, leaves the interval at the largest s with start + s dir in the
// interval. For each coordinate with dir > 0 the step is (sup - start) / dir, for dir < 0 it is
// (start - inf) / -dir, and the smallest of them is s. If no bound is finite along the ray, the
// point is +-Inf in the coordinates of dir and start where dir is 0. An empty interval gives NaN.
//
// Syntax:
//           x = I.boundary_point(dir);
//           x = I.boundary_point(dir, start);
//
// Inputs:
//           I - an interval of dimension n (not an interval matrix: Error::dimension_mismatch)
//           dir - direction (..., n), not zero (Error::wrong_value)
//           start - a point of I, (..., n); optional, default: the center of I, which must then not
//             be NaN (Error::wrong_value for an unbounded interval); a point outside I is
//             Error::wrong_value
//
// Outputs:
//           x - the point where the ray leaves I (..., n)
//
// See also: contains, center

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/boundaryPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"

#include <limits>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The step s of the ray start + s dir to each coordinate's bound (Inf where dir is 0 or the
/// bound is infinite), (..., n).
Tensor aux_step_to_bound(const Interval &I, const Tensor &dir, const Tensor &start) {
    const Tensor zero = dir.zeros_like();
    const Tensor moves_up = dir.greater(zero), moves_down = dir.less(zero);
    const Tensor distance = Tensor::where(moves_up, I.sup() - start, start - I.inf());
    const Tensor speed = Tensor::where(moves_up, dir, -dir);
    // the divisor is 1 where dir is 0, so that no NaN reaches the masked entries
    const Tensor safe = Tensor::where(moves_up.add(moves_down), speed, zero + 1.0);
    const Tensor inf = dir.full_like(dir.shape(), std::numeric_limits<double>::infinity());
    return Tensor::where(moves_up.add(moves_down), distance.divide(safe), inf);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::boundary_point are wrong.
void aux_check_inputs(const Interval &self, int elem_rank, const Tensor &dir,
                      const std::optional<Tensor> &start_point) {
    if (!(elem_rank == 1 && is_vector(dir, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dir must be a vector of the dimension " + std::to_string(self.dim()) +
                      " of the interval, got the shape " + shape_text(dir.shape()));
    }
    if (!(dir.abs().max(-1, true).min().item() > machine_eps(dir.dtype()))) {
        CORA_FAIL(Error::wrong_value, std::string("dir must be a nonzero vector"));
    }
    // the empty interval has no boundary: it needs no start point
    if (self.is_empty()) {
        return;
    }
    const Tensor start = start_point ? *start_point : self.center();
    if (!(start.isnan().max().item() == 0)) {
        CORA_FAIL(Error::wrong_value, std::string("an unbounded interval needs a start point"));
    }
    if (!(is_vector(start, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the start point must be a vector of the dimension " +
                                                 std::to_string(self.dim()) +
                                                 " of the interval, got the shape " +
                                                 shape_text(start.shape()));
    }
    // within the tolerance: a start on the boundary is computed with rounding
    if (!(self.contains(start, resolve_tol(std::nullopt, start.dtype())))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the start point must be contained in the interval"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Interval::boundary_point(const Tensor &dir, const std::optional<Tensor> &start_point) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, elem_rank_, dir, start_point);
    }

    // 1. the empty interval has no boundary: NaN
    if (is_empty()) {
        return dir.full_like(dir.shape(), std::numeric_limits<double>::quiet_NaN());
    }
    // 2. the start point
    const Tensor start = start_point ? *start_point : center();

    // 3. the step to the nearest bound along dir
    const Tensor step = aux_step_to_bound(*this, dir, start).min(-1, true);
    // 4. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 5. the ray never leaves where no bound is finite: it ends at +-Inf in the coordinates of dir
    const Tensor leaves = step.less(step.full_like(step.shape(), kInf));
    // 6. the point at infinity
    const Tensor at_infinity = Tensor::where(dir.equal(dir.zeros_like()), start, dir.sign() * kInf);
    // 7. the boundary point
    return Tensor::where(leaves, dir.multiply(step) + start, at_infinity);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
