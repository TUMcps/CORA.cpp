// enclose_points - a capsule that contains a cloud of points, as CORA's capsule.enclosePoints
//
// Radius the largest distance of a point from the segment c - g to c + g. No points give the
// empty capsule, one point a capsule that is that point. CORA's radius is the largest length of
// the projection onto the axis, which is |g|, far more; for n = 1 its generator is max(points) -
// c, which misses the minimum (docs/cora-differences.md)
//
// Syntax:
//           Capsule C = Capsule::enclose_points(rows);
//
// Inputs:
//           rows - the points as rows (..., N, n)
//
// Outputs:
//           C - center the mean c, generator g from c to the farthest point (the first of them)
//
// See also: Interval::enclose_points, Zonotope::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::enclose_points are wrong.
void aux_check_inputs(const Tensor &rows) {
    if (!(rows.defined() && rows.ndim() >= 2))
        CORA_FAIL(Error::wrong_value,
                  std::string("enclose_points: the points must be a matrix (..., N, n) of rows"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::enclose_points(const Tensor &rows) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(rows);

    // CORA's columns (..., n, N)
    const Tensor points = rows.matrix_transpose();
    std::vector<int64_t> column_shape = points.shape(), radius_shape = column_shape;
    column_shape.back() = 1;
    radius_shape.back() = 1;
    radius_shape[radius_shape.size() - 2] = 1;
    const int64_t N = points.size(-1);
    if (N == 0)
        return {Unchecked{}, points.zeros_like(column_shape), points.zeros_like(column_shape),
                points.zeros_like(radius_shape), EmptyMask::all_members()};
    const Tensor c = points.sum(-1, true) / double(N);
    const Tensor d = points.subtract(c);
    // the first point of the largest squared distance from the mean
    const Tensor length2 = d.multiply(d).sum(-2, true);
    const Tensor farthest = length2.argmax(-1, true).broadcast_to(column_shape);
    const Tensor g = d.take_along_axis(farthest, -1);
    const Tensor t = priv_axis_parameter(g, d);
    const Tensor r = priv_norm(d.subtract(t.multiply(g))).max(-1, true);
    return {Unchecked{}, c, g, r};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
