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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::enclose_points are wrong.
void aux_check_inputs(const Tensor &rows) {
    if (!(rows.defined() && rows.ndim() >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("enclose_points: the points must be a matrix (..., N, n) of rows"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The shape (..., n, 1) of the center and the generator of the capsule of the points (..., n, N).
std::vector<int64_t> aux_column_shape(const Tensor &points) {
    std::vector<int64_t> shape = points.shape();
    shape.back() = 1;
    return shape;
}

/// The shape (..., 1, 1) of the radius of the capsule of the points (..., n, N).
std::vector<int64_t> aux_radius_shape(const Tensor &points) {
    std::vector<int64_t> shape = aux_column_shape(points);
    shape[shape.size() - 2] = 1;
    return shape;
}

/// The generator toward the first point of the largest squared distance from the mean, d the
/// points minus the mean (..., n, N): the column (..., n, 1).
Tensor aux_farthest_generator(const Tensor &d) {
    const Tensor length2 = d.multiply(d).sum(-2, true);
    const Tensor farthest = length2.argmax(-1, true).broadcast_to(aux_column_shape(d));
    return d.take_along_axis(farthest, -1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Capsule::enclose_points(const Tensor &rows) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(rows);
    }

    // 1. points as CORA's columns (..., n, N)
    const Tensor points = rows.matrix_transpose();
    // 2. number of points
    const int64_t N = points.size(-1);
    // 3. no points: the empty capsule
    if (N == 0) {
        return {Unchecked{}, points.zeros_like(aux_column_shape(points)),
                points.zeros_like(aux_column_shape(points)),
                points.zeros_like(aux_radius_shape(points)), EmptyMask::all_members()};
    }
    // 4. center: the mean
    const Tensor c = points.sum(-1, true) / double(N);
    // 5. points relative to the mean
    const Tensor d = points.subtract(c);
    // 6. generator: toward the farthest point
    const Tensor g = aux_farthest_generator(d);
    // 7. position of each point along the axis
    const Tensor t = priv_axis_parameter(g, d);
    // 8. radius: the largest distance from the axis
    const Tensor r = priv_norm(d.subtract(t.multiply(g))).max(-1, true);
    // 9. capsule
    return {Unchecked{}, c, g, r};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
