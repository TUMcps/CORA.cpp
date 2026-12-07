// hausdorff_distance - the Hausdorff distance of a polytope to a polytope, a box or points
//
// The distance is the largest distance of a vertex of one set to the other set, each a quadratic
// program (a least-distance problem). It is Inf if a set is unbounded and the other is not or they
// differ, or if exactly one is empty; the empty set to the empty set is 0, and an unbounded P to no
// points is Inf. Two unbounded sets are at distance 0 if each holds the other (up to 1e-10). Not a
// batch.
//
// Syntax:
//           d = P.hausdorff_distance(P2);
//           d = P.hausdorff_distance(I);
//           d = P.hausdorff_distance(points);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           P2 - polytope of dimension n
//           I - box of dimension n
//           points - points (N, n), one per row
//
// Outputs:
//           d - the Euclidean Hausdorff distance
//
// See also: Polytope::contains, Zonotope::hausdorff_distance_to_box
//
// References: none (the one entry of the MATLAB file cannot be confirmed)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@polytope/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <algorithm>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The largest distance of the points to the polytope given by H.
double aux_farthest(const HostH &H, const Rows &points) {
    double value = 0.0;
    for (const Row &x : points) {
        value = std::max(value, priv_distance_to_polytope(H, x));
    }
    return value;
}


// Steps -------------------------------------------------------------------------------------------

/// The distance of two unbounded nonempty sets: 0 if they are the same, else infinite.
double aux_unbounded_distance(const Polytope &P1, const Polytope &P2) {
    return P1.contains(P2, "exact", numerics::kPolytopeHausdorff) &&
                   P2.contains(P1, "exact", numerics::kPolytopeHausdorff)
               ? 0.0
               : kInf;
}

/// The distance of two bounded nonempty sets: the farthest vertex of each from the other.
double aux_bounded_distance(const Polytope &P1, const Polytope &P2) {
    const HostH H1 = priv_host_h(P1.constraints()), H2 = priv_host_h(P2.constraints());
    return std::max(aux_farthest(H2, priv_polytope_vertices(P1)),
                    aux_farthest(H1, priv_polytope_vertices(P2)));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::hausdorff_distance are wrong.
void aux_check_inputs(const Polytope &self, const Tensor &points) {
    if (!(points.defined() && points.ndim() == 2 && points.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "hausdorff_distance: the points must be a matrix (N, " +
                      std::to_string(self.dim()) + "), one per row, got the shape " +
                      shape_text(points.shape()));
    }
}

/// Raises if the inputs of Polytope::hausdorff_distance are wrong.
void aux_check_inputs(const Polytope &self, const Polytope &P2) {
    if (!(P2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "hausdorff_distance: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(P2.dim()));
    }
}

/// Raises if the inputs of Polytope::hausdorff_distance are wrong.
void aux_check_inputs(const Polytope &self, const Interval &I) {
    if (!(I.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "hausdorff_distance: the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

double Polytope::hausdorff_distance(const Tensor &points) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, points);
    }

    // 1. unbounded: infinite
    if (!priv_polytope_is_bounded(*this)) {
        return kInf;
    }
    // 2. empty
    if (priv_polytope_is_empty(*this)) {
        return points.shape()[0] == 0 ? 0.0 : kInf;
    }
    // 3. the farthest point
    return aux_farthest(priv_host_h(constraints()), priv_host_points(points));
}

double Polytope::hausdorff_distance(const Polytope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P2);
    }

    // 1. whether the sets are empty
    const bool empty = priv_polytope_is_empty(*this), other_empty = priv_polytope_is_empty(P2);
    // 2. an empty set is at distance 0 from an empty one only
    if (empty || other_empty) {
        return empty && other_empty ? 0.0 : kInf;
    }
    // 3. the distance of two nonempty sets is finite only if both are bounded
    const bool bounded = priv_polytope_is_bounded(*this),
               other_bounded = priv_polytope_is_bounded(P2);
    // 4. two unbounded sets: 0 if they are the same
    if (!bounded && !other_bounded) {
        return aux_unbounded_distance(*this, P2);
    }
    // 5. one unbounded set
    if (!bounded || !other_bounded) {
        return kInf;
    }
    // 6. the farthest vertex of each set from the other
    return aux_bounded_distance(*this, P2);
}

double Polytope::hausdorff_distance(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I);
    }

    // 1. as a polytope
    return hausdorff_distance(priv_polytope_of_interval(I));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
