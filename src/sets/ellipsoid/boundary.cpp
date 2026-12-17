// boundary - points on the boundary of an ellipsoid
//
// N points of the surface and the directions in which they are the support points. In the
// coordinates of the principal axes the directions l are the center points of an equal-area
// partition of the unit sphere of the dimension of the range of Q (in dimension 1 the points -1 to
// 1 spaced evenly), and the boundary point of l is Q l / sqrt(l' Q l); the directions along null
// directions of Q are 0. The points of a point ellipsoid are its center.
//
// Syntax:
//           [Y, L] = E.boundary(N);
//
// Inputs:
//           E - ellipsoid of dimension n, single and not empty
//           N - number of points, at least 1
//
// Outputs:
//           Y - points on the boundary, one per row (N, n)
//           L - the directions of the support points, one per row (N, n)
//
// See also: vertices, rand_point, polygon

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_boundary.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "global/eq_point_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Directions --------------------------------------------------------------------------------------

/// The N unit directions of dimension d, one per row: the points of the equal-area partition of the
/// sphere S^(d - 1), or for d = 1 the points -1 to 1 spaced evenly (all of the N for even N, the
/// first N of N + 1 for odd N).
std::vector<double> aux_directions(int64_t d, int64_t N) {
    std::vector<double> out;
    if (d == 1) {
        const int64_t steps = N % 2 == 0 ? N : N + 1;
        for (int64_t i = 0; i < N; ++i) {
            out.push_back(-1.0 + 2.0 * double(i) / double(steps - 1));
        }
        return out;
    }
    for (const std::vector<double> &p : eq_point_set(int(d - 1), int(N))) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}


// Points ------------------------------------------------------------------------------------------

/// The point ellipsoid: N copies of its center, and no direction.
std::pair<Tensor, Tensor> aux_point(const Ellipsoid &E, int64_t N) {
    const int64_t n = E.dim();
    return {E.q().expand_dims(0) + E.Q().zeros_like({N, n}), E.Q().zeros_like({N, n})};
}

/// The N points of the boundary of the full-dimensional ellipsoid of the shape Qnd (rank, rank)
/// around 0 and the directions they support, one per row.
std::pair<Tensor, Tensor> aux_range_points(const Tensor &Qnd, int64_t N) {
    const int64_t rank = Qnd.shape()[0];
    const Tensor D = Tensor::like(Qnd, aux_directions(rank, N), {N, rank});
    const Tensor norms = D.matmul(Qnd).multiply(D).sum(1, true).sqrt();
    return {D.matmul(Qnd).divide(norms), D};
}

/// The points Y and directions D of the range coordinates, padded with the null directions and
/// turned by T back to the coordinates of the ellipsoid of the center q.
std::pair<Tensor, Tensor> aux_back(const Tensor &T, const Tensor &Y, const Tensor &D,
                                   const Tensor &q) {
    const Tensor pad = Y.zeros_like({Y.shape()[0], T.shape()[0] - Y.shape()[1]});
    const Tensor Tt = T.matrix_transpose();
    return {Tensor::concat({Y, pad}, 1).matmul(Tt) + q.expand_dims(0),
            Tensor::concat({D, pad}, 1).matmul(Tt)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::boundary are wrong.
void aux_check_inputs(const Ellipsoid &self, int64_t N) {
    if (!(N >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the number of points must be positive, got " + std::to_string(N));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> Ellipsoid::boundary(int64_t N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N);
    }

    // 1. a point has only its center, and no direction
    if (priv_is_point(*this)) {
        return aux_point(*this, N);
    }
    // 2. the principal axes T and the shape in them, the range part
    const int64_t rank = static_cast<int64_t>(priv_rank(Q_, tol_).item());
    const Tensor T = Q_.svd()[0];
    const Tensor Qnd =
        priv_congruence(T.matrix_transpose(), Q_).slice(0, 0, rank).slice(1, 0, rank);
    // 3. the boundary points and the directions they support in the range
    const auto [Y, D] = aux_range_points(Qnd, N);
    // 4. the null directions, and back to the coordinates of E
    return aux_back(T, Y, D, q_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
