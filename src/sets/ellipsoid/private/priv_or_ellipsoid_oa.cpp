// priv_or_ellipsoid_oa - the ellipsoid of least volume around ellipsoids and points
//
// For the ellipsoids { q_i + G_i u | |u| <= 1 } and E = { x | |A x + b| <= 1 } the program is [1]
//
//           max log det A   s.t.   { A q_i + b + A G_i u | |u| <= 1 } in the unit ball, all i,
//
// linear matrix inequalities in A, b and one lambda per ellipsoid (priv_ball_block; none for a
// point). It is solved in coordinates of the affine hull of the list, so flat ellipsoids need no
// widening, and E is flat where the hull is. The solver is only accurate to its tolerance: E is
// scaled about its center until it holds the farthest point of every ellipsoid.
//
// Syntax:
//           Ellipsoid E = priv_or_ellipsoid_oa(list);
//
// Inputs:
//           list - nonempty ellipsoids of dimension n (points too), at least one
//
// Outputs:
//           E - the ellipsoid; a single or common point stays that point
//
// Guarantee: outer
//
// See also: Ellipsoid::unite, priv_hull_frame
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004,
//        Sec. 8.4.1.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_orEllipsoidOA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set { q + G u | |u| <= 1 }: center (r, 1), generators (r, m), none for a point.
struct Image {
    Tensor q, G;
};

/// The center of E as a column.
Tensor aux_center(const Ellipsoid &E) { return E.q().expand_dims(-1); }

/// The directions of the affine hull of the list: the generators and the offsets of the centers.
Tensor aux_directions(const std::vector<Ellipsoid> &list) {
    std::vector<Tensor> columns;
    for (const Ellipsoid &E : list) {
        columns.push_back(priv_range_factor(E));
        columns.push_back(aux_center(E) - aux_center(list.front()));
    }
    return Tensor::concat(columns, 1);
}

/// Whether the solver ended at a feasible point whose value -log det A is within a share of 1e-5 of
/// the optimum: enough for an ellipsoid that is scaled until it holds the sets.
bool aux_is_close(const SemidefProgResult &r, const Tensor &A) {
    constexpr double share = 1e-5; // NOLINT(tolerance): a hundred times the gap of an answer
    if (r.status != SemidefProgResult::Status::not_solved || r.x.empty() ||
        !(r.violation <= numerics::kSemidefAccept)) {
        return false;
    }
    const double value = -SemidefVariables::value(A, r).eigh().first.log().sum().item();
    return std::abs(value - r.dual) <= share * (1.0 + std::abs(value) + std::abs(r.dual));
}

/// A and b of the least ellipsoid |A y + b| <= 1 around the images.
std::pair<Tensor, Tensor> aux_least(const std::vector<Image> &images, int64_t r) {
    const Tensor &like = images.front().q;
    // a point needs no lambda
    const auto spread = std::count_if(images.begin(), images.end(),
                                      [](const Image &i) { return i.G.shape()[1] > 0; });
    SemidefVariables v(like, r * (r + 1) / 2 + r + int64_t(spread));
    const Tensor A = v.symmetric(r), b = v.matrix(r, 1);
    std::vector<SemidefBlock> blocks = {{A, 1.0}};
    for (const Image &image : images) {
        const Tensor lambda =
            image.G.shape()[1] > 0 ? v.scalar() : v.constant(like.zeros_like({1, 1}));
        blocks.push_back({priv_ball_block(v, A.matmul(image.q) + b, A.matmul(image.G), lambda)});
    }
    const SemidefProgResult result = semidefprog(v.minimize({}, blocks));
    if (result.status != SemidefProgResult::Status::optimal && !aux_is_close(result, A)) {
        CORA_FAIL(Error::solver_issue, "the semidefinite program was not solved");
    }
    return {SemidefVariables::value(A, result), SemidefVariables::value(b, result)};
}

/// The ellipsoids of the list in the coordinates of the frame.
std::vector<Image> aux_images(const std::vector<Ellipsoid> &list, const HullFrame &frame) {
    std::vector<Image> images;
    images.reserve(list.size());
    for (const Ellipsoid &E : list) {
        images.push_back(
            {frame.N.matmul(aux_center(E) - frame.origin), frame.N.matmul(priv_range_factor(E))});
    }
    return images;
}

/// The squared length of the farthest point of the images from the center, in the norm |A y + b|.
double aux_reach(const std::vector<Image> &images, const Tensor &A, const Tensor &b) {
    double reach = 0.0;
    for (const Image &image : images) {
        reach = std::max(reach, priv_greatest_image(A.matmul(image.G), A.matmul(image.q) + b));
    }
    return reach;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_or_ellipsoid_oa(const std::vector<Ellipsoid> &list) {
    // 1. the directions and the dimension of the hull
    const Tensor directions = aux_directions(list);
    const int64_t r = directions.shape()[1] == 0 ? 0 : directions.matrix_rank();
    // 2. a single ellipsoid, or the same point several times
    if (r == 0 || list.size() == 1) {
        return list.front();
    }
    // 3. the list in the coordinates of its hull
    const HullFrame frame = priv_hull_frame(aux_center(list.front()), directions);
    const std::vector<Image> images = aux_images(list, frame);
    // 4. the program
    const auto [A, b] = aux_least(images, r);
    const Tensor inverse = A.pinv();
    // 5. made safe: the farthest point of an ellipsoid scales the shape matrix
    const Tensor Q = inverse.matmul(inverse.matrix_transpose()) * aux_reach(images, A, b);
    // 6. the ellipsoid in the space
    return frame.lift(inverse.matmul(b).negative(), Q, list.front().tol());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
