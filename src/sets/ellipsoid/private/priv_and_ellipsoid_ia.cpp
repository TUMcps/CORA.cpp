// priv_and_ellipsoid_ia - the ellipsoid of greatest volume inside an intersection of ellipsoids
//
// For full-dimensional ellipsoids { x | |H_i (x - q_i)| <= 1 } and E = { B u + d | |u| <= 1 } the
// program is [1]
//
//           max log det B   s.t.   { H_i (d - q_i) + H_i B u | |u| <= 1 } in the unit ball, all i,
//
// linear matrix inequalities in B, d and one lambda per ellipsoid (priv_ball_block), solved in the
// coordinates in which the first ellipsoid is the unit ball. If a flat ellipsoid is among them, the
// others are cut by the hyperplanes of its affine hull, exactly, and the program is solved there.
// The solver is only accurate to its tolerance: E is shrunk about its center until no point of it
// leaves an ellipsoid. A point that the ellipsoids share, or none, needs no program.
//
// Syntax:
//           Ellipsoid E = priv_and_ellipsoid_ia(list);
//
// Inputs:
//           list - ellipsoids of dimension n, at least one; empty, flat ones and points too
//
// Outputs:
//           E - the ellipsoid, empty if the ellipsoids do not meet; ellipsoids that only touch
//             are Error::solver_issue
//
// Guarantee: inner
//
// See also: Ellipsoid::intersect, priv_hull_frame
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004,
//        Sec. 8.4.2.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_andEllipsoidIA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center of E as a column.
Tensor aux_center(const Ellipsoid &E) { return E.q().expand_dims(-1); }


// Points and flat ellipsoids ----------------------------------------------------------------------

/// The result if an ellipsoid is empty or a point: the point if all others hold it, else empty.
std::optional<Ellipsoid> aux_point_or_empty(const std::vector<Ellipsoid> &list) {
    const Ellipsoid none = Ellipsoid::empty(list.front().dim());
    if (std::any_of(list.begin(), list.end(), priv_is_empty)) {
        return none;
    }
    const auto point = std::find_if(list.begin(), list.end(), priv_is_point);
    if (point == list.end()) {
        return std::nullopt;
    }
    const double eps = machine_eps(point->Q().dtype());
    const bool shared = std::all_of(list.begin(), list.end(), [&](const Ellipsoid &E) {
        return E.contains(point->q(), "exact", eps).all();
    });
    return shared ? *point : none;
}

/// The ellipsoids, all but `flat` cut by the affine hull of the flat one, in its coordinates; the
/// frame has orthonormal directions.
std::pair<std::vector<Ellipsoid>, HullFrame> aux_in_hull(const std::vector<Ellipsoid> &list,
                                                         std::size_t flat) {
    // 1. the directions of the hull and the normals of its hyperplanes
    const Ellipsoid &E = list[flat];
    const int64_t n = E.dim(), r = priv_range_factor(E).shape()[1];
    const Tensor U = E.Q().svd()[0], T = U.slice(1, 0, r);
    const HullFrame frame{aux_center(E), T, T.matrix_transpose()};
    // 2. every other ellipsoid cut by one hyperplane after the other, then projected
    std::vector<Ellipsoid> inside;
    for (std::size_t i = 0; i < list.size(); ++i) {
        Ellipsoid cut = list[i];
        for (int64_t k = r; k < n && i != flat && !priv_is_empty(cut); ++k) {
            const Tensor normal = U.slice(1, k, k + 1).squeeze(-1);
            cut = priv_and_hyperplane(cut, normal, normal.multiply(E.q()).sum().item());
        }
        inside.push_back(priv_is_empty(cut)
                             ? Ellipsoid::empty(r)
                             : Ellipsoid(frame.N.matmul(aux_center(cut) - frame.origin).squeeze(-1),
                                         priv_congruence(frame.N, cut.Q()), cut.tol()));
    }
    return {inside, frame};
}


// The program -------------------------------------------------------------------------------------

/// The set { y | |H y - h| <= 1 }.
struct Ball {
    Tensor H, h;
};

/// The center d and the matrix B of the greatest ellipsoid in the balls, none if they do not meet.
std::optional<std::pair<Tensor, Tensor>> aux_greatest(const std::vector<Ball> &balls, int64_t n) {
    SemidefVariables v(balls.front().H, n * (n + 1) / 2 + n + int64_t(balls.size()));
    const Tensor B = v.symmetric(n), d = v.matrix(n, 1);
    std::vector<SemidefBlock> blocks = {{B, 1.0}};
    for (const Ball &ball : balls) {
        const Tensor center = ball.H.matmul(d) - v.constant(ball.h);
        blocks.push_back({priv_ball_block(v, center, ball.H.matmul(B), v.scalar())});
    }
    const SemidefProgResult r = semidefprog(v.minimize({}, blocks));
    if (r.status == SemidefProgResult::Status::infeasible) {
        return std::nullopt;
    }
    if (r.status != SemidefProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue, std::string("the ellipsoid of greatest volume was not found "
                                                   "(ellipsoids that touch have none)"));
    }
    return std::make_pair(SemidefVariables::value(d, r), SemidefVariables::value(B, r));
}

/// The factor of B at which { d + B u } lies in every ball: for the offset a = |H d - h| and the
/// farthest point f it is (1 - a) / (f - a), by the convexity of the norm; at most 1.
double aux_shrink(const std::vector<Ball> &balls, const Tensor &d, const Tensor &B) {
    double factor = 1.0;
    for (const Ball &ball : balls) {
        const Tensor offset = ball.H.matmul(d) - ball.h;
        const double far = std::sqrt(priv_greatest_image(ball.H.matmul(B), offset));
        const double near = std::sqrt(offset.square().sum().item());
        if (far > 1.0) {
            factor = std::min(factor, std::max(0.0, 1.0 - near) / (far - near));
        }
    }
    return factor;
}

/// The greatest ellipsoid inside full-dimensional ellipsoids.
Ellipsoid aux_inside(const std::vector<Ellipsoid> &list) {
    // the coordinates in which the first ellipsoid is the unit ball
    const Ellipsoid &first = list.front();
    const HullFrame frame{aux_center(first), priv_range_factor(first), {}};
    std::vector<Ball> balls;
    for (const Ellipsoid &E : list) {
        const Tensor inverse = priv_range_factor(E).pinv();
        balls.push_back({inverse.matmul(frame.M), inverse.matmul(aux_center(E) - frame.origin)});
    }
    const auto best = aux_greatest(balls, first.dim());
    if (!best) {
        return Ellipsoid::empty(first.dim());
    }
    // made safe, and back
    const auto &[d, B] = *best;
    const Tensor inner = B * aux_shrink(balls, d, B);
    return frame.lift(d, inner.matmul(inner.matrix_transpose()), first.tol());
}

/// The greatest ellipsoid with a flat one in the list, at the position flat: that in its hull.
Ellipsoid aux_flat(const std::vector<Ellipsoid> &list, std::size_t flat) {
    const auto [inside, frame] = aux_in_hull(list, flat);
    const Ellipsoid E = priv_and_ellipsoid_ia(inside);
    return priv_is_empty(E) ? Ellipsoid::empty(list.front().dim())
                            : frame.lift(aux_center(E), E.Q(), E.tol());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_and_ellipsoid_ia(const std::vector<Ellipsoid> &list) {
    // 1. an empty ellipsoid or a point decides
    if (const std::optional<Ellipsoid> done = aux_point_or_empty(list)) {
        return *done;
    }
    // 2. one ellipsoid is its own answer
    if (list.size() == 1) {
        return list.front();
    }
    // 3. a flat ellipsoid: the same in its affine hull
    const auto flat = std::find_if(list.begin(), list.end(), [](const Ellipsoid &E) {
        return priv_range_factor(E).shape()[1] < E.dim();
    });
    // 4. else the program
    return flat != list.end() ? aux_flat(list, std::size_t(flat - list.begin())) : aux_inside(list);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
