// priv_intersection - the intersection of an ellipsoid with a cut set or an ellipsoid
//
// The hyperplane cuts the ellipsoid {q + G b | |b| <= 1} in the ball of the coordinates b: the
// section is an ellipsoid and exact. A halfspace cuts the ball in a cap, which the ellipsoid of the
// family p W1 + (1 - p) W2 of Kurzhanski and Varaiya contains ("outer", p the zero of the
// derivative of the volume) or which holds an ellipsoid ("inner"). Two ellipsoids are enclosed by
// the same family; a degenerate one first cuts the other by the hyperplanes of its null directions.
//
// Syntax:
//           Rootfnc r = priv_rootfnc(p, W1, q1, W2, q2);
//           double p = priv_comp_intersection_param(W1, q1, W2, q2);
//           Ellipsoid H = priv_and_hyperplane(E, a, beta);
//           Ellipsoid C = priv_and_halfspace(E, a, beta, side);
//           Ellipsoid I = priv_and_ellipsoid_oa(E1, E2);
//
// Inputs:
//           p - the parameter of the family, in [0, 1]
//           W1 - inverse shape matrix of the first ellipsoid (n, n), positive semidefinite
//           q1 - center of the first ellipsoid, a column (n, 1)
//           W2 - inverse shape matrix of the second ellipsoid (n, n), positive semidefinite
//           q2 - center of the second ellipsoid, a column (n, 1)
//           E - ellipsoid of dimension n, single and not empty
//           a - normal of the hyperplane or halfspace, of unit length (n)
//           beta - offset of the hyperplane or halfspace
//           side - "outer" (default) or "inner" approximation of the cap
//           E1 - ellipsoid of dimension n, single
//           E2 - ellipsoid of dimension n, single, one of the two full-dimensional
//
// Outputs:
//           r - the derivative of the volume and the ellipsoid of the parameter p
//           p - the parameter of least volume
//           H - the section of E with the hyperplane, empty if they do not meet
//           C - an ellipsoid for the cap of E in the halfspace
//           I - an ellipsoid that contains the intersection, empty if it is empty
//
// Guarantee: outer
//
// See also: Ellipsoid::intersect, priv_distance_hyperplane
//
// References:
//    [1] A. B. Kurzhanski, I. Valyi. "Ellipsoidal Calculus for Estimation and Control", Birkhauser,
//        1997.
//    [2] A. Kurzhanski, P. Varaiya. "On ellipsoidal techniques for reachability analysis. Part I:
//        External approximations", Optimization Methods and Software 17(2), 2002, pp. 177-206.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_rootfnc.m
// CORA: contSet/@ellipsoid/private/priv_compIntersectionParam.m
// CORA: contSet/@ellipsoid/private/priv_andHyperplane.m
// CORA: contSet/@ellipsoid/private/priv_andPolytope.m
// CORA: contSet/@ellipsoid/private/priv_andEllipsoidOA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The ball of an ellipsoid ------------------------------------------------------------------------

/// The ellipsoid {q + G b | |b| <= 1} cut by the hyperplane a'x = beta: in the coordinates b the
/// hyperplane is g'b = d.
struct BallCut {
    /// The generators (n, r).
    Tensor G;
    /// The unit normal in the coordinates of the ball (r, 1); undefined without extent.
    Tensor g;
    /// The length of the normal in the coordinates of the ball.
    double length;
    /// The offset of the hyperplane in the coordinates of the ball, unnormalized: beta - a'q.
    double offset;
    /// The rank r.
    int64_t rank;
};

/// The column vector of the unit vector a as (n, 1).
Tensor aux_column(const Tensor &a) { return a.reshape({a.shape().back(), 1}); }

/// The cut of the ball of E by the hyperplane of the normal a and offset beta.
BallCut aux_cut(const Ellipsoid &E, const Tensor &a, double beta) {
    const Tensor G = priv_range_factor(E);
    const int64_t r = G.shape()[1];
    const Tensor center = E.q().reshape({E.dim(), 1});
    const double offset = beta - aux_column(a).matrix_transpose().matmul(center).item();
    if (r == 0) {
        return {G, Tensor(), 0.0, offset, 0};
    }
    const Tensor g = G.matrix_transpose().matmul(aux_column(a));
    const double length = g.vector_norm(Tensor::Norm::two, -2).item();
    return {G, length > 0.0 ? g / length : g, length, offset, r};
}

/// The orthogonal matrix (r, r) whose first row is the unit vector g (r, 1), from the projector
/// onto the complement of g: its eigenvectors of the eigenvalue 0 are g, the others the rest.
Tensor aux_rotation_to_first(const Tensor &g) {
    const int64_t r = g.shape()[0];
    if (r == 1) {
        return g.matrix_transpose();
    }
    const Tensor projector = g.eye_like(r) - g.matmul(g.matrix_transpose());
    const Tensor U = projector.eigh().second;
    const Tensor rest = U.slice(1, 1, r);
    return Tensor::concat({g.matrix_transpose(), rest.matrix_transpose()}, 0);
}

/// The ellipsoid {q + G c + G H' w}: center shifted by G c, shape G H' Qw H G' for the shape Qw
/// in the rotated coordinates of the ball.
Ellipsoid aux_in_ball(const Ellipsoid &E, const BallCut &c, const Tensor &H, const Tensor &center,
                      const Tensor &shape) {
    const Tensor image = c.G.matmul(H.matrix_transpose());
    const Tensor Q = image.matmul(shape).matmul(image.matrix_transpose());
    const Tensor q = E.q().reshape({E.dim(), 1}) + image.matmul(center);
    return {q.reshape({E.dim()}), (Q + Q.matrix_transpose()) * 0.5, E.tol()};
}


// Hyperplane and halfspace ------------------------------------------------------------------------

/// The section of the ball by the hyperplane g'b = d: center d g / |g|^2, radius sqrt(1 - d^2 /
/// |g|^2) in the r - 1 directions orthogonal to g; as an ellipsoid of the rotated coordinates
/// (first the normal): shape diag(0, rho^2, ..., rho^2) and center (d / |g|) e1.
Ellipsoid aux_section(const Ellipsoid &E, const BallCut &c) {
    const double delta = c.offset / c.length;
    const double rho2 = std::max(0.0, 1.0 - delta * delta);
    const Tensor H = aux_rotation_to_first(c.g);
    const Tensor e1 = H.eye_like(c.rank).slice(1, 0, 1);
    const Tensor shape = (H.eye_like(c.rank) - e1.matmul(e1.matrix_transpose())) * rho2;
    return aux_in_ball(E, c, H, e1 * delta, shape);
}

/// The cap of the unit ball cut by c1 <= delta (rotated coordinates) if it is the interval
/// [-1, delta] of the first coordinate: exact, a point for delta = -1.
Ellipsoid aux_cap_interval(const Ellipsoid &E, const BallCut &c, const Tensor &H, double delta) {
    const Tensor e1 = H.eye_like(c.rank).slice(1, 0, 1);
    const double rad = 0.5 * (delta + 1.0);
    return aux_in_ball(E, c, H, e1 * (0.5 * (delta - 1.0)),
                       e1.matmul(e1.matrix_transpose()) * (rad * rad));
}

/// The cap of the ball cut by c1 <= delta (rotated coordinates) as the outer ellipsoid of the
/// parameter that minimizes the volume, in the coordinates shifted by -delta e1.
Ellipsoid aux_cap_outer(const Ellipsoid &E, const BallCut &c, const Tensor &H, double delta) {
    const int64_t r = c.rank;
    const Tensor e1 = H.eye_like(r).slice(1, 0, 1);
    // 1. the ball shifted: W1 = I, q1 = -delta e1; the strip between its lowest point and 0
    const Tensor W1 = H.eye_like(r), q1 = e1 * (-delta);
    const double lowest = -delta - 1.0;
    const Tensor W2 = e1.matmul(e1.matrix_transpose()) * (4.0 / (lowest * lowest));
    const Tensor q2 = e1 * (lowest / 2.0);
    // 2. the parameter of least volume and its ellipsoid
    const double p = priv_comp_intersection_param(W1, q1, W2, q2);
    const Rootfnc f = priv_rootfnc(p, W1, q1, W2, q2);
    // 3. back to the unshifted coordinates
    return aux_in_ball(E, c, H, f.q + e1 * delta, f.Q);
}

/// The cap as the inner ellipsoid in the family of the ball and the slab that the section cuts
/// off (the same coordinates as the outer one).
Ellipsoid aux_cap_inner(const Ellipsoid &E, const BallCut &c, const Tensor &H, double delta) {
    const int64_t r = c.rank;
    const Tensor e1 = H.eye_like(r).slice(1, 0, 1);
    const Tensor W1 = H.eye_like(r), q1 = e1 * (-delta);
    // 1. the slab -4 <= c1 <= 0 around q2 = -2 e1
    const Tensor q2 = e1 * (-2.0), W2 = e1.matmul(e1.matrix_transpose()) * 0.25;
    // 2. the weights of the two from the distances of the centers and the lowest point
    const double b1 = std::min(1.0, delta * delta);
    const double b2 = std::min(1.0, (1.0 - delta) * (1.0 - delta) / 4.0);
    const double t1 = (1.0 - b2) / (1.0 - b1 * b2), t2 = (1.0 - b1) / (1.0 - b1 * b2);
    // 3. the ellipsoid of the weighted sum
    const Tensor W = W1 * t1 + W2 * t2;
    const Tensor q = W.solve(W1.matmul(q1) * t1 + W2.matmul(q2) * t2);
    const double scale = 1.0 - t1 * q1.matrix_transpose().matmul(W1).matmul(q1).item() -
                         t2 * q2.matrix_transpose().matmul(W2).matmul(q2).item() +
                         q.matrix_transpose().matmul(W).matmul(q).item();
    return aux_in_ball(E, c, H, q + e1 * delta, W.inv() * scale);
}


// Ellipsoids --------------------------------------------------------------------------------------

/// The inverse of the shape matrix of the full-dimensional ellipsoid, symmetric.
Tensor aux_inverse_shape(const Tensor &Q) {
    const Tensor W = Q.inv();
    return (W + W.matrix_transpose()) * 0.5;
}

/// The value of the derivative of the volume at p, none where W has no inverse or y is not finite.
std::optional<double> aux_derivative(double p, const Tensor &W1, const Tensor &q1, const Tensor &W2,
                                     const Tensor &q2) {
    const Tensor X = W1 * p + W2 * (1.0 - p);
    const std::vector<double> values = X.eigh().first.data();
    const double largest = *std::max_element(values.begin(), values.end());
    if (!(*std::min_element(values.begin(), values.end()) > numerics::kFamilyRank * largest)) {
        return std::nullopt;
    }
    const double y = priv_rootfnc(p, W1, q1, W2, q2).y;
    return std::isfinite(y) ? std::optional<double>(y) : std::nullopt;
}

/// The ellipsoid {x | (x - q)' W (x - q) <= 1} of the inverse W as a shape matrix, with the
/// null block of the degenerate directions: Q of the leading nt coordinates, the center and the
/// fixed remaining coordinates.
Ellipsoid aux_embed(const Tensor &T, const Tensor &Q, const Tensor &q, const Tensor &rest,
                    double tol) {
    const int64_t nt = Q.shape()[0], n = T.shape()[0];
    Tensor Qfull = Q, qfull = q;
    if (nt < n) {
        const Tensor zeros_right = Q.zeros_like({nt, n - nt}),
                     zeros_bottom = Q.zeros_like({n - nt, n});
        Qfull = Tensor::concat({Tensor::concat({Q, zeros_right}, 1), zeros_bottom}, 0);
        qfull = Tensor::concat({q, rest}, 0);
    }
    const Tensor image = T.matmul(Qfull).matmul(T.matrix_transpose());
    return {T.matmul(qfull).reshape({n}), (image + image.matrix_transpose()) * 0.5, tol};
}


// Family of ellipsoids ----------------------------------------------------------------------------

/// The product of the eigenvalues of the symmetric X.
double aux_determinant(const Tensor &X) {
    double det = 1.0;
    for (const double v : X.eigh().first.data()) {
        det *= v;
    }
    return det;
}

/// The scale 1 - p (1 - p) d' W2 X^-1 W1 d of the ellipsoid of the parameter p, d the shift of the
/// centers.
double aux_family_scale(double p, const Tensor &W1, const Tensor &W2, const Tensor &Xi,
                        const Tensor &shift) {
    const Tensor term = shift.matrix_transpose().matmul(W2).matmul(Xi).matmul(W1).matmul(shift);
    return 1.0 - p * (1.0 - p) * term.item();
}

/// The derivative of the volume of the family at the center q of the ellipsoid of the parameter.
double aux_volume_derivative(double a, const Tensor &X, const Tensor &Xi, const Tensor &W1,
                             const Tensor &q1, const Tensor &W2, const Tensor &q2,
                             const Tensor &q) {
    const double det = aux_determinant(X);
    const double quadratic =
        2.0 * q.matrix_transpose().matmul(W1.matmul(q1) - W2.matmul(q2)).item() +
        q.matrix_transpose().matmul(W2 - W1).matmul(q).item() -
        q1.matrix_transpose().matmul(W1).matmul(q1).item() +
        q2.matrix_transpose().matmul(W2).matmul(q2).item();
    return a * det * det * Xi.matmul(W1 - W2).trace().item() -
           double(X.shape()[0]) * det * det * quadratic;
}

/// The end of the family with the larger determinant of W: 1 for the first, else 0.
double aux_larger_end(const Tensor &W1, const Tensor &W2) {
    return aux_determinant(W1) > aux_determinant(W2) ? 1.0 : 0.0;
}

/// The zero of the derivative by bisection, where it is negative at the start if `falling`.
double aux_bisect(bool falling, const Tensor &W1, const Tensor &q1, const Tensor &W2,
                  const Tensor &q2) {
    double lo = 0.0, hi = 1.0;
    for (int step = 0; step < 200; ++step) {
        const double mid = 0.5 * (lo + hi);
        const std::optional<double> y = aux_derivative(mid, W1, q1, W2, q2);
        if (!y) {
            break;
        }
        ((*y < 0.0) == falling ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}


// Halfspace and ellipsoid -------------------------------------------------------------------------

/// The cap of the ball cut by the halfspace, by the position delta of its hyperplane: the whole
/// ellipsoid or empty beyond the ends, an interval at a touch or in one dimension, else the family.
Ellipsoid aux_cap(const Ellipsoid &E, const BallCut &c, const std::string &side) {
    const double delta = c.offset / c.length;
    if (delta >= 1.0 - E.tol() / c.length) {
        return E;
    }
    if (delta <= -1.0 - E.tol() / c.length) {
        return Ellipsoid::empty(E.dim());
    }
    const Tensor H = aux_rotation_to_first(c.g);
    if (delta <= -1.0 || c.rank == 1) {
        return aux_cap_interval(E, c, H, std::max(delta, -1.0));
    }
    return side == "outer" ? aux_cap_outer(E, c, H, delta) : aux_cap_inner(E, c, H, delta);
}

/// The two ellipsoids in the coordinates T' x in which the null directions of the second come last.
struct NullFrame {
    /// The rotation (n, n).
    Tensor T;
    /// The rank of the second.
    int64_t rank;
    /// The first ellipsoid in the new coordinates.
    Ellipsoid first;
    /// The center of the second in the new coordinates (n, 1).
    Tensor q2;
    /// The shape of the second in the new coordinates (n, n).
    Tensor Q2;
};

/// The frame of the rotation of the singular value decomposition of the shape of E2.
NullFrame aux_null_frame(const Ellipsoid &E1, const Ellipsoid &E2) {
    const int64_t n = E1.dim(), rank = static_cast<int64_t>(priv_rank(E2.Q(), E2.tol()).item());
    const Tensor T = rank < n ? E2.Q().svd()[0] : E2.Q().eye_like(n);
    const Tensor Tt = T.matrix_transpose();
    Ellipsoid first(Tt.matmul(E1.q().reshape({n, 1})).reshape({n}), priv_congruence(Tt, E1.Q()),
                    E1.tol());
    return {T, rank, first, Tt.matmul(E2.q().reshape({n, 1})), priv_congruence(Tt, E2.Q())};
}

/// The first ellipsoid of the frame cut by the hyperplanes of the null directions of the second.
Ellipsoid aux_cut_null(const NullFrame &f) {
    const int64_t n = f.T.shape()[0];
    Ellipsoid cut = f.first;
    for (int64_t i = f.rank; i < n && !priv_is_empty(cut); ++i) {
        cut = priv_and_hyperplane(cut, f.T.eye_like(n).slice(0, i, i + 1).reshape({n}),
                                  f.q2.slice(0, i, i + 1).item());
    }
    return cut;
}

/// The outer ellipsoid of the intersection from the leading coordinates, where both are full
/// dimensional (the cut ellipsoid itself in one), back in the original ones.
Ellipsoid aux_leading(const NullFrame &f, const Ellipsoid &cut) {
    const int64_t n = f.T.shape()[0], r = f.rank;
    if (r == 1) {
        return {f.T.matmul(cut.q().reshape({n, 1})).reshape({n}), priv_congruence(f.T, cut.Q()),
                cut.tol()};
    }
    const Tensor q1 = cut.q().reshape({n, 1}).slice(0, 0, r), q2 = f.q2.slice(0, 0, r);
    const Tensor W1 = aux_inverse_shape(cut.Q().slice(0, 0, r).slice(1, 0, r)),
                 W2 = aux_inverse_shape(f.Q2.slice(0, 0, r).slice(1, 0, r));
    const Rootfnc m = priv_rootfnc(priv_comp_intersection_param(W1, q1, W2, q2), W1, q1, W2, q2);
    if (m.Q.eigh().first.min().item() < 0.0) {
        return Ellipsoid::empty(n);
    }
    return aux_embed(f.T, m.Q, m.q, f.q2.slice(0, r, n), cut.tol());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Rootfnc priv_rootfnc(double p, const Tensor &W1, const Tensor &q1, const Tensor &W2,
                     const Tensor &q2) {
    // 1. the weighted sum of the inverses and its inverse
    const Tensor X = W1 * p + W2 * (1.0 - p);
    const Tensor Xi = aux_inverse_shape(X);
    // 2. the scale and the center of the ellipsoid of the parameter
    const double a = aux_family_scale(p, W1, W2, Xi, q2 - q1);
    const Tensor q = Xi.matmul(W1.matmul(q1) * p + W2.matmul(q2) * (1.0 - p));
    // 3. the derivative of the volume
    return {aux_volume_derivative(a, X, Xi, W1, q1, W2, q2, q), Xi * a, q};
}

double priv_comp_intersection_param(const Tensor &W1, const Tensor &q1, const Tensor &W2,
                                    const Tensor &q2) {
    // 1. the derivative at both ends
    const std::optional<double> y0 = aux_derivative(0.0, W1, q1, W2, q2),
                                y1 = aux_derivative(1.0, W1, q1, W2, q2);
    // 2. no sign change: the end of the larger determinant of W
    if (!(y0 && y1 && (*y0 < 0.0) != (*y1 < 0.0))) {
        return aux_larger_end(W1, W2);
    }
    // 3. the zero by bisection
    return aux_bisect(*y0 < 0.0, W1, q1, W2, q2);
}

Ellipsoid priv_and_hyperplane(const Ellipsoid &E, const Tensor &a, double beta) {
    // 1. the hyperplane in the coordinates of the ball
    const BallCut c = aux_cut(E, a, beta);
    // 2. no extent along the normal: E lies in the hyperplane, or misses it
    if (c.rank == 0 || c.length <= E.tol()) {
        return std::abs(c.offset) <= E.tol() ? E : Ellipsoid::empty(E.dim());
    }
    // 3. farther than the tolerance
    if (std::abs(c.offset) - c.length > E.tol()) {
        return Ellipsoid::empty(E.dim());
    }
    // 4. the section
    return aux_section(E, c);
}

Ellipsoid priv_and_halfspace(const Ellipsoid &E, const Tensor &a, double beta,
                             const std::string &side) {
    // 1. the hyperplane of the halfspace in the coordinates of the ball
    const BallCut c = aux_cut(E, a, beta);
    // 2. no extent along the normal: all or nothing
    if (c.rank == 0 || c.length <= E.tol()) {
        return c.offset >= -E.tol() ? E : Ellipsoid::empty(E.dim());
    }
    // 3. the side of the cap is outer or inner
    if (!(side == "outer" || side == "inner")) {
        CORA_FAIL(Error::wrong_value, "the side must be 'outer' or 'inner', got '" + side + "'");
    }
    // 4. the cap of the ball
    return aux_cap(E, c, side);
}

Ellipsoid priv_and_ellipsoid_oa(const Ellipsoid &E1, const Ellipsoid &E2) {
    // 1. one of them is full-dimensional
    priv_require_full_dim(E1, E2);
    // 2. the first is that one (swapped), the second may be flat
    if (!priv_is_full_dim_tolerance(E1, E1.tol())) {
        return priv_and_ellipsoid_oa(E2, E1);
    }
    // 3. the first cut by the hyperplanes of the null directions of the second
    const NullFrame frame = aux_null_frame(E1, E2);
    const Ellipsoid cut = aux_cut_null(frame);
    // 4. nothing is left, or the leading coordinates, where both are full-dimensional
    return priv_is_empty(cut) ? Ellipsoid::empty(E1.dim()) : aux_leading(frame, cut);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
