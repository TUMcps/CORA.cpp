// priv - the private helpers of the ellipsoid operations
//
// Not for callers of the class: the operations of the class use them.
//
// Syntax:
//           bool empty = priv_is_empty(E);
//           Tensor r = priv_rank(E.Q(), E.tol());
//           auto [T, D] = priv_simdiag(Q1, Q2, tol);
//
// See also: ellipsoid.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/ellipsoid/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include <optional>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {
// Predicates --------------------------------------------------------------------------------------

/// Whether E is the empty ellipsoid: every member is flagged in its empty mask.
bool priv_is_empty(const Ellipsoid &E);

/// Whether the shape matrix of the unbatched E is zero up to eps: E is a point.
bool priv_is_point(const Ellipsoid &E);

/// Why two ellipsoids are refused by an operation that decides for single, nonempty ones: unequal
/// dimensions, a batch, an empty ellipsoid (the identifier and text), if any.
void priv_check_pair(const Ellipsoid &E1, const Ellipsoid &E2);

/// Why a batch is refused by an operation that decides per ellipsoid (the identifier and text of
/// the Error::not_supported), if Q has batch axes.
void priv_check_unbatched(const Ellipsoid &E);


// Linear algebra ----------------------------------------------------------------------------------

/// The rank of the symmetric matrices Q (..., n, n) by its singular values: the singular values
/// above tol times the largest; as a count (..., 1, 1).
Tensor priv_rank(const Tensor &Q, double tol);

/// The enclosing ellipsoid of a cloud (centered (n, p), mean c (n, 1)) of the given rank >= 1 that
/// is not a spanning cloud in dimension 2 and more, or of least volume; T its rotation.
Ellipsoid priv_ellipsoid_enclose_flat(const Tensor &c, const Tensor &centered, const Tensor &T,
                                      int64_t rank, bool least);

/// Whether the ellipsoid (every member of a batch) is nonempty and Q has rank n up to the
/// relative tolerance tol.
bool priv_is_full_dim_tolerance(const Ellipsoid &E, double tol);

/// Whether E2 - q2 lies in E1 - q1 up to the tolerances of the two.
bool priv_is_bigger_tolerance(const Ellipsoid &E1, const Ellipsoid &E2);

/// The simultaneous diagonalization of two symmetric matrices, the first positive definite:
/// T with T M1 T' = I and D = T M2 T' diagonal. Error::special_error unless the
/// matrices are symmetric up to tol, M1 has eigenvalues at least tol and M2 at least -tol.
std::pair<Tensor, Tensor> priv_simdiag(const Tensor &M1, const Tensor &M2, double tol);

/// The weight b of Halder's enclosure (1 + 1/b) Q1 + (1 + b) Q2 of the sum of two ellipsoids with
/// the shapes Q1 (positive definite) and Q2; Error::not_supported if its loop does not converge.
double priv_halder_weight(const Tensor &Q1, const Tensor &Q2, double tol);

/// The generators of Q (..., n, n), U sqrt(D) from Q = U D U' (G G' = Q), one per column of the
/// matrix (n, n): the kernel of Ellipsoid::generators, which returns them as rows (n, n).
Tensor priv_generator_columns(const Tensor &Q);

/// The factor U_r sqrt(D_r) (n, r) of the unbatched, nonempty E, r its rank: a matrix G with
/// G G' = Q, one generator per column (no columns for a point).
Tensor priv_range_factor(const Ellipsoid &E);

/// For every point (N, n) a w with w' Q w <= 1 up to rounding and q + Q w near the point, n values
/// each.
std::vector<std::vector<double>> priv_point_solutions(const Ellipsoid &E, const Tensor &points);

/// Whether the solutions prove every point (N, n) at most kPointsProved from E, or that share of a
/// coordinate, in exact arithmetic.
bool priv_points_proved(const Ellipsoid &E, const Tensor &points,
                        const std::vector<std::vector<double>> &solutions);

/// While the programs are checked (linprog_checked), E with its shape matrix grown by at most 2^-20
/// until holds() proves what it must contain; Error::solver_issue if that fails. E itself without
/// the check, and where it has no interior.
Ellipsoid priv_proved_around(const Ellipsoid &E,
                             const std::function<bool(const Ellipsoid &)> &holds);

/// The ellipsoid norm of the points p (..., n, 1), one per column, as (..., 1, 1): the kernel of
/// Ellipsoid::ellipsoid_norm, which takes the points as rows.
Tensor priv_ellipsoid_norm(const Ellipsoid &E, const Tensor &p);

/// The shape matrix M Q M' of the image of an ellipsoid under M, symmetrized.
Tensor priv_congruence(const Tensor &M, const Tensor &Q);

/// An orthogonal matrix (n, n) that maps the direction of the column y to that of the column x
/// (the identity if either is zero).
Tensor priv_vecalign(const Tensor &x, const Tensor &y);


// Intersections and distances ---------------------------------------------------------------------

/// Raises Error::degenerate_set unless one of the two ellipsoids is full-dimensional.
void priv_require_full_dim(const Ellipsoid &E1, const Ellipsoid &E2);

/// The result of priv_rootfnc: the derivative y of the volume of the family of enclosing ellipsoids
/// in the parameter p, and the ellipsoid (shape Q (n, n), center q (n, 1)) of that parameter.
struct Rootfnc {
    /// The derivative of the volume with respect to the parameter.
    double y;
    /// The shape matrix of the ellipsoid of the parameter.
    Tensor Q;
    /// The center of the ellipsoid of the parameter, a column.
    Tensor q;
};

/// The ellipsoid p W1 + (1 - p) W2 family of Kurzhanski and Varaiya for the ellipsoids
/// {(x - q_i)' W_i (x - q_i) <= 1} (W_i (n, n) positive semidefinite, q_i (n, 1)) at the parameter
/// p in [0, 1], and the derivative of its volume.
Rootfnc priv_rootfnc(double p, const Tensor &W1, const Tensor &q1, const Tensor &W2,
                     const Tensor &q2);

/// The parameter p in [0, 1] of the family of priv_rootfnc that minimizes the volume: the zero of
/// the derivative; where it has none (or is not finite at an end), the end of the larger
/// determinant of W.
double priv_comp_intersection_param(const Tensor &W1, const Tensor &q1, const Tensor &W2,
                                    const Tensor &q2);

/// The ellipsoid that is the intersection of E with the hyperplane {x | a'x = beta}, a of unit
/// length: exact, empty if the hyperplane is farther than the tolerance of E.
Ellipsoid priv_and_hyperplane(const Ellipsoid &E, const Tensor &a, double beta);

/// An ellipsoid for the intersection of E with the halfspace {x | a'x <= beta}, a of unit length:
/// side "outer" contains it, "inner" lies in it; E itself if the halfspace holds it, empty if the
/// halfspace misses it by more than the tolerance of E, a point if it only touches.
Ellipsoid priv_and_halfspace(const Ellipsoid &E, const Tensor &a, double beta,
                             const std::string &side);

/// An ellipsoid that contains the intersection of two ellipsoids, at least one of them
/// full-dimensional, of the smallest volume in the family of Kurzhanski and Varaiya.
Ellipsoid priv_and_ellipsoid_oa(const Ellipsoid &E1, const Ellipsoid &E2);

/// The signed distance (|beta - a'q| - sqrt(a' Q a)) / |a| of the ellipsoid from the hyperplane
/// {y | a'y = beta}, negative if they meet.
double priv_distance_hyperplane(const Ellipsoid &E, const Tensor &a, double beta);

/// The least value of (x - q2)' Q2^+ (x - q2) - 1 over the points x of E1 (the measure of E1 as
/// a set of points against E2); a direction in which Q2 is degenerate counts 1 / tol.
double priv_distance_ellipsoid(const Ellipsoid &E1, const Ellipsoid &E2);

/// The least value of (x - q)' Q^+ (x - q) - 1 over the points x of the polytope P of dimension n;
/// a direction in which Q is degenerate counts 1 / tol.
double priv_distance_polytope(const Ellipsoid &E, const Polytope &P);

/// The maximum of |Theta b + theta|^2 over the unit ball |b| <= 1, the squared scaling that makes
/// the ellipsoid E1 hold E2 (generators of E2 (n, m), offset (n)); E1 full-dimensional or the
/// offset in its range.
double priv_contains_ellipsoid_scaling(const Ellipsoid &E1, const Ellipsoid &E2);

/// The greatest squared length of Theta b + theta (Theta (n, m), theta (n, 1)) over the unit ball
/// of b.
double priv_greatest_image(const Tensor &Theta, const Tensor &theta);


// Extreme volumes ---------------------------------------------------------------------------------

/// Affine coordinates y of the hull of points or ellipsoids: x = origin + M y, y = N (x - origin),
/// in which their spread is about 1 in every direction.
struct HullFrame {
    /// A point of the hull (n, 1).
    Tensor origin;
    /// The directions of the hull (n, r), r its dimension.
    Tensor M;
    /// The inverse of M on the hull (r, n).
    Tensor N;

    /// The ellipsoid of the coordinates, center q (r, 1) and shape Q (r, r), in the space.
    Ellipsoid lift(const Tensor &q, const Tensor &Q, double tol) const;
};

/// The frame of the hull origin + span(columns), columns (n, m) not all zero.
HullFrame priv_hull_frame(const Tensor &origin, const Tensor &columns);

/// The points (total, n) of the equal-area partition of the sphere S^(n-1), one per row.
Tensor priv_sphere_points(const Tensor &like, int64_t n, int64_t total);

/// What a zonotope of unit vectors is divided by, to be around or inside the unit ball.
enum class NormScale {
    distance,  ///< the distance of its boundary to 0: around
    norm,      ///< the largest norm of its points: inside
    norm_bound ///< an upper bound of that norm: inside
};

/// The m generators (m, n) of a zonotope around or inside the ellipsoid of center 0 and the shape
/// matrix R R', R (n, r) of rank r.
Tensor priv_norm_zonotope(const Tensor &R, int64_t m, NormScale scale);

/// The matrix inequality of { c + G u | |u| <= 1 } in the unit ball, for an affine center c
/// (.., r, 1) and affine generators G (.., r, m): psd for some value of the scalar lambda.
Tensor priv_ball_block(const SemidefVariables &v, const Tensor &c, const Tensor &G,
                       const Tensor &lambda);

/// The ellipsoid of least volume (in the hull of the list) that contains the nonempty ellipsoids.
Ellipsoid priv_or_ellipsoid_oa(const std::vector<Ellipsoid> &list);

/// The ellipsoid of least volume around the points (k, p), one per column, that span R^k with an
/// offset: its shape matrix (k, k) and center (k, 1).
std::pair<Tensor, Tensor> priv_min_volume(const Tensor &points);

/// The ellipsoid of greatest volume (in the intersection of the hulls) inside all ellipsoids of the
/// list; empty if they do not meet.
Ellipsoid priv_and_ellipsoid_ia(const std::vector<Ellipsoid> &list);

/// The ellipsoid of greatest volume inside the bounded polytope {x | A x <= b} (A (m, n), b (m)),
/// with a frame of its affine hull.
Ellipsoid priv_max_volume(const Tensor &A, const Tensor &b, const HullFrame &frame, double tol);

/// The ellipsoid of least volume of the family sum_i Q_i / lambda_i, sum_i lambda_i = 1, that
/// contains the Minkowski sum of the nonempty ellipsoids.
Ellipsoid priv_plus_ellipsoid_oa(const std::vector<Ellipsoid> &list);

/// Ellipsoid::enclose_points by the method of the library.
Ellipsoid priv_enclose_points_by(const Tensor &points_rows, const std::string &method);

/// Ellipsoid::zonotope by the method of the library.
Zonotope priv_zonotope_by(const Ellipsoid &E, const std::string &method,
                          std::optional<int64_t> number_of_generators);

/// The sum of an ellipsoid and a list of them by the method of the library (plus.cpp).
Ellipsoid priv_plus_by(const Ellipsoid &self, const std::vector<Ellipsoid> &list,
                       const std::string &method, const Tensor &L);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
