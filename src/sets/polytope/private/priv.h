// priv - the private helpers of the polytope operations
//
// Not for callers of the class: the operations of the class use them. The algorithms that branch
// on the data (compaction, vertex enumeration, linear programs) run on the host on one polytope,
// as lists of rows; the operations of the class turn the result back into tensors on the backend
// of their input.
//
// Syntax:
//           HostH H = priv_host_h(P.constraints());
//           bool empty = priv_is_empty(H);
//           auto s = priv_support(H, direction, true);
//           Rows V = priv_vertices(H);
//
// See also: polytope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {
// Host form ---------------------------------------------------------------------------------------

/// A row of numbers (a halfspace normal or a point), and a list of rows.
using Row = std::vector<double>;
using Rows = std::vector<Row>;

/// A single polytope on the host in halfspace form: A x <= b, Ae x = be with n columns.
struct HostH {
    int64_t n = 0;
    Rows A;
    Row b;
    Rows Ae;
    Row be;
};

/// The halfspace form of a single (unbatched) polytope on the host; Error::not_supported for a
/// batch.
HostH priv_host_h(const Polytope::Constraints &C);

/// The tensors (rows, n) and (rows) of a host polytope, on the backend of `like`.
Polytope::Constraints priv_tensors_h(const Tensor &like, const HostH &H);

/// The points of a vertex tensor (p, n) as p rows of n numbers; Error::not_supported for a batch.
Rows priv_host_points(const Tensor &V);

/// The matrix (p, n) of p points of n numbers, one per row, on the backend of `like`.
Tensor priv_points_tensor(const Tensor &like, int64_t n, const Rows &points);

/// The vector (n) of the numbers, on the backend of `like`.
Tensor priv_vector_tensor(const Tensor &like, const Row &values);

/// The dot product and the Euclidean norm of rows (summed in order, as MATLAB's loops do).
double priv_dot(const Row &a, const Row &b);
double priv_norm(const Row &a);

/// The solution of the square system M x = r by elimination with partial pivoting; none if a
/// pivot is not larger than pivot_tol times the largest entry of M.
std::optional<Row> priv_solve(Rows M, Row r, double pivot_tol);


// Normalization and compaction --------------------------------------------------------------------

/// The values at the positions where keep is true.
template <class T>
std::vector<T> priv_select(const std::vector<T> &values, const std::vector<bool> &keep) {
    std::vector<T> out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (keep[i]) {
            out.push_back(values[i]);
        }
    }
    return out;
}

/// Clears all rows: the set is found to be empty.
inline void priv_clear(HostH &H) {
    H.A.clear();
    H.b.clear();
    H.Ae.clear();
    H.be.clear();
}

/// Normalizes the constraints: "b" scales every row so that its nonzero offset is +-1 (an
/// equality's is 1); "A" scales every row to unit length (a zero row stays).
void priv_normalize_offsets(HostH &H);
void priv_normalize_rows(HostH &H);

/// The equalities as pairs of inequalities: [A; Ae; -Ae].
std::pair<Rows, Row> priv_equality_to_inequality(const HostH &H);

/// Drops the rows 0 <= b and 0 = 0; true if one is infeasible
/// (everything is then cleared).
bool priv_compact_zeros(HostH &H, double tol);

/// The pairs a x <= c, -a x <= -c of rows, exactly opposite, become the equality a x = c (the
/// same set).
void priv_compact_to_equality(HostH &H);

/// Makes rows that are opposite up to tol exactly opposite (a later one the negative of an earlier
/// one), for predicates that pair them.
void priv_snap_opposite_rows(HostH &H, double tol);

/// Of rows with one normal only the smallest offset stays (in
/// the order of sorting the rows); the equalities' version returns true if two aligned ones differ.
void priv_compact_aligned_inequalities(HostH &H, double tol);
bool priv_compact_aligned_equalities(HostH &H);

/// The minimal rows in one, two and several dimensions (an empty result is returned as true), and
/// of all of them (which also says if the result is minimal).
bool priv_compact_1d(HostH &H, double tol);
bool priv_compact_2d(HostH &H, double tol);
bool priv_compact_nd(HostH &H, double tol);
bool priv_compact_all(HostH &H, double tol, bool &minimal);

/// Whether a'x <= b is proved to follow from the rows and equalities of H, without a tolerance.
bool priv_row_follows(const HostH &H, const Row &a, double b);


// Linear programs ---------------------------------------------------------------------------------

// "Proved" holds while the programs are checked (linprog_checked); else the solver's verdict.

/// A proved bound of the optimum of a linear function over a polytope (linprog): optimal,
/// infeasible if proved empty (-+Inf), unbounded where no bound is proved (+-Inf); and a point.
struct Support {
    enum class Status { optimal, infeasible, unbounded } status = Status::infeasible;
    double value = 0.0;
    Row x;
};

/// max (or min) of direction'x over {A x <= b, Ae x = be}; without any row unbounded unless the
/// direction is zero.
Support priv_support(const HostH &H, const Row &direction, bool upper);

/// Whether the polytope is proved to have no point (a Farkas certificate); false where unproved.
bool priv_is_empty(const HostH &H);

/// Whether the polytope is proved bounded: both ends of every coordinate have a proved bound, or
/// the set is proved empty.
bool priv_is_bounded(const HostH &H);

/// Whether the solver finds the polytope bounded (no axis and not the diagonal unbounded), for the
/// checks before an enumeration; a proof only while the programs are checked.
bool priv_solver_bounded(const HostH &H);

/// Whether every coordinate of a set is restricted by some row.
bool priv_all_restricted(const HostH &H);

/// The point of a maximum: the certificate's that holds exactly, else the solver's, else NaN (n
/// values); not certified.
std::vector<double> priv_maximizer(LinProgResult best, std::size_t n);

/// The solver's point of a support; where no bound is proved and it has none, the point at infinity
/// along the direction that improves min f'x.
Row priv_solver_point(const LinProgResult &q, const Row &f, bool proved);

/// The certificate of a program without variables: exact while checked (linprog_checked).
LinProgResult priv_no_variables(const LinProg &lp);

/// The center of the largest ball (the Chebyshev center): the point, or none if the set is
/// empty, or the point of NaNs if the radius is unbounded.
std::optional<Row> priv_chebyshev_center(const HostH &H);

/// Whether exact weights on the points at the positions `support` prove x in the hull of the
/// points.
bool priv_hull_weights(const Rows &points, const Row &x, const std::vector<std::size_t> &support);

/// Whether every row of S follows from the rows of P up to tol, so that P lies in S; a proof while
/// the programs are checked.
bool priv_contains_rows(const HostH &S, const HostH &P, double tol);

/// Whether S is a zonotope, interval, capsule or (constrained) polynomial zonotope: a set with
/// directed row bounds.
bool priv_takes_row_bounds(const ContSet &S);

/// Whether the rows of H prove the set S inside: its bound, rounded up, along every row.
bool priv_rows_hold(const HostH &H, const ContSet &S);

/// Whether one row of H proves S disjoint from H: S lies strictly beyond it.
bool priv_row_separates(const HostH &H, const ContSet &S);

/// The flags of the points (N, n), one per row, against the halfspaces up to tol: 1 where held, at
/// tol 0 decided in exact arithmetic; at a distance tol beyond rounding, 1 where a point of the
/// polytope is at most tol away in the max norm.
Tensor priv_flags_in_halfspaces(const Polytope::Constraints &C, const Tensor &points, double tol);

/// The flags of the points (N, n) that lie at most tol (beyond rounding) from the halfspaces C.
Tensor priv_flags_within(const Polytope::Constraints &C, const Tensor &points, double tol);

/// Whether x is at most tol (beyond rounding) from the convex hull of the vertices, by a program;
/// false for a tol of rounding size.
bool priv_point_near_hull(const Rows &vertices, const Row &x, double tol);

/// How far the offset of the row a moves at the distance tol: sum |a_i| r_i with the reach r_i of
/// the coordinates x (outside_reach; none: of the size 0), so that the max norm distance to the
/// halfspace is at most tol; tol itself where it is only rounding.
double priv_row_reach(const Row &a, double tol, const Row &x = {});

/// Whether some y >= lower (k) with A y <= b and Ae y = be has |M y - p| <= radius in every
/// coordinate, by the program min t of the max norm (M is n x k, p and radius > 0 of n numbers).
bool priv_within_max_norm(const Rows &A, const Row &b, const Rows &Ae, const Row &be, const Rows &M,
                          const Row &p, double lower, const Row &radius);

/// Whether x (n) is at most tol from the convex hull of the vertices in the max norm (up to
/// rounding: a vertex up to tol or a convex combination of them, by a program).
bool priv_point_in_vertices(const Rows &vertices, int64_t n, const Row &x, double tol);

/// Whether P contains S on the routes without a proof: vertices, support functions, 1D bounds.
bool priv_contains_by_form(const Polytope &P, const ContSet &S, bool venum, bool polymax,
                           double tol);

/// The structural tests of representsa, without a proof: "interval", "conHyperplane", ... up to
/// tol.
bool priv_representsa_by_test(const Polytope &P, const std::string &type, double tol,
                              const Tol &tol_arg);

/// Per point 1 if the halfspaces H hold it, decided in exact arithmetic, else 0.
std::vector<double> priv_contains_exact(const HostH &H, const Rows &points);

/// The flags of priv_contains_exact for the points (N, n), one per row, on their backend; only the
/// points near a face or on an equality go to the host.
Tensor priv_contains_points(const Polytope::Constraints &C, const Tensor &points);

/// Per point (N, n) what the rounded offsets prove: 1 inside, 0 outside, 2 open.
Tensor priv_point_states(const Polytope::Constraints &C, const Tensor &points);

/// The offsets A x - b (N, rows) of the points x (N, n) in units of a bound of their rounding
/// error: beyond 1 or -1 their sign is proven.
Tensor priv_offset_ratios(const Tensor &A, const Tensor &b, const Tensor &x);

/// Whether the point x is in conv(points) (points as rows), by a feasibility program; checked
/// (linprog_checked), only with exact weights.
bool priv_in_hull(const Rows &points, const Row &x);

/// The pairs (..., p, q, r, c) of vertex matrices as one list (..., p q, r, c), q varying fastest.
Tensor priv_flatten_pairs(const Tensor &pairs);

/// The indices of the extreme points of the cloud, in order; of equal points the first is kept.
std::vector<int64_t> priv_extreme_points(const Rows &points);


// Vertices and facets -----------------------------------------------------------------------------

/// The vertices of a 1D polytope: none if empty, else one or two, -Inf
/// and Inf for the unbounded sides.
Row priv_vertices_1d(const HostH &H, bool &empty);

/// The vertices of a bounded polytope in several dimensions, by combinations of its active
/// rows; empty and unbounded sets are Error::not_supported / an empty list.
Rows priv_vertices(const HostH &H);

/// The halfspace form of the convex hull of the points (rows of n numbers): the constraints of a
/// vertex polytope.
HostH priv_constraints_of_points(const Tensor &like, const Rows &points, int64_t n);


// Distance ----------------------------------------------------------------------------------------

/// The Euclidean distance of x to the nonempty polytope (the quadratic program
/// min y'y - 2 x'y, solved as a least-distance problem by nonnegative least squares).
double priv_distance_to_polytope(const HostH &H, const Row &x);


// Projection and sums -----------------------------------------------------------------------------

/// The projection of a single polytope onto the coordinates `dims` (0-based, in that order) by
/// Fourier-Motzkin elimination; none if the set is empty.
std::optional<HostH> priv_project_h(HostH H, const std::vector<int64_t> &dims);

/// The Minkowski sum of two single polytopes of one dimension in halfspace form (the
/// projection of the block product); none if empty.
std::optional<HostH> priv_plus_h(const HostH &H1, const HostH &H2);


// Shared pieces of the operations -----------------------------------------------------------------

/// Whether the polytope is R^n: all rows trivially satisfied up to
/// tol; of a batch, every member.
bool priv_is_fullspace(const Polytope &P, double tol = 0.0);

/// Whether the vertex form has no vertex.
bool priv_has_no_vertices(const Polytope &P);

/// Whether the polytope has no point: no vertices, or no solution
/// of the halfspaces; a single polytope.
bool priv_polytope_is_empty(const Polytope &P);

/// The image M * P of a polytope in halfspace form, M (..., m, n).
Polytope priv_halfspace_image(const Polytope &P, const Tensor &M);

/// Whether the interior is nonempty up to the tolerance tol, numerically (no proof).
bool priv_polytope_full_dim_tolerance(const Polytope &P, double tol);

/// The same at the default tolerance of the dtype.
bool priv_polytope_full_dim_tolerance(const Polytope &P);

/// Whether a halfspace set has an interior, by the slack of a linear program (rows thinner than tol
/// refused); proved in exact arithmetic where the answers are checked.
bool priv_polytope_full_dim_halfspaces(const Polytope &P, double tol);

/// Whether the polytope is bounded: a vertex form always, except in 1D with
/// an infinite vertex; a halfspace form by programs. The empty set is bounded.
bool priv_polytope_is_bounded(const Polytope &P);

/// priv_polytope_is_bounded by the solver's verdict (priv_solver_bounded), for the checks before
/// vertices, volumes, distances, samples and conversions.
bool priv_polytope_solver_bounded(const Polytope &P);

/// Proved bounds of every coordinate over the polytope (2n programs sharing phase 1), +-Inf where
/// none is proved; none if the set is proved empty.
std::optional<std::pair<Row, Row>> priv_box_bounds(const HostH &H);

/// Refuses a batch and an unbounded set (R^n too) as the source of an enclosure by `target`
/// ("an ellipsoid", "a zonotope"); `op` names the caller.
void priv_require_enclosable(const Polytope &P, const std::string &target);

/// Whether every point holds every row of H up to tol, in exact arithmetic.
bool priv_points_hold(const HostH &H, const Rows &points, double tol);

/// The vertices of a single polytope as rows: a vertex polytope's without the
/// vertices that are not extreme, a halfspace polytope's by enumeration; none for the empty set.
Rows priv_polytope_vertices(const Polytope &P);

/// The matrix M with its columns (axis -1) or rows (axis -2) moved to the positions dims of N and
/// zeros elsewhere (a copy, no arithmetic).
Tensor priv_place(const Tensor &M, int64_t N, const std::vector<int64_t> &dims, int axis);

/// The rows of C at a convex-hull weight w: [A, 0_k, -b/2] <= b/2 (left, the set first) or
/// [0_k, A, b/2] <= b/2 (right), the equalities likewise (half_scaled_left, half_scaled_right).
Polytope::Constraints priv_half_scaled(const Polytope::Constraints &C, int64_t k, bool left);

/// Polytope::contains by the method of the library, after its checks (contains.cpp).
Mask priv_contains_by(const Polytope &P, const methods::PolytopeOperand &operand,
                      const std::string &method, double tol);

/// Polytope::ellipsoid by the method of the library.
Ellipsoid priv_ellipsoid_by(const Polytope &P, const std::string &method);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
