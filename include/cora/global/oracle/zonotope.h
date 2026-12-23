// zonotope - lean::Zonotope, a zonotope of exact values plus an error interval, from CORALean
//
// Syntax:
//           lean::Zonotope Z(c, G);
//           Z = Z.linear_map(M).plus(Z2).reduce(1);
//           Z.gather();
//
// Parts:
//           nominal() the exact zonotope c + G[-1,1]^h, error() the interval E that the sound float
//           operations add; together they enclose the real result (enclosure())
//
// Crossing:
//           round_to(dtype) rounds c and G and grows E; gather() returns the nominal part as
//           a cora::sets::Zonotope and the error as a cora::sets::Interval, exactly or throws
//
// See also: lean/tensor.h, lean/interval.h, lean/request.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A zonotope of exact values plus an error interval, computed by CORALean.
class Zonotope {
  public:
    /// An exact zonotope (empty error interval) in the current dtype, of CORA's center column (n,
    /// 1) and generator columns (n, m), or of a cora::sets::Zonotope (batch first, one generator
    /// per row).
    Zonotope(const cora::Tensor &c, const cora::Tensor &G);

    /// The zonotope of a zonotope of CORA.cpp.
    Zonotope(const cora::sets::Zonotope &Z);

    /// The zonotope of a center c, generators G and an error interval E.
    Zonotope(Tensor c, Tensor G, Interval E);

    /// The exact part: c and G with an empty error interval.
    Zonotope nominal() const;

    /// The center (n, 1), the generators (n, h), exact, and the error interval (n, 1) alone.
    const Tensor &center() const noexcept { return c_; }

    /// The generators.
    const Tensor &generators() const noexcept { return G_; }

    /// The error interval.
    const Interval &error() const noexcept { return E_; }

    /// nominal() + error(): a lean zonotope with an empty error interval enclosing this one.
    Zonotope enclosure() const;

    /// c and G rounded into `dtype`; the rounding errors are added to the error interval.
    Zonotope round_to(const std::string &dtype, const std::string &mode = "nearest") const;


    // Linear and Minkowski operations ----------------------------------------------------------

    /// M * Z for a matrix or an interval matrix.
    Zonotope linear_map(const Tensor &M) const;

    /// The image of the zonotope under a matrix M.
    Zonotope linear_map(const Interval &M) const;

    /// The Minkowski sum with a zonotope or with an interval.
    Zonotope plus(const Zonotope &Z2) const;

    /// The Minkowski sum of the zonotope and another set.
    Zonotope plus(const Interval &I) const;

    /// CORA's linComb with a zonotope Z2 that shares the generator factors of this one.
    Zonotope linear_combination(const Zonotope &Z2) const;

    /// The sum with the first k generator pairs added (CORA's exactPlus).
    Zonotope exact_plus(const Zonotope &Z2, int k) const;

    /// Order reduction to `order` with method "girard" or "combastel".
    Zonotope reduce(int order, const std::string &method = "girard") const;

    /// CORA's reduce(Z, 'adaptive', diag_percent) (CORALean's reduceAdaptive).
    Zonotope reduce_adaptive(double diag_percent) const;


    // Set operations ---------------------------------------------------------------------------

    /// The absolute value of the zonotope.
    Zonotope abs() const;

    /// The intersection of the zonotope and another one.
    Zonotope intersect(const Zonotope &Z2) const;

    /// The convex hull of the zonotope and another one.
    Zonotope convex_hull(const Zonotope &Z2) const;

    /// The zonotope that encloses this one and another one.
    Zonotope enclose(const Zonotope &Z2) const;

    /// The enclosure in CORA.cpp's generator order (zonotope.encloseCut), not the sound one.
    Zonotope enclose_cut(const Zonotope &Z2) const;

    /// The Cartesian product of the zonotope and another one.
    Zonotope cart_prod(const Zonotope &Z2) const;

    /// The zonotope without zero generators ("zeros").
    Zonotope compact(const std::string &method = "zeros", double tol = 0) const;

    /// Z intersected with the strips |C x - y| <= phi at the gain Lambda.
    Zonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                             const Tensor &Lambda) const;

    /// The same in CORA.cpp's order (`zonotope.intersectStripCora`): the center c + Lambda (y - C
    /// c).
    Zonotope intersect_strip_cora(const Tensor &C, const Tensor &phi, const Tensor &y,
                                  const Tensor &Lambda) const;

    /// The image of the quadratic map x' Q_i x and of the cubic map T_ij x x x.
    Zonotope quad_map(const std::vector<Tensor> &Q) const;

    /// CORA's quadMap of one zonotope (Zonotope.quadMapTri): 1 + N + N(N+1)/2 generators per
    /// output.
    Zonotope quad_map_tri(const std::vector<Tensor> &Q) const;

    /// The image under the cubic map with the tensors T.
    Zonotope cub_map(const std::vector<std::vector<Tensor>> &T) const;

    /// The oriented box around the zonotopes along `direction` (nothing for the zero direction).
    static std::optional<Zonotope> enclose_many(const std::vector<Zonotope> &Zs,
                                                const Tensor &direction, int p = 20);

    /// A zonotope enclosing the columns of `points`, by the method "stursberg".
    static Zonotope enclose_points(const Tensor &points, const Tensor &U,
                                   const std::string &method = "stursberg");

    /// The indices of the zonotopes that no other one is certified to contain.
    static std::vector<int64_t> filter_out(const std::vector<Zonotope> &Zs);

    /// The zonotope that holds only the origin.
    static Zonotope origin(int64_t n);


    // Selection and reshaping ------------------------------------------------------------------

    /// The projection of the zonotope onto the dimensions dims.
    Zonotope project(const std::vector<int64_t> &dims) const;

    /// The zonotope lifted to N dimensions, its coordinates at the positions dims.
    Zonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The zonotope in N dimensions with its coordinates at the positions dims.
    Zonotope project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;
    /// The rotation by `angle` in the plane of axes i and j, with p Newton steps.
    Zonotope rotate(int p, int i, int j, double angle) const;

    /// The two halves along generator `gen`, along the first or along the longest generator.
    std::pair<Zonotope, Zonotope> split(int64_t gen) const;

    /// The two zonotopes that split the first generator.
    std::pair<Zonotope, Zonotope> split_first_gen() const;

    /// The two zonotopes that split the longest generator.
    std::pair<Zonotope, Zonotope> split_longest_gen() const;

    /// The zonotope scaled about its center by a number or a column, and shifted by -v.
    Zonotope enlarge(double factor) const;

    /// The zonotope scaled about its center by the factor.
    Zonotope enlarge(const Tensor &factor) const;

    /// The difference of the zonotope and another one.
    Zonotope minus(const Tensor &v) const;

    /// The projection onto the hyperplane {x | c'x = d} for a unit normal c.
    Zonotope project_on_hyperplane(const Tensor &c, double d) const;

    /// The interval that holds the point where the ray from `start` (default: the center) along
    /// `dir` leaves the zonotope; nothing if no facet bounds the ray.
    std::optional<Interval> boundary_point(const Tensor &dir) const;

    /// The point where the ray from start in direction dir leaves the zonotope, if it does.
    std::optional<Interval> boundary_point(const Tensor &dir, const Tensor &start) const;

    /// The Minkowski difference of aligned generators with equal counts (method "aligned"): the
    /// generators of this one minus those of Z2, shrunk by rho, certified inside by the oracle;
    /// nothing if the check does not go through.
    std::optional<Zonotope> mink_diff_aligned(const Zonotope &Z2, double rho) const;


    // Tensor images ------------------------------------------------------------------------------

    /// The lists of CORA's options.list: perm (rows of generator indices), map (the combination
    /// each row adds to, 0-based) and C, the number of combinations. M is the third-order tensor:
    /// n blocks, each n matrices (n, n).
    struct TensorLists {
        /// The ordered triples of generators.
        std::vector<std::vector<int64_t>> perm;
        /// The column of the unordered list that each ordered triple adds to.
        std::vector<int64_t> map;
        /// The number of generators of the result.
        int64_t C;
    };
    /// A three-dimensional array of tensors.
    using Tensor3 = std::vector<std::vector<Tensor>>;

    /// The product of the zonotope with a third-order tensor, for the lists of generators.
    Zonotope tensor_multiplication(const Tensor3 &M, const TensorLists &list) const;

    /// The same for the tensor zonotope {M_c + sum_i b_i M_i}.
    Zonotope tensor_multiplication_zono(const Tensor3 &M_center,
                                        const std::vector<Tensor3> &M_generators,
                                        const TensorLists &list) const;

    /// The vertices c +- sum_j sign(s_i' g_j) g_j per direction s_i: nothing for the one that
    /// rounds, as the oracle certifies only a vertex it can contain.
    struct VertexPair {
        /// The vertex of the larger corner.
        std::optional<Tensor> plus;
        /// The vertex of the smaller corner.
        std::optional<Tensor> minus;
    };

    /// The underapproximation by the zonotope with the rows S.
    std::vector<VertexPair> underapproximate(const std::vector<Tensor> &S) const;

    // Predicates (exact answers) ---------------------------------------------------------------

    /// Whether the zonotope satisfies the constraints C x <= d.
    bool constr_sat(const Tensor &C, const Tensor &d) const;

    /// Whether the zonotope is bounded.
    bool is_bounded(double tol = 0) const;

    /// Whether the zonotope has a nonempty interior.
    bool is_full_dim(double tol = 0) const;

    /// Whether the zonotope equals another one.
    bool isequal(const Zonotope &Z2, double tol = 0) const;

    /// type "point" or "origin".
    bool representsa(const std::string &type, double tol = 0) const;

    // Certified predicates: contains proves the containment, is_intersecting the disjointness ---

    /// Whether the zonotope contains another zonotope, with a certificate.
    Certified contains(const Zonotope &Z2, double tol = 0) const;

    /// Whether this box holds Z2, decided exactly (containsZonotopeBox).
    bool contains_box(const Zonotope &Z2) const;

    /// Whether this zonotope holds Z2 by its facet normals, decided exactly
    /// (containsZonotopeFacets).
    bool contains_facets(const Zonotope &Z2) const;

    /// Whether the zonotope intersects another set.
    Certified is_intersecting(const Zonotope &Z2, double tol = 0) const;

    /// Whether the direction y (n, 1) proves that no point of this set is within tol of a point of
    /// Z2 in every coordinate (`zonotope.separates`); false refutes nothing.
    bool separates(const Zonotope &Z2, const Tensor &y, double tol) const;

    /// The answer of the exact test at the solver's norm and directions y1, y2 (n, 1): true if
    /// norm <= 1, else unless one of them separates (`zonotope.isIntersectingExact`).
    bool is_intersecting_exact(const Zonotope &Z2, double tol, double norm, const Tensor &y1,
                               const Tensor &y2) const;

    /// CORA's isIntersecting_(Z, S, 'approx', tol): false (certain) if the interval enclosures are
    /// apart.
    bool is_intersecting_approx(const Zonotope &Z2, double tol) const;

    /// Whether the zonotope intersects the interval I, by its interval enclosure.
    bool is_intersecting_approx(const Interval &I, double tol) const;


    // Numbers ----------------------------------------------------------------------------------

    /// An upper bound (type 2, mode "ub") of the norm; the support function along `dir`
    /// (type "upper"); the radius of a ball about the center, the length of every generator (k
    /// Newton steps); an upper bound on the least facet offset (nothing if there is none).
    double norm(int type = 2, const std::string &mode = "ub") const;

    /// The support function of the zonotope in the direction dir.
    double support_function(const Tensor &dir, const std::string &type = "upper") const;

    /// The radius of the zonotope.
    double radius(int k = 20) const;
    /// CORA's radius, from the column sums of |G| (`zonotope.radiusCora`; send a nonzero error
    /// interval).
    double radius_cora(int k = 20) const;

    /// A lower bound on the norm of the point p w.r.t. the zonotope centered at the origin (the
    /// center is ignored): the norm for n independent generators up to the rounding of quotients;
    /// infinite only where p is certified outside the span of the generators.
    double zonotope_norm(const Tensor &p) const;

    /// The smallest norm of the zonotope, if it has one.
    std::optional<double> minnorm(int p = 20) const;

    /// The lengths of the generators.
    Tensor generator_length(int k = 20) const;

    /// The center as the oracle returns it (`zonotope.center`); center() is the stored one.
    Tensor center_value() const;

    /// The principal directions (n x n), nothing if there are none; the filter lengths default to
    /// CORA's n + 5 and n + 3.
    std::optional<Tensor> dominant_directions() const;

    /// The dominant directions of the generators, for two filter lengths, if there are any.
    std::optional<Tensor> dominant_directions(int filter_length1, int filter_length2) const;

    /// The corners (up to 2^20) as columns of V, and an interval E for the rounding errors.
    Vertices vertices() const;

    /// The interval hull of the enclosure.
    Interval interval() const;

    /// The nominal part as a cora::sets::Zonotope and the error as a cora::sets::Interval (double,
    /// exact).
    std::pair<cora::sets::Zonotope, cora::sets::Interval> gather() const;

    /// The zonotope as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The zonotope of a JSON value of the wire format of the oracle.
    static Zonotope from_json(const std::string &dtype, const Json &j);

  private:
    Tensor c_, G_;
    Interval E_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
