// poly_zonotope - the class of polynomial zonotopes
//
//           pZ = {c + sum_j (prod_i a_i^E[j][i]) g_j + sum_k b_k gi_k | a_i, b_k in [-1, 1]}
//
// The dependent generators g_j carry monomials of the factors a_i, the independent ones gi_k the
// factors b_k. The center c (n) and the generators are stored as rows, one generator per row. The
// factors have identifiers id: two sets that have a factor with the same identifier share it and
// keep their dependency. The set is a single one (no batch); the exponents and the identifiers are
// integers on the host. The constructor merges the dependent generators of equal exponents and
// drops the zero generators.
//
// Syntax:
//           PolyZonotope pZ(c, G, GI, E, id);
//           PolyZonotope pZ(c, G, GI, E, id, detail::Normalized{});
//           PolyZonotope pZ(c, G, GI, E, id, detail::Verbatim{});
//           PolyZonotope pZ(Z);
//           PolyZonotope pZ(I);
//           PolyZonotope pZ(cz);
//           PolyZonotope pZ(C);
//           PolyZonotope pZ(ell);
//           PolyZonotope pZ(P);
//           PolyZonotope pZ(bundle);
//           PolyZonotope pZ = PolyZonotope::empty(n);
//           PolyZonotope pZ = PolyZonotope::origin(n);
//
// Inputs:
//           c - center (n)
//           G - dependent generators (h, n), one per row
//           GI - independent generators (q, n), one per row
//           E - exponents (h, p): E[j][i] is the exponent of the factor i in the generator j,
//             nonnegative integers
//           id - identifiers of the p factors (p), integers
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n, not empty
//           cz - a constrained zonotope: Error::not_supported
//           C - a capsule: Error::not_supported
//           ell - an ellipsoid: Error::not_supported
//           P - a polytope: Error::not_supported
//           bundle - a zonotope bundle: Error::not_supported
//           n - the dimension
//
// Outputs:
//           pZ - the polynomial zonotope with center c, dependent generators G, independent
//             generators GI, exponents E and identifiers id; the one of Z or I, whose generators
//             are dependent with E = I and new identifiers (fresh_ids); the set {0} (origin); empty
//             raises Error::not_supported
//
// See also: cora/sets/zonotope/zonotope.h, cora/sets/cont_set/cont_set.h
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/polyZonotope.m
// CORA: contSet/@polyZonotope/dim.m
// CORA: contSet/@polyZonotope/getSubset.m
// CORA: contSet/@polyZonotope/replaceId.m
// CORA: contSet/@polyZonotope/restoreId.m
// CORA: contSet/@polyZonotope/rmId.m
// CORA: contSet/@polyZonotope/onlyId.m
// CORA: contSet/@polyZonotope/noIndep.m
// CORA: contSet/@polyZonotope/isBounded.m
// CORA: contSet/@polyZonotope/isFullDim.m
// CORA: contSet/@polyZonotope/isequal.m
// CORA: contSet/@polyZonotope/empty.m
// CORA: contSet/@polyZonotope/matMap.m
// CORA: contSet/@polyZonotope/polyMap.m
// CORA: contSet/@polyZonotope/cubMap.m
// CORA: contSet/@polyZonotope/linComb.m
// CORA: contSet/@polyZonotope/lift_.m
// CORA: contSet/@polyZonotope/partZonotope.m
// CORA: contSet/@polyZonotope/convHull_.m
// CORA: contSet/@polyZonotope/outerApprox.m
// CORA: contSet/@polyZonotope/jacobian.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::tensor {
class Expr;
} // namespace cora::tensor

namespace cora::sets {

class SpectraShadow;
/// The exponent matrix E (h generators, p factors): one entry per dependent generator holding
/// its p exponents.
using Exponents = std::vector<std::vector<int>>;

class Polytope;

namespace detail {
/// Tag of the constructor for generators whose exponents are known to be distinct already (a set
/// made from another by an operation that keeps the exponents): the merge is skipped.
struct Normalized {};

/// Tag of the constructor that stores its generators exactly as given: no merge of equal exponents
/// and no zero generator dropped.
struct Verbatim {};
} // namespace detail

class ConPolyZono;
class ConZonotope;
class Capsule;
class LevelSet;
class Taylm;
class Ellipsoid;
class ZonoBundle;

/// The polynomial zonotope {c + G x^E + GI y} of a center, dependent and independent generators.
class PolyZonotope : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor c_;                ///< the center (n)
    Tensor G_;                ///< the dependent generators (h, n), one per row
    Tensor GI_;               ///< the independent generators (q, n), one per row
    Exponents E_;             ///< the exponents of the factors in every dependent generator
    std::vector<int64_t> id_; ///< the identifiers of the factors

  public:
    /// The class id of PolyZonotope.
    static constexpr ClassId kClassId = ClassId::poly_zonotope;


    // Construction --------------------------------------------------------------------------------

    /// The set of the center c (n), the dependent generator rows G (h, n) with the exponents E of
    /// the factors id (p identifiers), and the independent generator rows GI (q, n).
    PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id);

    /// The same set for dependent generators whose exponents are distinct: they are not merged;
    /// zero generators are dropped.
    PolyZonotope(Tensor c, Tensor G, const Tensor &GI, Exponents E, std::vector<int64_t> id,
                 detail::Normalized);

    /// The set with its generators exactly as given: equal exponents stay apart, and zero
    /// generators stay, dependent and independent.
    PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id,
                 detail::Verbatim);

    /// The set with elements of the shape (elem...): c (elem...), G (h, elem...), GI (q, elem...).
    static PolyZonotope tensor(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                               std::vector<int64_t> id, const Shape &shape);


    // Basic ---------------------------------------------------------------------------------------

    /// The center c (n).
    const Tensor &center() const noexcept { return c_; }

    /// The dependent generators G (h, n), one per row.
    const Tensor &generators() const noexcept { return G_; }

    /// The independent generators GI (q, n), one per row.
    const Tensor &independent_generators() const noexcept { return GI_; }

    /// The exponent matrix E of the dependent generators.
    const Exponents &exponents() const noexcept { return E_; }

    /// The identifiers of the factors.
    const std::vector<int64_t> &ids() const noexcept { return id_; }

    /// The number h of dependent generators.
    int64_t num_dependent() const noexcept { return int64_t(E_.size()); }

    /// The number p of factors.
    int64_t num_factors() const noexcept { return int64_t(id_.size()); }


    // Conversions ---------------------------------------------------------------------------------

    /// The zonotope as a polynomial zonotope: its generators are dependent, E = I, and the
    /// identifiers are 1, 2, ...
    explicit PolyZonotope(const Zonotope &Z);

    /// The set of S.zonotope(), which holds the spectrahedral shadow.
    explicit PolyZonotope(const SpectraShadow &S);

    /// The interval as a polynomial zonotope: the one of its zonotope.
    explicit PolyZonotope(const Interval &I);

    /// The set of a constrained zonotope: ConZonotope::poly_zonotope.
    explicit PolyZonotope(const ConZonotope &cz);

    /// The set of a capsule: Capsule::poly_zonotope.
    explicit PolyZonotope(const Capsule &C);

    /// The polynomial zonotope of an ellipsoid, which holds it: Ellipsoid::poly_zonotope.
    explicit PolyZonotope(const Ellipsoid &E);

    /// The set of a bounded polytope: Polytope::poly_zonotope.
    explicit PolyZonotope(const Polytope &P);

    /// The set of a zonotope bundle: ZonoBundle::poly_zonotope.
    explicit PolyZonotope(const ZonoBundle &bundle);

    /// The set of a list of Taylor models, one per coordinate (Taylm::poly_zonotope).
    explicit PolyZonotope(const std::vector<Taylm> &T);

    /// The set as a constrained polynomial zonotope without constraint rows: the same set.
    ConPolyZono con_poly_zono() const;

    /// An ellipsoid that contains the set: the shape of the interval enclosure in the principal
    /// axes, scaled by an upper bound of the quadratic form by the method (default "bernstein").
    Ellipsoid ellipsoid(const std::string &method = "bernstein") const;

    /// A level set that contains this set, of polynomials of degree at most order, see
    /// level_set.cpp.
    LevelSet level_set(int order = 2) const;

    /// A polytope that contains the set: the hull of the images of the corners of the factors,
    /// the generators of exponent >= 2 enclosed by a zonotope first.
    Polytope polytope() const;

    /// A polytope that contains the set: the halfspaces of the bounds of the support function
    /// along the template directions (k, n), one per row.
    Polytope polytope(const Tensor &directions) const;

    /// A zonotope that contains the set: a generator with only even exponents reaches [0, 1] of
    /// its length, so half of it moves to the center; constants join the center.
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The Hessian (d, d) of sum_i l_i f_i along the factors id_diff (default: all), as
    /// expressions of those factors, the parameters id_param and the n multipliers l.
    std::vector<std::vector<tensor::Expr>>
    added_terms_hessian(const std::optional<std::vector<int64_t>> &id_diff = std::nullopt,
                        const std::vector<int64_t> &id_param = {}, Tol tol = std::nullopt) const;

    /// The ratio (V_ind / V_dep)^(1/n) of the volumes of the interval enclosures of the independent
    /// and the dependent part, in the coordinates ("interval") or the principal axes ("pca").
    double approx_volume_ratio(const std::string &method = "interval") const;

    /// The Cartesian product with a zonotope: its generators are independent.
    PolyZonotope cart_prod(const Zonotope &Z) const;

    /// The Cartesian product with a polynomial zonotope: the factors of S get new identifiers.
    PolyZonotope cart_prod(const PolyZonotope &S) const;

    /// The set without the constant and zero generators and the factors that no generator uses.
    /// Method "all" (the default) and "exponentMatrix" merge equal exponents too, "states" merges
    /// nothing; tol is checked and unused.
    PolyZonotope compact(const std::optional<std::string> &method = std::nullopt,
                         Tol tol = std::nullopt) const;

    /// The dependent generators of equal exponents added into the one of the least index, the sum
    /// from the last to the first; no zero generator is dropped.
    PolyZonotope compact_gens() const;

    /// Whether the set S is proven to lie in this set, and whether the answer is certain; method
    /// "exact" (a zonotope holding a zonotope or interval) or "approx" (proof and disproof).
    std::pair<bool, bool> contains_certified(const ContSet &S, const std::string &method = "approx",
                                             Tol tol = std::nullopt) const;

    /// Whether every point (N, n) lies in one of the reduced zonotopes (order) of the 2^splits
    /// halvings of the set: false is certain, true says only that they lie in the enclosure.
    bool contains_point_set(const Tensor &points, int splits = 4, int order = 10,
                            Tol tol = std::nullopt) const;

    /// A polynomial zonotope that contains the segments between two points of the set (the linear
    /// combination of the set with itself): no convex hull in general.
    PolyZonotope convex_hull() const;

    /// A polynomial zonotope that contains the convex hull of this set and the polynomial
    /// zonotope S: the chords of each set, and those between the two.
    PolyZonotope convex_hull(const PolyZonotope &S) const;

    /// The convex hull with a zonotope.
    PolyZonotope convex_hull(const Zonotope &Z) const;

    /// The convex hull with an interval.
    PolyZonotope convex_hull(const Interval &I) const;

    /// The image of z_i = sum_k x_k (x' T[i][k] x), exact over the factors: one generator per
    /// ordered triple of generators. ind[i] lists the k that enter output i (default: all).
    PolyZonotope cubic_map(const std::vector<std::vector<Tensor>> &T,
                           const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// A polynomial zonotope has no empty member: Error::not_supported.
    static PolyZonotope empty(int64_t n);

    /// A polynomial zonotope that contains the segments between the points of this set and of S:
    /// the factors of both, with one new factor.
    PolyZonotope enclose(const PolyZonotope &S) const;

    /// The sum in which equal identifiers are the same factor: the dependency between the
    /// summands stays, a subset of the plus.
    PolyZonotope exact_plus(const PolyZonotope &S) const;

    /// The polynomial c + sum_j G_j x^E_j of every coordinate as an expression of the factors:
    /// the variable x_k is the factor ids[k] (default: the identifiers of the set).
    std::vector<tensor::Expr>
    fhandle(const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// count new identifiers that no earlier call returned and no set has (a process-wide counter):
    /// the factors of independent sets get different identifiers; equal identifiers mean the same
    /// factor.
    static std::vector<int64_t> fresh_ids(int64_t count);

    /// A random polynomial zonotope: dimension (default that of center, else 1..10), center,
    /// nr_generators, nr_factors and nr_ind_generators (defaults random), entries in [-2, 2].
    static PolyZonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                        const std::optional<Tensor> &center = std::nullopt,
                                        std::optional<int64_t> nr_generators = std::nullopt,
                                        std::optional<int64_t> nr_factors = std::nullopt,
                                        std::optional<int64_t> nr_ind_generators = std::nullopt);

    /// The subset in which the factors ids take the values val: the factors leave the set; a set
    /// without generators is the point, as a PolyZonotope. A missing identifier is
    /// Error::wrong_value.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const Tensor &val) const;

    /// The same for a factor restricted to the interval val[i] of [-1, 1]: the generators are
    /// expanded binomially in the factor (the box [-1, 1] changes nothing). An empty interval is
    /// Error::wrong_value.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const Interval &val) const;

    /// An approximation of the Hausdorff distance to the cloud (N, n): the largest distance of a
    /// vertex of the zonotope enclosures of the 2^splits parts (halved along the longest
    /// generator, default 4) to the nearest point; the set to cloud direction only.
    double hausdorff_distance(const Tensor &points, int64_t splits = 4) const;

    /// The Hessian (d, d) of the polynomial of a one-dimensional set along the factors id_diff
    /// (default: all), as expressions of those factors and the parameters id_param.
    std::vector<std::vector<tensor::Expr>>
    hessian_handle(const std::optional<std::vector<int64_t>> &id_diff = std::nullopt,
                   const std::vector<int64_t> &id_param = {}, Tol tol = std::nullopt) const;

    /// Zonotopes whose union lies in the set: boxes of the image of the dependent factors, each
    /// proven, plus the independent generators; the factors are halved down to the radius tol.
    std::vector<Zonotope> inner_approx(std::optional<double> tol = std::nullopt) const;

    /// Whether the set has a nonempty interior: true only if shown, see docs/cora-differences.md.
    /// tol (default: the repository tolerance) is checked and unused.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the set may meet a polytope: false is certain, true says nothing. tol (default: 0)
    /// widens the equalities.
    bool is_intersecting(const Polytope &P, Tol tol = std::nullopt) const;

    /// Whether the set may meet the polytope P; both methods give the same answer.
    bool is_intersecting(const Polytope &P, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(P, tol);
    }

    /// Whether the set is proven to be a polytope: one dimension, or no factor in two dependent
    /// generators (then it is a zonotope); false otherwise.
    bool is_polytope() const;

    /// Whether the set has the data of S up to tol: both compacted, the identifiers aligned, the
    /// generators compared up to order (the independent ones also up to sign).
    bool isequal(const PolyZonotope &S, Tol tol = std::nullopt) const;

    /// Whether the set equals the zonotope Z, as a polynomial zonotope.
    bool isequal(const Zonotope &Z, Tol tol = std::nullopt) const;

    /// Whether the set equals the interval I, as a polynomial zonotope.
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;

    /// The derivative of the dependent part along each factor in ids (default: all), as a
    /// polynomial zonotope over the same identifiers: E[j][k] times generator j, exponent k - 1.
    std::vector<PolyZonotope>
    jacobian(const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The Jacobian (n, d) of the polynomial along the factors id_diff (default: all), as
    /// expressions of those factors and the parameters id_param.
    std::vector<std::vector<tensor::Expr>>
    jacobian_handle(const std::optional<std::vector<int64_t>> &id_diff = std::nullopt,
                    const std::vector<int64_t> &id_param = {}) const;

    /// The set in a space of dimension N with state i at position dims[i]: a permutation of the
    /// coordinates.
    PolyZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The set of the points (1 + t)/2 x + (1 - t)/2 y, t in [-1, 1], x in this set, y in S: the
    /// factors of the two sets side by side, one new factor t.
    PolyZonotope linear_combination(const PolyZonotope &S) const;

    /// The linear combination of the set and a zonotope.
    PolyZonotope linear_combination(const Zonotope &Z) const;

    /// The linear combination of the set and an interval.
    PolyZonotope linear_combination(const Interval &I) const;

    /// M * pZ for a matrix M (k, n): exact, the factors stay.
    PolyZonotope linear_map(const Tensor &M) const;

    /// [M] * pZ for an interval matrix (with (k, n) bounds): an enclosure, the width of the matrix
    /// times the interval enclosure of the set is added as independent generators.
    PolyZonotope linear_map(const Interval &M) const;

    /// X M of the elements X, as NumPy's matmul; for vectors the map of the points x to x M.
    PolyZonotope matmul_right(const Tensor &M) const;

    /// NumPy's matmul of the elements of this set and of S, the two sets independent.
    PolyZonotope matmul(const ContSet &S) const;

    /// The matmul of the elements with equal identifiers as the same factor.
    PolyZonotope exact_matmul(const ContSet &S) const;

    using ContSet::times;

    /// The product of the elements of this set and of S entry by entry, the two sets independent.
    PolyZonotope times(const ContSet &S) const;

    /// The entrywise product with equal identifiers as the same factor.
    PolyZonotope exact_times(const ContSet &S) const;

    /// The product of two matrix-valued sets, this one n x k and S k x m, each stored column by
    /// column: exact over the shared factors; products of independent factors are new generators.
    PolyZonotope matrix_map(const PolyZonotope &S, int64_t n, int64_t k, int64_t m) const;

    /// The set without its independent generators: a subset.
    PolyZonotope no_indep() const;

    /// The part that depends on the factors ids alone (with the center) and the remainder (with
    /// the independent generators), whose sum is this set.
    std::pair<PolyZonotope, PolyZonotope> only_id(const std::vector<int64_t> &ids) const;

    /// The set {0} of n dimensions.
    static PolyZonotope origin(int64_t n);

    /// A polynomial zonotope with the small dependent generators boxed: those that depend on a
    /// factor outside ids, shortest first, while their sum stays within tol times the largest.
    PolyZonotope outer_approx(double tol, const std::vector<int64_t> &ids) const;

    /// A polynomial zonotope that contains the set, whose dependent generators are grouped by the
    /// exponents of the factors ids, each group (except the constant one) on a new factor.
    PolyZonotope part_zonotope(const std::vector<int64_t> &ids) const;

    /// The Minkowski sum with a zonotope, an interval or a point (n): they join the independent
    /// part.
    PolyZonotope plus(const Zonotope &Z) const;

    /// The sum with an interval.
    PolyZonotope plus(const Interval &I) const;

    /// The set shifted by the point v.
    PolyZonotope plus(const Tensor &v) const;

    /// The Minkowski sum with a polynomial zonotope whose factors are independent of those of this
    /// set.
    PolyZonotope plus(const PolyZonotope &S) const;

    /// The image of the polynomial z_i = sum_t coeff(i, t) prod_j x_j^E[t][j]: coeff (m, T), one
    /// exponent vector per term. The independent part becomes dependent.
    PolyZonotope polynomial_map(const Tensor &coeff, const Exponents &E) const;

    /// The image of the quadratic map z_i = x' Q[i] x: the dependent part is exact (all products
    /// of two generators), the independent part is enclosed.
    PolyZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// A polynomial zonotope of at most order * n generators that contains this one: the longest
    /// generators stay, the others become a zonotope of order 1 that joins the independent part.
    PolyZonotope reduce(int order = 1) const;

    /// The same with a method of Zonotope::reduce for the boxed generators.
    PolyZonotope reduce(const std::string &method, double order = 1) const;

    /// A set that contains this one with fewer distinct monomials: generators merge into others
    /// that differ in one factor, with the error as independent generators; exponents below eta
    /// (default 1) stay.
    PolyZonotope relax_exponents(int64_t eta = 1) const;

    /// The weights (h, h) of all possible merges of relax_exponents, 0 where there is none.
    Tensor relax_exponents_graph(int64_t eta = 1) const;

    /// The set with the identifiers old_ids renamed to new_ids: factors that get the same
    /// identifier merge, their exponents add.
    PolyZonotope replace_id(const std::vector<int64_t> &old_ids,
                            const std::vector<int64_t> &new_ids) const;

    /// The set with the identifiers of all its factors replaced.
    PolyZonotope replace_id(const std::vector<int64_t> &new_ids) const;

    /// Whether the set is also of the class type, judged on the compact set; the converted set is
    /// not returned. The vertex test of "polytope", "conZonotope" and "zonoBundle" for a set that
    /// is no zonotope is Error::not_supported.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The factors ids (default: all) set to the values x: constants move to the center, equal
    /// exponents merge. A set without generators is a point, as a PolyZonotope.
    PolyZonotope resolve(const Tensor &x,
                         const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The set with the factors ids that it lacks added, unused: their exponents are 0. A repeated
    /// identifier is Error::wrong_value.
    PolyZonotope restore_id(const std::vector<int64_t> &ids) const;

    /// A polynomial zonotope that contains the set and has no independent generators: the
    /// independent part is boxed to one generator per coordinate, made dependent.
    PolyZonotope restructure() const;

    /// The set restructured by a method, a family such as "reduce" followed by a method of
    /// Zonotope::reduce ("reduceGirard"); order and gen_order bound the factors and generators
    /// per dimension (restructure.cpp).
    PolyZonotope restructure(const std::string &method, double order,
                             double gen_order = std::numeric_limits<double>::infinity()) const;

    /// The set without the factors ids: the factors are fixed to 1 and equal generators merge. An
    /// identifier the set lacks is Error::wrong_value.
    PolyZonotope rm_id(const std::vector<int64_t> &ids) const;

    /// The halves of the box around the set, cut at its center along coordinate dim (0-based),
    /// as polynomial zonotopes on new factors: they cover the set.
    std::pair<PolyZonotope, PolyZonotope> split(int64_t dim) const;

    /// The halves of the box along every coordinate, one pair per coordinate.
    std::vector<std::pair<PolyZonotope, PolyZonotope>> split() const;

    /// The halves along the factor with the identifier id: alpha becomes (alpha +- 1) / 2, so the
    /// halves cover the set and have the identifiers of this one.
    std::pair<PolyZonotope, PolyZonotope> split_dep_factor(int64_t id) const;

    /// The halves along the factor of the largest exponent in the longest dependent generator.
    std::pair<PolyZonotope, PolyZonotope> split_longest_gen() const;

    /// The identifier of the factor that split_longest_gen halves.
    int64_t longest_gen_factor() const;

    /// The sets one below the other, in pairs, over shared factors: equal identifiers
    /// stay one factor, so independent sets need different ones; cart_prod puts them side by side.
    static PolyZonotope stack(const std::vector<PolyZonotope> &sets);

    /// The factors ids (default: all) replaced by the coordinates of inner, polynomials in its own
    /// factors, which are the same where the identifiers are; inner has no independent generators.
    PolyZonotope subs(const PolyZonotope &inner,
                      const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The sum with polynomial zonotopes whose factors are the same where the identifiers are: the
    /// centers add, the generators join over the union of the identifiers.
    PolyZonotope sum(const std::vector<PolyZonotope> &list) const;

    /// The sum of the entries of the elements along the axis, which is gone.
    template <std::integral I>
    PolyZonotope sum(I axis) const {
        return sum_axis(static_cast<int64_t>(axis));
    }

    using ContSet::support_function;
    /// The largest ("upper") or least ("lower") value of d'x over the set for directions d (...,
    /// n), bounded by the method "interval" (the zonotope, as support_function(d)), "split" (in
    /// `splits` halvings), "bnb", "bnbAdv" or "bernstein" (the last three by a Taylor model).
    Tensor support_function(const Tensor &d, const std::string &type, const std::string &method,
                            int splits = 8) const;

    using ContSet::support_function_range;
    /// The interval (..., 1) of both bounds by the method.
    Interval support_function_range(const Tensor &d, const std::string &method,
                                    int splits = 8) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // The ContSet interface
    int64_t dim_impl() const override { return c_.shape()[0]; }
    Tensor center_impl() const override;
    Set reduce_impl(int order) const override;
    Set translate_impl(const Tensor &v) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set times_impl(const Tensor &factor) const override;
    Set uminus_impl() const override;
    Set vectors_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor volume_impl(const std::string &method, int order) const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override;
    Tensor rand_point_all_impl() const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    /// The points proven to lie in the set ("approx"); "exact" for a point or a zonotope only.
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Record record_impl() const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;


  private:
    // Private -------------------------------------------------------------------------------------

    /// sum(axis) of the elements.
    PolyZonotope sum_axis(int64_t axis) const;

    /// plus of two sets of which one holds tensors.
    PolyZonotope sum_of_tensors(const PolyZonotope &S) const;

    /// The set with the elements broadcast to the shape, as vectors.
    PolyZonotope broadcasted(const Shape &full) const;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
