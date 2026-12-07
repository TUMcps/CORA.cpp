// poly_zonotope - the class of polynomial zonotopes, as CORA's polyZonotope
//
// The set is { c + sum_j (prod_i a_i^E(i,j)) g_j + sum_k b_k gi_k | a_i, b_k in [-1, 1] }: the
// dependent generators g_j carry monomials of the factors a_i, the independent ones gi_k the
// factors b_k. Stored batch first as Zonotope (#163): the center c (n), one generator per row.
// The factors have identifiers id, so that two sets with the same identifier share the factor and
// keep their dependency. The set is a single one (no batch) of the tensors' backend; the exponents
// and the identifiers are integers on the host. As in CORA the constructor merges the dependent
// generators that have the same exponents and drops those that are zero.
//
// Syntax:
//           PolyZonotope pZ(c, G, GI, E, id);
//           PolyZonotope pZ(Z);
//           PolyZonotope pZ(I);
//
// Operations:
//           one file each in src/cont_set/poly_zonotope/, named as CORA's @polyZonotope; the
//           constructor checks its input (poly_zonotope.cpp)
//
// See also: cora/cont_set/zonotope/zonotope.h, cora/cont_set/cont_set.h
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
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

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

/// The exponent matrix E (p factors, h generators), one entry per dependent generator holding
/// its p exponents.
using Exponents = std::vector<std::vector<int>>;

class Polytope;

namespace detail {
/// Tag of the constructor for generators whose exponents are known to be distinct already (a set
/// made from another by an operation that keeps the exponents): the merge is skipped.
struct Normalized {};

/// Tag of the constructor that stores its generators exactly as given: no merge of equal exponents
/// and no zero generator dropped (the poly-adaptive algorithm, whose float definition keeps both).
struct Verbatim {};
} // namespace detail

class ConZonotope;
class Capsule;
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

    /// The polynomial zonotope of another set class: CORA defines them by vertices or Taylor
    /// models, Error::not_supported.
    explicit PolyZonotope(const ConZonotope &);

    /// The polynomial zonotope that holds a capsule.
    explicit PolyZonotope(const Capsule &);

    /// The polynomial zonotope that holds an ellipsoid.
    explicit PolyZonotope(const Ellipsoid &);

    /// The polynomial zonotope that holds a polytope.
    explicit PolyZonotope(const Polytope &);

    /// The polynomial zonotope that holds a zonotope bundle.
    explicit PolyZonotope(const ZonoBundle &);

    /// The set of the center c (n), the dependent generator rows G (h, n) with the exponents E of
    /// the factors id (p identifiers), and the independent generator rows GI (q, n).
    PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id);

    /// As the constructor above for a set whose dependent generators have distinct exponents, which
    /// stay as they are (no merge of equal exponents, zero generators stay).
    PolyZonotope(Tensor c, Tensor G, const Tensor &GI, Exponents E, std::vector<int64_t> id,
                 detail::Normalized);

    /// As the constructors above for a set whose generators are kept exactly as they are: equal
    /// exponents stay apart, and zero generators stay, dependent and independent.
    PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id,
                 detail::Verbatim);

    /// The zonotope as a polynomial zonotope: its generators are dependent, E = I (CORA's
    /// polyZonotope(Z)); the identifiers are 1, 2, ...
    explicit PolyZonotope(const Zonotope &Z);


    // Basic ---------------------------------------------------------------------------------------

    /// The center c (n) and the generator rows G (h, n) and GI (q, n).
    const Tensor &center() const noexcept { return c_; }

    /// The dependent generators G, one per row.
    const Tensor &generators() const noexcept { return G_; }

    /// The independent generators GI, one per row.
    const Tensor &independent_generators() const noexcept { return GI_; }

    /// The exponent matrix E of the dependent generators.
    const Exponents &exponents() const noexcept { return E_; }

    /// The identifiers of the factors.
    const std::vector<int64_t> &ids() const noexcept { return id_; }

    /// The number of dependent generators and of factors.
    int64_t num_dependent() const noexcept { return int64_t(E_.size()); }

    /// The number of factors.
    int64_t num_factors() const noexcept { return int64_t(id_.size()); }


    // Conversions ---------------------------------------------------------------------------------

    /// The box as a polynomial zonotope with one dependent generator per dimension.
    explicit PolyZonotope(const Interval &I);

    /// A zonotope that contains the set (CORA's zonotope): a generator with only even exponents
    /// is a half-length generator and moves half of itself to the center.
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The Cartesian product with a zonotope (CORA's cartProd): its generators are independent.
    PolyZonotope cart_prod(const Zonotope &Z) const;

    /// The set without the generators that are zero and the factors that no generator uses (CORA's
    /// compact_ "all", whose exponent merging the constructor does). The only method is "all" (the
    /// default); tol is checked and unused.
    PolyZonotope compact(const std::optional<std::string> &method = std::nullopt,
                         Tol tol = std::nullopt) const;

    /// The dependent generators of equal exponents added into the one of the least index, the sum
    /// from the last column to the first (CORALean's compactGens); no zero generator is dropped.
    PolyZonotope compact_gens() const;

    /// A polynomial zonotope that contains the segments between two points of the set (CORA's
    /// convHull_ of one argument: linear_combination with itself, no hull in general) or the union
    /// of this set and S (CORA's convHull_ of two): the chords of each set, those with each other.
    PolyZonotope convex_hull() const;

    /// The convex hull with a polynomial zonotope.
    PolyZonotope convex_hull(const PolyZonotope &S) const;

    /// The convex hull with a zonotope.
    PolyZonotope convex_hull(const Zonotope &Z) const;

    /// The convex hull with a box.
    PolyZonotope convex_hull(const Interval &I) const;

    /// The image of z_i = sum_k x_k (x' T[i][k] x) (CORA's cubMap), exact over the factors: one
    /// generator per ordered triple of generators. ind[i] lists the k that enter output i (default:
    /// all).
    PolyZonotope cubic_map(const std::vector<std::vector<Tensor>> &T,
                           const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// CORA's empty: a polynomial zonotope has no empty member here (CORALean's wrapper holds it),
    /// Error::not_supported.
    static PolyZonotope empty(int64_t n);

    /// A polynomial zonotope that contains the segments between the points of this set and of S
    /// (CORA's enclose): the convex hull, with one new factor.
    PolyZonotope enclose(const PolyZonotope &S) const;

    /// The sum in which equal identifiers are the same factor (CORA's exactPlus): the dependency
    /// between the summands stays, a subset of the plus.
    PolyZonotope exact_plus(const PolyZonotope &S) const;

    /// The subset in which the factors ids take the values val (CORA's getSubset): the factors
    /// leave the set; a set without generators is the point, as a PolyZonotope. Unknown
    /// identifiers are Error::wrong_value.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const Tensor &val) const;

    /// The same for a factor restricted to the box val[i] of [-1, 1]: the generators are expanded
    /// binomially in the factor (a factor with the box [-1, 1] stays). An empty box is
    /// Error::wrong_value.
    PolyZonotope get_subset(const std::vector<int64_t> &ids, const Interval &val) const;

    /// Whether the set has a nonempty interior (CORA's isFullDim): true only if shown, see
    /// docs/cora-differences.md. tol (default: the repository tolerance) is the rank tolerance.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the set may meet a polytope (CORA's isIntersecting_ with type "approx"): false is
    /// certain, true says nothing. tol (default: the repository tolerance) widens the equalities.
    bool is_intersecting(const Polytope &P, Tol tol = std::nullopt) const;

    /// Whether the set intersects the polytope P, by the method.
    bool is_intersecting(const Polytope &P, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method, "is_intersecting");
        return is_intersecting(P, tol);
    }

    /// Whether the set equals S up to tol (CORA's isequal): both compacted, the identifiers
    /// aligned, the generators compared up to order (the independent ones also up to sign). A
    /// zonotope or a box is compared as a polynomial zonotope; another dimension is false.
    bool isequal(const PolyZonotope &S, Tol tol = std::nullopt) const;

    /// Whether the set equals the zonotope Z.
    bool isequal(const Zonotope &Z, Tol tol = std::nullopt) const;

    /// Whether the set equals the box I.
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;

    /// The derivative of the dependent part along each factor in ids (default: all), as a
    /// polynomial zonotope over the same identifiers (CORA's jacobian): E[k, i] times generator i
    /// with the exponent of k lowered by one, center 0.
    std::vector<PolyZonotope>
    jacobian(const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The set in a space of dimension N with state i at position dims[i] (CORA's lift_, whose
    /// projection is the inverse permutation): a permutation of the coordinates.
    PolyZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The set of the points (1 - t)/2 x + (1 + t)/2 y, t in [-1, 1], x in this set, y in S (CORA's
    /// linComb): the factors of the two sets side by side, one new factor t. A zonotope or a box is
    /// taken as a polynomial zonotope.
    PolyZonotope linear_combination(const PolyZonotope &S) const;

    /// The linear combination of the set and a zonotope.
    PolyZonotope linear_combination(const Zonotope &Z) const;

    /// The linear combination of the set and a box.
    PolyZonotope linear_combination(const Interval &I) const;

    /// M * pZ for a matrix M (k, n): exact, the factors stay.
    PolyZonotope linear_map(const Tensor &M) const;

    /// [M] * pZ for an interval matrix (with (n, n) bounds): an enclosure, the width of the matrix
    /// times the box of the set is added as independent generators (CORA's intervalMatrix mtimes).
    PolyZonotope linear_map(const Interval &M) const;

    /// The product of two matrix-valued sets, this one n x k and S k x m, each stored column by
    /// column (CORA's matMap): exact over the shared factors, the products of independent factors
    /// are new independent generators.
    PolyZonotope matrix_map(const PolyZonotope &S, int64_t n, int64_t k, int64_t m) const;

    /// The set without its independent generators (CORA's noIndep): a subset.
    PolyZonotope no_indep() const;

    /// The part that depends on the factors ids alone (with the center) and the remainder (with the
    /// independent generators), whose sum is this set (CORA's onlyId).
    std::pair<PolyZonotope, PolyZonotope> only_id(const std::vector<int64_t> &ids) const;

    /// The set {0} of n dimensions (CORA's polyZonotope.origin).
    static PolyZonotope origin(int64_t n);

    /// A polynomial zonotope with the small dependent generators boxed (CORA's outerApprox): those
    /// that depend on a factor outside ids, sorted by size, while their sum stays within tol times
    /// the largest generator; they leave the dependent part and join the independent box.
    PolyZonotope outer_approx(double tol, const std::vector<int64_t> &ids) const;

    /// A polynomial zonotope that contains the set, whose dependent generators are grouped by the
    /// exponents of the factors ids, each group (except the constant one) on a new factor (CORA's
    /// partZonotope). The chosen factors stay with zero exponents.
    PolyZonotope part_zonotope(const std::vector<int64_t> &ids) const;

    /// The Minkowski sum with a zonotope, a box or a point (n, 1): they join the independent part.
    PolyZonotope plus(const Zonotope &Z) const;

    /// The sum with a box.
    PolyZonotope plus(const Interval &I) const;

    /// The set shifted by the point v.
    PolyZonotope plus(const Tensor &v) const;

    /// The Minkowski sum with a polynomial zonotope of its own factors (CORA's plus): the factors
    /// are independent of those of this set.
    PolyZonotope plus(const PolyZonotope &S) const;

    /// The image of the polynomial z_i = sum_t coeff(i, t) prod_j x_j^E[t][j] (CORA's polyMap):
    /// coeff (m, T), one exponent vector per term. The independent part becomes dependent
    /// (docs/cora-differences.md).
    PolyZonotope polynomial_map(const Tensor &coeff, const Exponents &E) const;

    /// The image of the quadratic map z_i = x' Q[i] x (CORA's quadMap(pZ, Q)): the dependent part
    /// is exact (all products of two generators), the independent part is enclosed.
    PolyZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// A polynomial zonotope of at most order * n generators that contains this one (CORA's reduce
    /// with "girard"): the longest generators stay, the others become a zonotope that is reduced
    /// to order 1 and joins the independent part. Not "adaptive" (docs/cora-differences.md).
    PolyZonotope reduce(int order = 1) const;

    /// The set with the identifiers old_ids renamed to new_ids (CORA's replaceId): factors that get
    /// the same identifier merge, their exponents add. Without old_ids all identifiers are renamed.
    PolyZonotope replace_id(const std::vector<int64_t> &old_ids,
                            const std::vector<int64_t> &new_ids) const;

    /// The set with the identifiers of its factors replaced.
    PolyZonotope replace_id(const std::vector<int64_t> &new_ids) const;

    /// Whether the set is also of the CORA type (CORA's representsa_), judged on the compact set;
    /// the converted set is not returned. The vertex test of "polytope", "conZonotope" and
    /// "zonoBundle" for a set that is no zonotope is Error::not_supported.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The factors ids (default: all) set to the values x (CORA's resolve): constants move to the
    /// center, equal exponents merge. A set without generators is a point, as a PolyZonotope here.
    PolyZonotope resolve(const Tensor &x,
                         const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The set with the factors ids that it lacks added, unused (CORA's restoreId): their exponents
    /// are 0. Repeated identifiers in ids are Error::wrong_value.
    PolyZonotope restore_id(const std::vector<int64_t> &ids) const;

    /// A polynomial zonotope that contains the set and has no independent generators (CORALean's
    /// restructure): the independent part is boxed to one generator per coordinate, made dependent.
    PolyZonotope restructure() const;

    /// The set without the factors ids (CORA's rmId): the factors are fixed to 1 and equal
    /// generators merge. An identifier the set lacks is Error::wrong_value (CORA ignores it).
    PolyZonotope rm_id(const std::vector<int64_t> &ids) const;

    /// The halves along the factor with the identifier id (CORA's splitDepFactor): alpha becomes
    /// (alpha +- 1) / 2, so the halves cover the set and have the identifiers of this one.
    std::pair<PolyZonotope, PolyZonotope> split_dep_factor(int64_t id) const;

    /// The halves along the factor of the exponent largest in the longest dependent generator
    /// (CORA's splitLongestGen).
    std::pair<PolyZonotope, PolyZonotope> split_longest_gen() const;

    /// The sets one below the other, in pairs, shared identifiers staying one factor (CORA's
    /// stack).
    static PolyZonotope stack(const std::vector<PolyZonotope> &sets);

    /// The factors ids (default: all) replaced by the coordinates of inner, polynomials in its own
    /// factors, which are the same where the identifiers are (CORA's subs); inner has no
    /// independent generators.
    PolyZonotope subs(const PolyZonotope &inner,
                      const std::optional<std::vector<int64_t>> &ids = std::nullopt) const;

    /// The sum with polynomial zonotopes whose factors are the same where the identifiers are
    /// (CORA's sum): the centers add, the generators join over the union of the identifiers.
    PolyZonotope sum(const std::vector<PolyZonotope> &list) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // The ContSet interface, as CORA's methods of the same names
    int64_t dim_impl() const override { return c_.shape()[0]; }
    Tensor center_impl() const override;
    Set reduce_impl(int order) const override;
    Set translate_impl(const Tensor &v) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t N, Rng &rng) const override;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    std::vector<Outline> vertices_impl() const override;
    std::vector<std::vector<Point3>> vertices_3d_impl() const override;
    std::string display_impl() const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
