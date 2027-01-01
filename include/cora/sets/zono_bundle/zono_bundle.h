// zono_bundle - the class of zonotope bundles
//
//           bundle = {x | x in Z_i for every i = 1, ..., k}
//
// A bundle holds a list of zonotopes of one dimension and one batch shape and denotes the points
// that lie in all of them. Every operation works on the members with the operations of Zonotope,
// and returns a new bundle: the set is immutable. A bundle has at least one member.
//
// Syntax:
//           ZonoBundle bundle(zonotopes);
//           ZonoBundle bundle(cz);
//           ZonoBundle bundle(P);
//           ZonoBundle bundle = ZonoBundle::from(Z);
//           ZonoBundle bundle = ZonoBundle::from(I);
//           ZonoBundle bundle = ZonoBundle::empty(n);
//           ZonoBundle bundle = ZonoBundle::origin(n);
//
// Inputs:
//           zonotopes - the members Z_1, ..., Z_k: a list of at least one zonotope, of one
//             dimension and one batch shape (Error::wrong_input_in_constructor otherwise)
//           cz - a constrained zonotope of dimension n
//           P - a bounded polytope of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n, not empty
//           n - the dimension, at least 1 for empty and origin
//
// Outputs:
//           bundle - the intersection of the zonotopes; the one of cz or P; the bundle of the one
//             member Z or I; the empty set (two members without a common point); the set {0}
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/zonoBundle.m
// CORA: contSet/@zonoBundle/dim.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

class ConPolyZono;
class ConZonotope;
class PolyZonotope;
class Polytope;
class SpectraShadow;

/// The zonotope bundle: the intersection of several zonotopes.
class ZonoBundle : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<Zonotope> Z_; ///< the zonotopes whose intersection is the set

  public:
    /// The class id of ZonoBundle.
    static constexpr ClassId kClassId = ClassId::zono_bundle;


    // Construction --------------------------------------------------------------------------------

    /// The intersection of the zonotopes: at least one, of one dimension and one batch shape.
    explicit ZonoBundle(std::vector<Zonotope> zonotopes);


    // Basic ---------------------------------------------------------------------------------------

    /// The members, the zonotopes whose intersection is the set.
    const std::vector<Zonotope> &zonotopes() const noexcept { return Z_; }

    /// The number of zonotopes in the bundle.
    int64_t parallel_sets() const noexcept { return int64_t(Z_.size()); }


    // Conversions ---------------------------------------------------------------------------------

    /// The bundle of a constrained zonotope.
    explicit ZonoBundle(const ConZonotope &cz);

    /// The zonotope bundle of a polytope: the zonotopes that intersect to it.
    explicit ZonoBundle(const Polytope &P);

    /// The same set as a constrained polynomial zonotope: that of con_zonotope().
    ConPolyZono con_poly_zono() const;

    /// The same set as a constrained zonotope: the first member intersected exactly with the others
    /// in order.
    ConZonotope con_zonotope() const;

    /// The same set as a polynomial zonotope: Polytope::poly_zonotope of polytope(). Not a batch.
    PolyZonotope poly_zonotope() const;

    /// The halfspace form: the intersection of the polytopes of the members.
    Polytope polytope() const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// The member of least volume, the product of the sums of |G| per row: an enclosure of the
    /// bundle. Not a batch.
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The Cartesian product with a bundle (every pair of members), a zonotope, an interval or a
    /// point (n2), member by member: exact.
    ZonoBundle cart_prod(const ZonoBundle &S) const;

    /// The Cartesian product with a zonotope.
    ZonoBundle cart_prod(const Zonotope &Z) const;

    /// The Cartesian product with an interval.
    ZonoBundle cart_prod(const Interval &I) const;

    /// The Cartesian product with a point.
    ZonoBundle cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point p (n1) with a bundle.
    static ZonoBundle cart_prod(const Tensor &p, const ZonoBundle &bundle);

    /// Whether the bundle contains each point of p (..., N, n), or the one point (n), up to tol: a
    /// mask (..., N). The method is "exact", "exact:zonotope", "exact:polytope" (the polytope of
    /// the bundle) or "approx" (as "exact"); not a batch.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the bundle contains the zonotope S, by the method.
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the bundle contains the interval I, by the method.
    bool contains(const Interval &I, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the bundle contains the zonotope bundle S, by the method.
    bool contains(const ZonoBundle &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// The bundle of the convex hull of the polytopes of the two bundles; an empty bundle gives
    /// the other.
    ZonoBundle convex_hull(const ZonoBundle &S) const;

    /// The empty set of n >= 1 dimensions: the zonotopes {0} and {e_1}, which share no point.
    static ZonoBundle empty(int64_t n);

    /// A bundle that encloses this one and S, member by member (S needs as many members).
    ZonoBundle enclose(const ZonoBundle &S) const;

    /// The bundle that encloses this one and a zonotope.
    ZonoBundle enclose(const Zonotope &Z) const;

    /// The same with the second set M this + S for a square M: M Z_i + S for a zonotope S, and
    /// M Z_i + the zonotope of the interval enclosure of S for a bundle S.
    ZonoBundle enclose(const Tensor &M, const ZonoBundle &S) const;

    /// The bundle that encloses this one and its image M B + Zplus.
    ZonoBundle enclose(const Tensor &M, const Zonotope &Zplus) const;

    /// A bundle that tightly encloses this one and S: the hull vertices enclosed in the frame of
    /// every matrix of W (n, n) and in their principal axes, the intersection of those zonotopes.
    ZonoBundle enclose_tight(const ZonoBundle &S, const std::vector<Tensor> &W) const;

    /// A zonotope as a bundle of one member; static, because a one-element list is also a list of
    /// members.
    static ZonoBundle from(const Zonotope &Z);

    /// The bundle of a single interval: its zonotope as the one member.
    static ZonoBundle from(const Interval &I);

    /// A random bundle: dimension (default 1..10) and nr_zonotopes (default 2..5), all members
    /// random zonotopes about one center, each moved so that the center stays inside.
    static ZonoBundle generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                      std::optional<int64_t> nr_zonotopes = std::nullopt);

    /// The intersection with a bundle: exact, the members of both.
    ZonoBundle intersect(const ZonoBundle &S) const;

    /// The intersection with a zonotope.
    ZonoBundle intersect(const Zonotope &Z) const;

    /// The intersection with an interval.
    ZonoBundle intersect(const Interval &I) const;

    /// Always true: a bundle is an intersection of bounded sets.
    bool is_bounded() const;

    /// Whether the set has a nonempty interior: every member is full-dimensional and so is the
    /// intersection (decided on its constrained zonotope). Not a batch; tol: the repository one.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the bundle meets a bundle. Method "exact" is false only if proved disjoint;
    /// "approx" tests the interval enclosures, S's enlarged by tol. Not a batch.
    bool is_intersecting(const ZonoBundle &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the bundle intersects the zonotope Z, by the method.
    bool is_intersecting(const Zonotope &Z, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the bundle intersects the interval I, by the method.
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the bundle intersects each point p (..., n): a flag per point; tol is as in
    /// contains.
    Mask is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the bundles are the same set: the members agree one by one, else each contains the
    /// other. Not a batch; tol: the repository one.
    bool isequal(const ZonoBundle &S, Tol tol = std::nullopt) const;

    /// The bundle in N dimensions whose state dims[i] is state i (a permutation of all N states):
    /// every member lifted.
    ZonoBundle lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * bundle for a matrix M (..., k, n): every member mapped, an enclosure.
    ZonoBundle linear_map(const Tensor &M) const;

    /// [M] * bundle for an interval matrix ((k, n) bounds): every member mapped, an enclosure.
    ZonoBundle linear_map(const Interval &M) const;

    /// The origin {0} in n >= 1 dimensions: one member without generators.
    static ZonoBundle origin(int64_t n);

    /// The Minkowski sum with a point v (..., n): every member moved.
    ZonoBundle plus(const Tensor &v) const;

    /// The sum with a zonotope, added to every member.
    ZonoBundle plus(const Zonotope &Z) const;

    /// The sum with an interval, added to every member as its zonotope.
    ZonoBundle plus(const Interval &I) const;

    /// The sum with a zonotope bundle: every member plus every member of S (k1 k2 members), an
    /// enclosure (docs/cora-differences.md).
    ZonoBundle plus(const ZonoBundle &S) const;

    /// An enclosure of {(x' Q_i x)_i | x in bundle}: every member's quad_map.
    ZonoBundle quad_map(const std::vector<Tensor> &Q) const;

    using ContSet::rand_point;

    /// num_samples random points as rows (num_samples, n): type "standard" or "extreme", as
    /// ConZonotope::rand_point of the constrained zonotope. Not a batch.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// Every member reduced by the method of that name (Zonotope::reduce, default "girard") to at
    /// most order * n generators; for "adaptive" order is the share diag_percent.
    ZonoBundle reduce(double order = 1, const std::string &method = "girard") const;

    /// One zonotope with n generators around the bundle: the parallelotope in the directions of the
    /// n longest generators of all members (method "methC"), or in those of least volume among
    /// the filtered ones ("volume"). Not a batch.
    Zonotope reduce_combined(const std::string &method = "methC",
                             std::optional<int> filter_length1 = std::nullopt,
                             std::optional<int> filter_length2 = std::nullopt) const;

    /// The bundle with member `index` (0-based) replaced by Z.
    ZonoBundle replace(int64_t index, const Zonotope &Z) const;

    /// Whether the bundle is also a set of the class type ("origin", "interval", "emptySet",
    /// "conZonotope", "polytope", ...); the converted set is not returned. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The bundle of parallelotopes around the intersection of the members reduced to order 1, each
    /// in the directions of one of them. Not a batch.
    ZonoBundle shrink() const;

    /// The two sets cut at the middle of coordinate N (0-based) of the interval enclosure of the
    /// bundle: the intersections with the two halves of the interval. Not a batch.
    std::pair<ZonoBundle, ZonoBundle> split(int64_t N) const;

    /// The pair of halves for every coordinate.
    std::vector<std::pair<ZonoBundle, ZonoBundle>> split() const;

    /// An enclosure of the union with a bundle: the union of the constrained zonotopes
    /// (ConZonotope::unite), as a bundle. Not a batch.
    ZonoBundle unite(const ZonoBundle &S) const;

    /// The union with a zonotope, enclosed by a bundle.
    ZonoBundle unite(const Zonotope &Z) const;

    /// The union with an interval, enclosed by a bundle.
    ZonoBundle unite(const Interval &I) const;

    /// The volume of the polytope of the bundle: Inf if unbounded, 0 if empty or flat.
    double volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    // The unchecked implementations of the ContSet interface and its generic operations.
    int64_t dim_impl() const override { return Z_.front().dim(); }
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set translate_impl(const Tensor &v) const override;
    Set reduce_impl(int order) const override;
    Interval interval_impl() const override;
    // the random points, the vertices and the predicates
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Tensor rand_point_all_impl() const override { return vertices_impl(); }
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set enlarge_impl(const Tensor &factor) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set enclose_impl(const ContSet &S2) const override;
};

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
