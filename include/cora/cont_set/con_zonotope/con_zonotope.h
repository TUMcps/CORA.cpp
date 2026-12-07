// con_zonotope - the class of constrained zonotopes, as CORA's conZonotope
//
// Batch first (#163): the center c is (..., n), the generators G (..., m, n), one per row, and the
// factor polytope A x = b (A (..., p, m), b (..., p); CORALean's P), built by the Polytope's row
// operations (pad_left, stack_rows, ...); p = 0 is a zonotope. Points are (..., n), N points
// (..., N, n). Immutable. center() is CORA's center (a point inside the set), c() the stored
// offset; empty if the constraints have no solution in the box.
//
// Syntax:
//           ConZonotope cz(c, G, A, b);
//           ConZonotope cz(Z);
//           ConZonotope::empty(n);
//
// Operations:
//           constructors (con_zonotope.cpp), empty, center, interval, is_bounded, is_full_dim,
//           compact, cart_prod, intersect, con_intersect, enclose, convex_hull, cubic_map,
//           intersect_strip, contains, approximate_bounds, display, origin, plus, linear_map,
//           lift, reduce, quad_map, rescale, representsa, isequal, is_intersecting, split, unite,
//           mink_diff, project, support_function, vertices, rand_point, zonotope,
//           zono_bundle, polytope, generate_random, cut, interval_tight, interval_cert (one file
//           each).
//
// See also: cora/cont_set/cont_set.h, cora/cont_set/zonotope/zonotope.h
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@conZonotope/dim.m
// CORA: contSet/@conZonotope/generators.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class ZonoBundle;

/// The constrained zonotope {c + G b | |b|_inf <= 1, A b = b'}: a zonotope cut by linear
/// equalities.
class ConZonotope : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor c_;   ///< the center (batch..., n)
    Tensor G_;   ///< the generators (batch..., m, n), one per row
    Polytope F_; ///< the factor polytope: the constraints A x = b on the factors

  public:
    /// The class id of ConZonotope.
    static constexpr ClassId kClassId = ClassId::con_zonotope;

    /// The multipliers of one bound of max / min e'(c + G x): y for the rows C x <= d, zu and zl
    /// for the two halves of A x = b. Any values bound soundly (below 0 counts as 0); the dual
    /// solution of the program bounds tightly.
    struct CertWeights {
        /// The multipliers y of the equalities.
        std::vector<double> y;
        /// The multipliers zu of the upper bounds of the factors.
        std::vector<double> zu;
        /// The multipliers zl of the lower bounds of the factors.
        std::vector<double> zl;
    };

    /// The multipliers of both ends of every coordinate: `up[i]` bounds e_i'x, `lo[i]` bounds
    /// -e_i'x.
    struct Certificate {
        /// The certificate of the upper end of each coordinate.
        std::vector<CertWeights> up;
        /// The certificate of the lower end of each coordinate.
        std::vector<CertWeights> lo;
    };

    /// c + G x with A x = b and C x <= d on the factors x in [-1, 1] (CORALean's ConZonotope with
    /// its halfspace polytope), a single set: c (n), G (h, n) one generator per row, A (p, h), b
    /// (p), C (q, h), d (q). What a polytope cuts from a set without CORA's slack factors.
    struct Cut {
        /// The center c (n).
        Tensor c;
        /// The generators G (h, n), one per row.
        Tensor G;
        /// The equality matrix A (p, h).
        Tensor A;
        /// The equality offset b (p).
        Tensor b;
        /// The inequality matrix C (q, h).
        Tensor C;
        /// The inequality offset d (q).
        Tensor d;

        /// The image M (m, n) of the set, the rows unchanged.
        Cut linear_map(const Tensor &M) const;

        /// A box that holds the set, from `passes` Fourier-Motzkin passes on the rows (see
        /// ConZonotope::interval_tight); empty if a pass proves the rows infeasible.
        Interval interval_tight(int passes) const;

        /// The multipliers of the linear programs of every coordinate (see CertWeights); none if
        /// a program has no solution, the set being empty.
        std::optional<Certificate> certificate() const;

        /// The box of the weak-duality bounds at the multipliers (see ConZonotope::interval_cert);
        /// the second form takes them from the linear programs, empty if there are none.
        Interval interval_cert(const Certificate &w) const;

        /// The box around the set from its certificates.
        Interval interval_cert() const;

        /// The coordinatewise cut of interval_cert() and interval_tight(passes) (CORALean's
        /// `intervalCertTight`); empty if either is or the cut is.
        Interval interval_cert_tight(int passes) const;
    };

    /// The matrices E, F, A, C of an observer, for the gain "wang-FRad" of intersect_strip.
    using StripObserver = Zonotope::StripObserver;

    /// CORA's options.nn of approximateBoundsWithGPU.
    struct BoundsOptions {
        std::string method = "fourier-motzkin"; ///< or "exact" (a linear program per bound)
        int max_iter = 4;                       ///< passes of the Fourier-Motzkin tightening
        bool batch_union = true;                ///< the union constraints become batch members
        std::string order = "cora"; ///< Fourier-Motzkin's sums: CORA's, or "coralean" (bit-exact)
    };

    /// The bounds of a batch of constrained zonotopes: the box (l, u) (..., n) and the bounds
    /// (bl, bu) (..., q) of the factors; NaN and 0 for an empty member.
    struct Bounds {
        /// The lower bounds l of the set (..., n).
        Tensor l;
        /// The upper bounds u of the set (..., n).
        Tensor u;
        /// The lower bounds bl of the factors.
        Tensor bl;
        /// The upper bounds bu of the factors.
        Tensor bu;
    };


    // Construction --------------------------------------------------------------------------------

    /// The constrained zonotope of the center c (..., n), the generators G (..., m, n), one per
    /// row (#163), and the constraints A x = b (A (..., p, m), b (..., p)); without A and b no
    /// constraint.
    ConZonotope(const Tensor &c, const Tensor &G);

    /// The constrained zonotope of the center c, the generators G and the constraints A x = b.
    ConZonotope(Tensor c, Tensor G, Tensor A, Tensor b);

    /// The set c + G x of the factors x in the unit box and in the polytope F = {x | A x = b}
    /// (CORALean's coefficient polytope): equalities only, of the batch shape of c.
    ConZonotope(Tensor c, Tensor G, Polytope F);

    /// A zonotope or a box as a constrained zonotope without constraints (CORA's conversions).
    explicit ConZonotope(const Zonotope &Z);

    /// CORA's legacy forms conZonotope(Z) and conZonotope(Z, A, b): Z = [c G] (..., n, 1 + m), b
    /// (..., p); no constraints if A and b are not given.
    static ConZonotope from_matrix(const Tensor &Z, const std::optional<Tensor> &A = std::nullopt,
                                   const std::optional<Tensor> &b = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The stored center c (..., n), generator rows G (..., m, n), constraint matrix A (..., p, m)
    /// and offset b (..., p); A and b are the equalities of the factor polytope.
    const Tensor &c() const noexcept { return c_; }

    /// The generators G (batch..., h, n), one per row.
    const Tensor &generators() const noexcept { return G_; }

    /// The number h of generators.
    int64_t nr_generators() const { return G_.size(-2); }

    /// The equality matrix A of the constraints A x = b.
    const Tensor &A() const { return F_.Ae(); }

    /// The equality offset b of the constraints A x = b.
    const Tensor &b() const { return F_.be(); }

    /// The factor polytope {x | A x = b} (without the unit box, which every factor keeps).
    const Polytope &factor_polytope() const noexcept { return F_; }


    // Conversions ---------------------------------------------------------------------------------

    /// The constrained zonotope of a polytope or a bundle (CORA's conZonotope(S)).
    explicit ConZonotope(const Polytope &P, const std::string &method = "exact:supportFunc",
                         const std::optional<Interval> &box = std::nullopt);

    /// The constrained zonotope that holds a zonotope bundle.
    explicit ConZonotope(const ZonoBundle &bundle);

    /// The constrained zonotope of a box.
    explicit ConZonotope(const Interval &I);

    /// The same set in halfspace form (CORA's polytope): the facets of the zonotope [c; -b],
    /// [G; A], cut at 0 in the last coordinates. Not a batch.
    Polytope polytope() const;

    /// The same set as a bundle of zonotopes (CORA's zonoBundle): the factors solved from the
    /// constraints are bounded by the slabs of the box, one zonotope per factor.
    /// Not a batch.
    ZonoBundle zono_bundle() const;

    /// A zonotope that contains the set (CORA's zonotope): method "nullSpace" (default) takes the
    /// range of the free factors (linear programs), "reduce" reduces the lifted set (Girard). An
    /// empty set is Error::empty_set. Not a batch.
    Zonotope zonotope(const std::string &method = "nullSpace") const;


    // Operations ----------------------------------------------------------------------------------

    /// Bounds of the set c + G x + [-dr, dr], |x|_inf <= 1, A x <= b, for a batch (c (..., n), G
    /// (..., m, n), A (..., p, q), b (..., p), dr (..., n)); the first num_union_const rows of A x
    /// <= b are a union, the rest an intersection (method "fourier-motzkin").
    static Bounds approximate_bounds(const Tensor &c, const Tensor &G, const Tensor &A,
                                     const Tensor &b,
                                     const std::optional<Tensor> &dr = std::nullopt,
                                     int num_union_const = 1,
                                     const std::optional<BoundsOptions> &options = std::nullopt);

    /// The Cartesian product with a constrained zonotope, a zonotope, a box or a point (n2):
    /// exact; centers stack, generators and constraints sit on the block diagonal.
    ConZonotope cart_prod(const ConZonotope &S) const;

    /// The Cartesian product with a zonotope.
    ConZonotope cart_prod(const Zonotope &Z) const;

    /// The Cartesian product with a box.
    ConZonotope cart_prod(const Interval &I) const;

    /// The Cartesian product with a point.
    ConZonotope cart_prod(const Tensor &p) const;

    /// The Cartesian product of a point p (n1) with a constrained zonotope.
    static ConZonotope cart_prod(const Tensor &p, const ConZonotope &cz);

    /// Without the constraint rows 0 = 0 and the generators that are zero and appear in no
    /// constraint (method "zeros", "all"); "aligned" leaves the set as it is. Only exact zeros
    /// count; tol is checked.
    ConZonotope compact(const std::optional<std::string> &method = std::nullopt,
                        Tol tol = std::nullopt) const;

    /// The points of this set whose image under M (n2, n) is in cz2 (CORA's conIntersect): exact.
    ConZonotope con_intersect(const ConZonotope &cz2, const Tensor &M) const;

    /// Whether the set contains the points p (..., n), a zonotope or a box, up to tol in the norm
    /// of the set (a linear program per point). Not a batch.
    bool contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains the zonotope S, by the method.
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains the box I, by the method.
    bool contains(const Interval &I, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// The convex hull with a constrained zonotope, a zonotope, a box or a point (n) (CORA's
    /// convHull_): exact. method "exact" and "exact:Raghuraman" (default) or "exact:Kochdumper".
    ConZonotope convex_hull(const ConZonotope &S,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with a zonotope, by the method.
    ConZonotope convex_hull(const Zonotope &Z,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with a box, by the method.
    ConZonotope convex_hull(const Interval &I,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with a point, by the method.
    ConZonotope convex_hull(const Tensor &p, const std::string &method = "exact:Raghuraman") const;

    /// The convex hull of this set and the others at once (CORA's convHull_ with a list).
    ConZonotope convex_hull(const std::vector<ConZonotope> &others) const;

    /// An enclosure of {(x' T_i x) x | x in cz}: T[i][k] are the (n, n) matrices of output i,
    /// ind[i] lists the k that enter it (empty: all). Not a batch if there are constraints.
    ConZonotope cubic_map(const std::vector<std::vector<Tensor>> &T,
                          const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// An enclosure of {(x1' T_i x2) x3 | x1 in cz, x2 in cz2, x3 in cz3}, with z_i as above.
    ConZonotope cubic_map(const ConZonotope &cz2, const ConZonotope &cz3,
                          const std::vector<std::vector<Tensor>> &T,
                          const std::vector<std::vector<int64_t>> &ind = {}) const;

    /// The set cut by a polytope: each inequality a'x <= b stays a row a'G x <= b - a'c on the
    /// factors (widened by the rounding of carrying it), an equality is two rows. CORALean's
    /// intersectHPolytope; CORA's polytope/and_ adds a factor and solves a program per row.
    Cut cut(const Polytope &P) const;

    /// The empty set of n dimensions (CORA's conZonotope.empty): no generators and the constraint
    /// 0 = 1, so that every operation on it stays an enclosure (CORA's has a center without
    /// columns, which and_ and cartProd_ mishandle; docs/cora-differences.md).
    static ConZonotope empty(int64_t n);

    /// A constrained zonotope that encloses this one and cz2 (CORA's enclose); cz2 must carry the
    /// constraints of this set (it is a linear image of it), else Error::special_error. With
    /// (M, S) the second set is M * this + S for a constrained zonotope S, or + t for a point t.
    ConZonotope enclose(const ConZonotope &cz2) const;

    /// The set that encloses this one and its image M S + the set S (CORA's enclose).
    ConZonotope enclose(const Tensor &M, const ConZonotope &S) const;

    /// The set that encloses this one and its image M S + t for a point t.
    ConZonotope enclose(const Tensor &M, const Tensor &t) const;

    /// The linear programs over the factors: the factor polytope in the unit box. Not a batch.
    Polytope::LinearPrograms factor_programs() const;

    /// A random set (CORA's generateRandom): dimension (default that of center, else 1..10),
    /// center, nr_generators (default 2 n) and nr_constraints (default random); a random point of
    /// the box satisfies the constraints.
    static ConZonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                       const std::optional<Tensor> &center = std::nullopt,
                                       std::optional<int64_t> nr_generators = std::nullopt,
                                       std::optional<int64_t> nr_constraints = std::nullopt);

    /// The intersection with a constrained zonotope, a zonotope or a box (CORA's and_): exact; the
    /// factors of both stay and one equality per dimension makes the points agree. Without zero
    /// rows and generators (compact).
    ConZonotope intersect(const ConZonotope &S) const;

    /// The intersection with a zonotope.
    ConZonotope intersect(const Zonotope &Z) const;

    /// The intersection with a box.
    ConZonotope intersect(const Interval &I) const;
    /// With a polytope (CORA's polytope/and_): exact; its equalities become constraints, and every
    /// inequality the set breaks a constraint with a new factor. Not a batch.
    ConZonotope intersect(const Polytope &P) const;

    /// The intersection with the strips |C x - y| <= phi, exact for a gain L (n, k) that is given
    /// or chosen by the method ("normGen" by default, "alamo-FRad", "bravo", "wang-FRad").
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const std::string &method = "normGen") const;

    /// The intersection with the strip around y (CORA's intersectStrip), for the observer matrices.
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const Tensor &lambda) const;

    /// The same with the matrices of a StripObserver.
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const StripObserver &aux) const;

    /// The box of the weak-duality bounds along +e_i and -e_i, each at the multipliers w (see
    /// CertWeights) in the directed order of CORALean's `ConZonotope.intervalCertWith`: outer
    /// for every w. Pure float arithmetic, the bits of CORALean's box at the same multipliers.
    Interval interval_cert(const Certificate &w) const;

    /// The same at the dual solutions of the linear programs of CORA's interval (CORA.cpp's
    /// solver proposes, the bound checks): outer whatever the solver says, the empty box if a
    /// program has no solution. Not a batch.
    Interval interval_cert() const;

    /// A box that holds the set and keeps the constraints, from `passes` Fourier-Motzkin passes
    /// (Koller et al., ICLR 2026) from the unit box on the factors; pure float arithmetic, the
    /// bits of CORALean's intervalTight. Never tighter than interval (a program per bound).
    Interval interval_tight(int passes) const;

    /// Always true: the generators are bounded by the unit box.
    bool is_bounded() const;

    /// Whether the set has a nonempty interior: the generators, restricted to the directions the
    /// constraints and the box leave free, span the space (up to tol). The second form also gives
    /// a basis of the span.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the set lies in a lower-dimensional subspace, and a basis of the span if so.
    std::pair<bool, Tensor> is_full_dim_subspace(Tol tol = std::nullopt) const;

    /// Whether the set and a constrained zonotope, a zonotope, a box or points (..., n) intersect:
    /// method "exact" (a linear program) or "approx" (the boxes overlap). Not a batch.
    bool is_intersecting(const ConZonotope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects the zonotope Z, by the method.
    bool is_intersecting(const Zonotope &Z, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects the box I, by the method.
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects the point p, by the method.
    bool is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set equals a constrained zonotope, a zonotope or a box (CORA's isequal): the
    /// same data up to the order of the factors, else the vertices of each lie in the other. Not
    /// a batch. tol default: the repository tolerance (CORA's own is 1e-12).
    bool isequal(const ConZonotope &S, Tol tol = std::nullopt) const;

    /// Whether the set equals the zonotope Z.
    bool isequal(const Zonotope &Z, Tol tol = std::nullopt) const;

    /// Whether the set equals the box I.
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;

    /// The set in N dimensions whose state dims[i] is state i (a permutation: new dimensions would
    /// be unbounded). CORA's lift_ projects onto dims, the inverse permutation
    /// (docs/cora-differences.md).
    ConZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * cz for a matrix M (..., m, n) (CORA's mtimes): exact; the center and generators map, the
    /// constraints stay.
    ConZonotope linear_map(const Tensor &M) const;

    /// The Minkowski difference {x | x + S in this set} (CORA's minkDiff) with a zonotope, a box
    /// or a point (n): method "exact" (default), "inner:vertices" or "inner:Vinod". Not a batch.
    using ContSet::mink_diff;

    /// The set shifted by -p for a point p, as the Minkowski difference.
    ConZonotope mink_diff(const Tensor &p) const;

    /// The origin {0} in n dimensions (no generators, no constraints), n >= 1.
    static ConZonotope origin(int64_t n);

    /// The Minkowski sum with a constrained zonotope, a zonotope, a box or a point v (..., n)
    /// (CORA's plus): exact; centers add, generators join, constraints on the block diagonal.
    ConZonotope plus(const ConZonotope &S) const;

    /// The sum with a zonotope, as a constrained zonotope.
    ConZonotope plus(const Zonotope &Z) const;

    /// The sum with a box, as a constrained zonotope.
    ConZonotope plus(const Interval &I) const;

    /// The set shifted by the point v.
    ConZonotope plus(const Tensor &v) const;

    /// An enclosure of {(x' Q_i x)_i | x in cz}: Q[i] are the (n, n) matrices of the outputs. The
    /// linear terms keep the constraints, the squares and the mixed terms are new free factors; a
    /// constrained set is rescaled first ("iter").
    ConZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// An enclosure of {(x1' Q_i x2)_i | x1 in cz, x2 in cz2}.
    ConZonotope quad_map(const ConZonotope &cz2, const std::vector<Tensor> &Q) const;

    using ContSet::rand_point;

    /// N random points as rows (N, n): type "standard" is a random convex combination of the
    /// candidate vertices (the set's zonotope formula without constraints), "extreme" the support
    /// point in a random direction. Not a batch with constraints.
    Tensor rand_point(int64_t N, Rng &rng, const std::string &type) const;

    /// A set that encloses this one with at most about order * n generators (CORA's reduce with
    /// "girard") by Girard's rule on the lifted zonotope [G; A]. Not a batch.
    ConZonotope reduce(int order = 1, const std::string &method = "girard") const;

    /// Whether the set is also a set of the CORA type ("origin", "point", "interval", "zonotope",
    /// "emptySet", ...); the converted set is not returned. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The same set with every factor scaled to the range it takes (CORA's rescale): method
    /// "exact" (a linear program per bound) or "iter" (interval arithmetic). Not a batch.
    ConZonotope rescale(const std::string &method = "exact") const;

    /// The two halves of the set cut at the center of coordinate N (0-based) of its box (CORA's
    /// split(cZ, N)): the intersections with the halves of the box; and the list for every
    /// coordinate (split(cZ)). They cover the set. Not a batch.
    std::pair<ConZonotope, ConZonotope> split(int64_t N) const;

    /// The two constrained zonotopes that halve it along the factor of largest length.
    std::vector<std::pair<ConZonotope, ConZonotope>> split() const;

    /// The least and the largest value of d'x over the set for a direction d (n) (CORA's
    /// supportFunc_ with 'range'): two linear programs over the factors, with or without
    /// constraints; the empty box if the set is empty. Not a batch.
    Interval support_function_range(const Tensor &d) const;

    /// A constrained zonotope without constraints that encloses the union with the sets (CORA's
    /// or, "linprog"): the iterative union, rescaled by a linear program. Not a batch.
    ConZonotope unite(const std::vector<ConZonotope> &others, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a constrained zonotope, enclosed by one, by the method.
    ConZonotope unite(const ConZonotope &S, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a zonotope, enclosed by a constrained zonotope, by the method.
    ConZonotope unite(const Zonotope &Z, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a box, enclosed by a constrained zonotope, by the method.
    ConZonotope unite(const Interval &I, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a point, enclosed by a constrained zonotope, by the method.
    ConZonotope unite(const Tensor &p, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override { return c_.shape().back(); }
    Tensor center_impl() const override;
    Tensor support_function_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t N, Rng &rng) const override;
    Tensor rand_point_impl(int64_t N, Rng &rng, const std::string &type) const;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    std::vector<Outline> vertices_impl() const override;
    std::vector<std::vector<Point3>> vertices_3d_impl() const override;
    std::string display_impl() const override;

    // The generic operations of ContSet, which a constrained zonotope answers by its own.
    Set translate_impl(const Tensor &v) const override;
    Set uminus_impl() const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set reduce_impl(int order) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set mink_diff_impl(const ContSet &S2, const std::optional<std::string> &method) const override;
    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The factor polytope of the checked data c, G, A, b.
    static Polytope factor_polytope_of(const Tensor &c, const Tensor &G, Tensor A, Tensor b);
};


// Operators ---------------------------------------------------------------------------------------

// Operators, as CORA writes them: M * cz maps, s * cz scales, cz + S sums, a point v translates.
ConZonotope operator+(const Zonotope &Z, const ConZonotope &cz);

/// The sum of a box and a constrained zonotope.
ConZonotope operator+(const Interval &I, const ConZonotope &cz);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
