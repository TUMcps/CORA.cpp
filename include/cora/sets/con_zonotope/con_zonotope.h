// con_zonotope - the class of constrained zonotopes
//
//           cz = {c + G x | |x|_inf <= 1, A x = b}
//
// Batch first: the center c is (batch..., n), the generators G (batch..., m, n), one per row, and
// the factor polytope A x = b has A (batch..., p, m) and b (batch..., p); it is built by the row
// operations of Polytope (lift, stack_rows, ...). p = 0 is a zonotope. Points are (..., n), N
// points (..., N, n). Immutable. center() is a point inside the set, c() the stored offset. The set
// is empty if the constraints have no solution in the unit box [-1, 1]^m of the factors.
//
// Syntax:
//           ConZonotope cz(c, G);
//           ConZonotope cz(c, G, A, b);
//           ConZonotope cz(c, G, F);
//           ConZonotope cz(Z);
//           ConZonotope cz(I);
//           ConZonotope cz(P);
//           ConZonotope cz(bundle);
//           ConZonotope cz = ConZonotope::empty(n);
//           ConZonotope cz = ConZonotope::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           G - generators (batch..., m, n), one per row
//           A - constraint matrix (batch..., p, m)
//           b - constraint offset (batch..., p)
//           F - factor polytope {x | A x = b}, equalities only, of the batch shape of c
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           P - a bounded polytope of dimension n; with a method: conversions.cpp
//           bundle - a zonotope bundle of dimension n
//           n - the dimension
//
// Outputs:
//           cz - the constrained zonotope with center c, generators G and constraints A x = b (none
//             without A and b); of Z or I (without constraints); the one of P or
//             bundle; the empty set; the set {0}
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@conZonotope/dim.m
// CORA: contSet/@conZonotope/generators.m
// CORALean: ContSet/ConZonotope/Float/Operations/IntersectHPolytope.lean
// CORALean: ContSet/Conversion/Float/Operations/ConZonotope_to_IntervalCert.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class ConPolyZono;
class PolyZonotope;
class SpectraShadow;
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

    /// c + G x with A x = b and C x <= d on the factors x in [-1, 1], a single set: c (n), G (h,
    /// n) one generator per row, A (p, h), b (p), C (q, h), d (q). What a polytope cuts from a set,
    /// without slack factors.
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

        /// An interval that holds the set, from `passes` Fourier-Motzkin passes on the rows (see
        /// ConZonotope::interval_tight); empty if a pass proves the rows infeasible.
        Interval interval_tight(int passes) const;

        /// The multipliers of the linear programs of every coordinate (see CertWeights), zero
        /// where a program has none; none if the set is proved empty (a Farkas certificate).
        std::optional<Certificate> certificate() const;

        /// The interval of the weak-duality bounds at the multipliers (see
        /// ConZonotope::interval_cert); the second form takes them from the linear programs, empty
        /// if the set is proved empty.
        Interval interval_cert(const Certificate &w) const;

        /// The interval enclosure of the set from its certificates.
        Interval interval_cert() const;

        /// The coordinatewise cut of interval_cert() and interval_tight(passes); empty if either
        /// is or the cut is.
        Interval interval_cert_tight(int passes) const;
    };

    /// The matrices E, F, A, C of an observer, for the gain "wang-FRad" of intersect_strip.
    using StripObserver = Zonotope::StripObserver;

    /// The options of approximate_bounds.
    struct BoundsOptions {
        std::string method = "fourier-motzkin"; ///< or "exact" (linear programs), or "dual-iter"
        int max_iter = 4;                       ///< passes of the Fourier-Motzkin tightening
        bool batch_union = true;                ///< the union constraints become batch members
        std::string order = "cora"; ///< order of the sums: "cora", or "coralean" (bit-exact)
        int dual_max_iter = 0;      ///< steps of "dual-iter" on the multipliers
        double dual_step_size = 1;  ///< the largest step size of "dual-iter"
    };

    /// The bounds of a batch of constrained zonotopes: the interval (l, u) (..., n) and the bounds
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

    /// The set c + G x of the factors x in the unit box and in the polytope F = {x | A x = b}:
    /// equalities only, of the batch shape of c.
    ConZonotope(Tensor c, Tensor G, Polytope F);

    /// The constrained zonotope of tensors of the shape (elem...), such as images (3, H, W): c
    /// (batch..., elem...), G (batch..., m, elem...), constraints A x = b on the factors. It is the
    /// set of the vectors of their entries and remembers the shape (ContSet::tensor_shape).
    static ConZonotope tensor(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b,
                              const Shape &shape);

    /// The same without constraints.
    static ConZonotope tensor(const Tensor &c, const Tensor &G, const Shape &shape);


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

    /// The constrained zonotope of a zonotope: its center and generators, no constraints.
    explicit ConZonotope(const Zonotope &Z);

    /// The set of S.zonotope(), which holds the spectrahedral shadow.
    explicit ConZonotope(const SpectraShadow &S);

    /// The constrained zonotope of a polytope: method "exact:supportFunc" or "exact:vertices".
    explicit ConZonotope(const Polytope &P, const std::string &method = "exact:supportFunc",
                         const std::optional<Interval> &box = std::nullopt);

    /// The constrained zonotope that holds a zonotope bundle.
    explicit ConZonotope(const ZonoBundle &bundle);

    /// The constrained zonotope of an interval.
    explicit ConZonotope(const Interval &I);

    /// The set as a constrained polynomial zonotope: the generators are dependent with the identity
    /// as exponents, and the rows A x = b stand on the monomials of degree 1. Not a batch.
    ConPolyZono con_poly_zono() const;

    /// The same set as a polynomial zonotope: Polytope::poly_zonotope of polytope(). Not a batch.
    PolyZonotope poly_zonotope() const;

    /// The same set in halfspace form: the facets of the zonotope [c; -b],
    /// [G; A], cut at 0 in the last coordinates. Not a batch.
    Polytope polytope() const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// The same set as a bundle of zonotopes: the factors solved from the
    /// constraints are bounded by the slabs of the unit box, one zonotope per factor.
    /// Not a batch.
    ZonoBundle zono_bundle() const;

    /// A zonotope that contains the set: method "nullSpace" (default) takes the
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

    /// The Cartesian product with a constrained zonotope, a zonotope, an interval or a point (n2):
    /// exact; centers stack, generators and constraints sit on the block diagonal.
    ConZonotope cart_prod(const ConZonotope &S) const;

    /// The Cartesian product with a zonotope.
    ConZonotope cart_prod(const Zonotope &Z) const;

    /// The Cartesian product with an interval.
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

    /// The points of this set whose image under M (n2, n) is in cz2: exact.
    ConZonotope con_intersect(const ConZonotope &cz2, const Tensor &M) const;

    /// Whether the set contains each point of p (..., N, n), or the one point (n), up to tol in the
    /// norm of the set (a linear program per point): a mask (..., N). Not a batch.
    Mask contains(const Tensor &p, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains the zonotope S, by the method.
    bool contains(const Zonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains the interval I, by the method.
    bool contains(const Interval &I, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains the constrained zonotope S, by the method: "exact" tests its
    /// vertices, "approx" is a sufficient linear program (polynomial).
    bool contains(const ConZonotope &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// Whether the set contains a set of another class: a polytope or a zonotope bundle by its
    /// vertices, an ellipsoid or a capsule by "exact:polymax"; "approx" encloses any set.
    bool contains(const ContSet &S, const std::string &method = "exact",
                  Tol tol = std::nullopt) const;

    /// The same with the random numbers of "sampling": max_eval samples (default 200); only a
    /// false is certain.
    bool contains(const ConZonotope &S, const std::string &method, Rng &rng,
                  std::optional<int64_t> max_eval = std::nullopt, Tol tol = std::nullopt) const;

    /// The convex hull with a constrained zonotope, a zonotope, an interval or a point (n):
    /// exact. method "exact" and "exact:Raghuraman" (default) or "exact:Kochdumper".
    ConZonotope convex_hull(const ConZonotope &S,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with a zonotope, by the method.
    ConZonotope convex_hull(const Zonotope &Z,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with an interval, by the method.
    ConZonotope convex_hull(const Interval &I,
                            const std::string &method = "exact:Raghuraman") const;

    /// The convex hull with a point, by the method.
    ConZonotope convex_hull(const Tensor &p, const std::string &method = "exact:Raghuraman") const;

    /// The convex hull of this set and the others at once.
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
    /// factors (widened by the rounding of carrying it), an equality is two rows. No new
    /// factor and no linear program per row (the intersection of a polytope adds both).
    Cut cut(const Polytope &P) const;

    /// The empty set of n dimensions: no generators and the constraint
    /// 0 = 1, so that every operation on it stays an enclosure (docs/cora-differences.md
    /// has the difference to a center without columns).
    static ConZonotope empty(int64_t n);

    /// A constrained zonotope that encloses this one and cz2; cz2 must carry the
    /// constraints of this set (it is a linear image of it), else Error::special_error. With
    /// (M, S) the second set is M * this + S for a constrained zonotope S, or + t for a point t.
    ConZonotope enclose(const ConZonotope &cz2) const;

    /// The set that encloses this one and its image M S + the set S.
    ConZonotope enclose(const Tensor &M, const ConZonotope &S) const;

    /// The set that encloses this one and its image M S + t for a point t.
    ConZonotope enclose(const Tensor &M, const Tensor &t) const;

    /// The linear programs over the factors: the factor polytope in the unit box. Not a batch.
    Polytope::LinearPrograms factor_programs() const;

    /// A random set: dimension (default that of center, else 1..10),
    /// center, nr_generators (default 2 n) and nr_constraints (default random); a random point of
    /// the unit box of the factors satisfies the constraints.
    static ConZonotope generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                       const std::optional<Tensor> &center = std::nullopt,
                                       std::optional<int64_t> nr_generators = std::nullopt,
                                       std::optional<int64_t> nr_constraints = std::nullopt);

    /// The intersection with a constrained zonotope, a zonotope or an interval: exact; the
    /// factors of both stay and one equality per dimension makes the points agree. Without zero
    /// rows and generators (compact).
    ConZonotope intersect(const ConZonotope &S) const;

    /// The intersection with a zonotope.
    ConZonotope intersect(const Zonotope &Z) const;

    /// The intersection with an interval.
    ConZonotope intersect(const Interval &I) const;
    /// With a polytope: exact; its equalities become constraints, and every
    /// inequality the set breaks a constraint with a new factor. Not a batch.
    ConZonotope intersect(const Polytope &P) const;

    /// The intersection with the strips |C x - y| <= phi, exact for a gain L (n, k) that is given
    /// or chosen by the method ("normGen" by default, "alamo-FRad", "bravo", "wang-FRad").
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const std::string &method = "normGen") const;

    /// The intersection with the strip around y, for the observer matrices.
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const Tensor &lambda) const;

    /// The same with the matrices of a StripObserver.
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const StripObserver &aux) const;

    /// The interval of the weak-duality bounds along +e_i and -e_i, each at the multipliers w (see
    /// CertWeights) in a fixed directed order: outer for every w. Pure float
    /// arithmetic, bit-exact with the formalized interval at the same multipliers.
    Interval interval_cert(const Certificate &w) const;

    /// The same at the dual solutions of the linear programs of interval (the solver
    /// proposes, the bound checks): outer whatever the solver says, the empty interval if the set
    /// is proved empty (a Farkas certificate; unchecked, the solver's verdict). Not a batch.
    Interval interval_cert() const;

    /// An interval that holds the set and keeps the constraints, from `passes` Fourier-Motzkin
    /// passes (Koller et al., ICLR 2026) from the unit box on the factors; pure float arithmetic,
    /// the bits of the formalized interval. Never tighter than interval (a program per bound).
    Interval interval_tight(int passes) const;

    /// Always true: the generators are bounded by the unit box.
    bool is_bounded() const;

    /// Whether the set has a nonempty interior: the generators, restricted to the directions the
    /// constraints and the unit box leave free, span the space (up to tol). The second form also
    /// gives a basis of the span.
    bool is_full_dim(Tol tol = std::nullopt) const;

    /// Whether the set lies in a lower-dimensional subspace, and a basis of the span if so.
    std::pair<bool, Tensor> is_full_dim_subspace(Tol tol = std::nullopt) const;

    /// Whether the set and a constrained zonotope, a zonotope, an interval or points (..., n)
    /// intersect: method "exact" (a linear program) or "approx" (the interval enclosures
    /// overlap). Not a batch.
    bool is_intersecting(const ConZonotope &S, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects the zonotope Z, by the method.
    bool is_intersecting(const Zonotope &Z, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects the interval I, by the method.
    bool is_intersecting(const Interval &I, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set intersects each point p (..., n), by the method: a flag per point.
    Mask is_intersecting(const Tensor &p, const std::string &method = "exact",
                         Tol tol = std::nullopt) const;

    /// Whether the set equals a constrained zonotope, a zonotope or an interval: the
    /// same data up to the order of the factors, else the vertices of each lie in the other. Not
    /// a batch. tol default: the repository tolerance.
    bool isequal(const ConZonotope &S, Tol tol = std::nullopt) const;

    /// Whether the set equals the zonotope Z.
    bool isequal(const Zonotope &Z, Tol tol = std::nullopt) const;

    /// Whether the set equals the interval I.
    bool isequal(const Interval &I, Tol tol = std::nullopt) const;

    /// The set in N dimensions whose state dims[i] is state i (a permutation: new dimensions would
    /// be unbounded); docs/cora-differences.md has the difference to the projection onto dims.
    ConZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * cz for a matrix M (..., m, n): exact; the center and generators map, the
    /// constraints stay.
    ConZonotope linear_map(const Tensor &M) const;

    /// The products X M of the elements X with a matrix M (..., n, m): M' x for vectors, NumPy's
    /// matmul on the last axis for tensors.
    ConZonotope matmul_right(const Tensor &M) const;

    /// [M] * cz for an interval matrix ((k, n) bounds): an enclosure, the center of [M] times the
    /// set plus the radius times the largest |x| of the generators as a box; the constraints stay.
    ConZonotope linear_map(const Interval &M) const;

    /// The Minkowski difference {x | x + S in this set} with a zonotope, an interval
    /// or a point (n): method "exact" (default), "inner:vertices" or "inner:Vinod". Not a batch.
    using ContSet::mink_diff;

    /// The set shifted by -p for a point p, as the Minkowski difference.
    ConZonotope mink_diff(const Tensor &p) const;

    /// The origin {0} in n dimensions (no generators, no constraints), n >= 1.
    static ConZonotope origin(int64_t n);

    /// The Minkowski sum with a constrained zonotope, a zonotope, an interval or a point v (...,
    /// n): exact; centers add, generators join, constraints on the block diagonal.
    ConZonotope plus(const ConZonotope &S) const;

    /// The sum with a zonotope, as a constrained zonotope.
    ConZonotope plus(const Zonotope &Z) const;

    /// The sum with an interval, as a constrained zonotope.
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

    /// num_samples random points (num_samples, n): "standard" (a convex combination of candidate
    /// vertices; of the generators without constraints), "extreme" (a support point) or a walk
    /// "uniform[:hitAndRun|:billiardWalk|:ballWalk]". Not a batch with constraints.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// A set that encloses this one with at most about order * n generators, by the method of that
    /// name (Zonotope::reduce, default "girard") on the lifted zonotope [G; A]; for "adaptive"
    /// order is the share diag_percent. Not a batch but with "girard".
    ConZonotope reduce(double order = 1, const std::string &method = "girard") const;

    /// A set with fewer constraints that contains this one: the redundant ones removed and, with
    /// nr_con, further ones until nr_con are left; see reduce_constraints.cpp.
    ConZonotope reduce_constraints(std::optional<int64_t> nr_con = std::nullopt) const;

    /// Whether the set is also a set of the CORA type ("origin", "point", "interval", "zonotope",
    /// "emptySet", ...); the converted set is not returned. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The same set with every factor scaled to the range it takes: method
    /// "exact" (a linear program per bound) or "iter" (interval arithmetic). Not a batch.
    ConZonotope rescale(const std::string &method = "exact") const;

    /// The two halves of the set cut at the center of coordinate N (0-based) of its interval
    /// enclosure: the intersections with the halves of that enclosure; and the list for every
    /// coordinate (split(cZ)). They cover the set. Not a batch.
    std::pair<ConZonotope, ConZonotope> split(int64_t N) const;

    /// The two constrained zonotopes that halve it along the factor of largest length.
    std::vector<std::pair<ConZonotope, ConZonotope>> split() const;

    /// The least and the largest value of d'x over the set for a direction d (n): two linear
    /// programs over the factors, with or without constraints; the empty interval if the set is
    /// empty. Not a batch.
    Interval support_function_range(const Tensor &d) const;

    /// A constrained zonotope without constraints that encloses the union with the sets (method
    /// "linprog"): the iterative union, rescaled by a linear program. Not a batch.
    ConZonotope unite(const std::vector<ConZonotope> &others, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a constrained zonotope, enclosed by one, by the method.
    ConZonotope unite(const ConZonotope &S, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with a zonotope, enclosed by a constrained zonotope, by the method.
    ConZonotope unite(const Zonotope &Z, const std::string &method = "linprog",
                      std::optional<int> order = std::nullopt) const;

    /// The union with an interval, enclosed by a constrained zonotope, by the method.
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
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Tensor rand_point_all_impl() const override { return vertices_impl(); }
    Tensor rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const;
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    // The generic operations of ContSet, which a constrained zonotope answers by its own.
    Set translate_impl(const Tensor &v) const override;
    Set uminus_impl() const override;
    Set times_impl(const Tensor &factor) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set vectors_impl() const override;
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

// Operators: M * cz maps, s * cz scales, cz + S sums, a point v translates.
ConZonotope operator+(const Zonotope &Z, const ConZonotope &cz);

/// The sum of an interval and a constrained zonotope.
ConZonotope operator+(const Interval &I, const ConZonotope &cz);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
