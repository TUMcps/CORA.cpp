// capsule - the class of capsules
//
//           C = {c + t g + r b | |t| <= 1, |b|_2 <= 1}
//
// A segment from c - g to c + g, thickened by a ball of radius r. Batch first: the center c and
// the generator g are (batch..., n), the radius r is (batch...) and nonnegative; r = 0 is a
// segment, g = 0 a ball. Points and directions are (..., n), N points (..., N, n), as for every
// set. Immutable: every operation returns a new set. The empty members are flagged in
// empty_mask(); empty(n) is such a set.
//
// Syntax:
//           Capsule C(c);
//           Capsule C(c, g);
//           Capsule C(c, g, r);
//           Capsule C(I);
//           Capsule C(Z);
//           Capsule C = Capsule::empty(n);
//           Capsule C = Capsule::origin(n);
//
// Inputs:
//           c - center (batch..., n)
//           g - generator (batch..., n); default 0
//           r - radius (batch...), nonnegative, or one number for every member; default 0
//           I - an interval of dimension n, not empty
//           Z - a zonotope of dimension n, not a batch
//           n - the dimension
//
// Outputs:
//           C - the capsule with center c, generator g and radius r; the one that contains I or Z;
//             the empty capsule; the capsule {0}
//
// Operators:
//           M * C (linear_map)
//
// See also: cora/sets/cont_set/cont_set.h, cora/sets/zonotope/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@capsule/capsule.m
// CORA: contSet/@capsule/dim.m
// CORA: contSet/@capsule/isnan.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_mask.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora {
class Rng;
} // namespace cora

namespace cora::sets {

class ConPolyZono;
class PolyZonotope;
class Ellipsoid;
class Polytope;
class SpectraShadow;

/// The capsule {c + t g + r b | |t| <= 1, |b|_2 <= 1}: a segment thickened by a ball.
class Capsule : public ContSet {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor c_; ///< the center (batch..., n)
    Tensor g_; ///< the generator: the segment runs from c - g to c + g (batch..., n)
    Tensor r_; ///< the radius around the segment (batch...), nonnegative

  public:
    /// The class id of Capsule.
    static constexpr ClassId kClassId = ClassId::capsule;


    // Construction --------------------------------------------------------------------------------

    /// The capsule of the center c (..., n), the generator g (..., n; default 0) and the radius r
    /// (...) >= 0 (default 0; a number is the radius of every member).
    explicit Capsule(const Tensor &c);

    /// The capsule of the center c and the generator g with radius 0.
    Capsule(const Tensor &c, const Tensor &g);

    /// The capsule of the center c, the generator g and the radius r (per batch member).
    Capsule(const Tensor &c, const Tensor &g, Tensor r);

    /// The capsule of the center c, the generator g and one radius r.
    Capsule(const Tensor &c, const Tensor &g, double r);


    // Basic ---------------------------------------------------------------------------------------

    /// The stored center c (..., n), generator g (..., n) and radius r (...); the data of an empty
    /// member is not read.
    const Tensor &c() const noexcept { return c_; }

    /// The generator g (..., n) of the segment.
    const Tensor &generator() const noexcept { return g_; }

    /// The radius r (...) of the ball.
    const Tensor &r() const noexcept { return r_; }


    // Conversions ---------------------------------------------------------------------------------

    /// The capsule that holds an interval: the segment runs along a widest edge through the center
    /// and the ball covers the half-widths of the other edges.
    explicit Capsule(const Interval &I);

    /// The capsule that holds a zonotope: the interval enclosure of the zonotope in the basis of
    /// the left singular vectors of [-G, G], as a capsule, rotated back. Not a batch.
    explicit Capsule(const Zonotope &Z);

    /// The same set as a constrained polynomial zonotope: the segment plus the ball. Not a batch.
    ConPolyZono con_poly_zono() const;

    /// The ball of a capsule without a generator, by any method; else the ellipsoid of least volume
    /// around the balls at its ends ("outer"), the one stretched along the generator inside it
    /// ("inner"), or Error::no_exact_alg ("exact"). Not a batch.
    Ellipsoid ellipsoid(const std::string &method = "exact") const;

    /// A polynomial zonotope that contains the capsule: that of its interval enclosure.
    PolyZonotope poly_zonotope() const;

    /// The polytope of the capsule: exact for a segment or a point, in one dimension, else method
    /// "outer" encloses it by the interval enclosure in the basis of the generator ("exact":
    /// Error::no_exact_alg, "inner": Error::not_supported).
    Polytope polytope(const std::string &method = "exact") const;

    /// The same set as a spectrahedral shadow. Not a batch.
    SpectraShadow spectra_shadow() const;

    /// A zonotope that contains the capsule: the segment plus the interval enclosure of the ball,
    /// with n axis generators (docs/cora-differences.md has the tighter enclosure by 5 n - 1).
    Zonotope zonotope() const;


    // Operations ----------------------------------------------------------------------------------

    /// The radius of a ball around the center that holds the capsule: |g| + r, (...).
    Tensor ball_radius() const;

    /// Whether the capsule contains the points p (..., N, n), a capsule, a zonotope or an interval,
    /// up to tol in the distance to the axis; the points answer a mask, one flag per point (a point
    /// (n) a flag per member); a set, for a batch, every member.
    Mask contains(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether the capsule contains each point p, by the method.
    Mask contains(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(p, tol);
    }

    /// Whether the capsule contains the capsule S.
    bool contains(const Capsule &S, Tol tol = std::nullopt) const;

    /// Whether the capsule contains the capsule S, by the method.
    bool contains(const Capsule &S, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(S, tol);
    }

    /// Whether the capsule contains the zonotope Z.
    bool contains(const Zonotope &Z, Tol tol = std::nullopt) const;

    /// Whether the capsule contains the zonotope Z, by the method.
    bool contains(const Zonotope &Z, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(Z, tol);
    }

    /// Whether the capsule contains the interval I.
    bool contains(const Interval &I, Tol tol = std::nullopt) const;

    /// Whether the capsule contains the interval I, by the method.
    bool contains(const Interval &I, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return contains(I, tol);
    }

    /// A capsule that contains this one and S: the axis runs between the two centers, and the
    /// radius is the larger of |g| + r. The hull with an empty capsule is the other one.
    Capsule convex_hull(const Capsule &S) const;

    /// The empty capsule of n >= 0 dimensions: flagged in empty_mask(), with the center and
    /// generator 0 (n) and the radius 0.
    static Capsule empty(int64_t n);

    /// Whether the capsule is empty (flagged in empty_mask()); for a batch, whether every member
    /// is.
    bool is_empty() const;

    /// A capsule that contains this one and S: the convex hull.
    Capsule enclose(const Capsule &S) const;

    /// The capsule that encloses this one and its image M * C + Cplus. Not supported yet:
    /// Error::not_supported.
    Capsule enclose(const Tensor &M, const Capsule &Cplus) const;

    /// A capsule that contains the points (..., N, n): the mean as center, the generator to the
    /// farthest point, the largest distance from the segment as radius.
    static Capsule enclose_points(const Tensor &rows);

    /// A random capsule: dimension (default that of center, else uniform in 1..10), center
    /// (default 5 N(0, 1)), radius (default U[0, 5]); the generator is U[0, 1]^n.
    static Capsule generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                                   const std::optional<Tensor> &center = std::nullopt,
                                   std::optional<double> radius = std::nullopt);

    /// Whether the capsule meets the points p (a mask, as contains) or a capsule: the least
    /// distance of the two axes is at most the sum of the radii, up to tol. Exact.
    Mask is_intersecting(const Tensor &p, Tol tol = std::nullopt) const;

    /// Whether the capsule intersects each point p, by the method.
    Mask is_intersecting(const Tensor &p, const std::string &method, Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(p, tol);
    }

    /// Whether the capsule intersects the capsule S.
    bool is_intersecting(const Capsule &S, Tol tol = std::nullopt) const;

    /// Whether the capsule intersects the capsule S, by the method.
    bool is_intersecting(const Capsule &S, const std::string &method,
                         Tol tol = std::nullopt) const {
        detail::check_predicate_method(method);
        return is_intersecting(S, tol);
    }

    /// Whether the capsule equals S: the centers, generators and radii agree as within_tol, or
    /// both are empty; a different dimension is false. For a batch, whether every member does.
    /// tol default: the repository tolerance.
    bool isequal(const Capsule &S, Tol tol = std::nullopt) const;

    /// Always false: a capsule holds only numbers.
    bool isnan() const;

    /// The capsule with its coordinates permuted: coordinate i of this one becomes coordinate
    /// dims[i], N = dim() and dims a permutation (a capsule is bounded, so new dimensions cannot
    /// be added).
    Capsule lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// M * C for a matrix M (..., m, n): center and generator map by M, the radius scales by the
    /// Frobenius norm of M, an upper bound of its operator norm.
    Capsule linear_map(const Tensor &M) const;

    /// The capsule that is the origin of R^n, n >= 1.
    static Capsule origin(int64_t n);

    /// Minkowski sum with a capsule, enclosed: centers add, the longer generator stays, the shorter
    /// one's length joins the radius; a vector shifts the center, an interval or zonotope shifts it
    /// by its interval enclosure's center, the radius by the 2-norm of the enclosure's half-widths.
    Capsule plus(const Capsule &S) const;

    /// The capsule shifted by the point v.
    Capsule plus(const Tensor &v) const;

    /// The sum with an interval, as a capsule.
    Capsule plus(const Interval &I) const;

    /// The sum with a zonotope, as a capsule.
    Capsule plus(const Zonotope &Z) const;

    using ContSet::rand_point;

    /// num_samples random points (..., num_samples, n): type "standard" (default of rand_point)
    /// draws a point of the axis plus a point of the ball; "extreme" the point of the boundary in a
    /// random direction.
    Tensor rand_point(int64_t num_samples, const std::string &type, Rng &rng) const;
    /// The same from a fresh Rng(kSeed).
    Tensor rand_point(int64_t num_samples, const std::string &type) const;

    /// Whether the capsule is a set of the class `type`, for the types it answers without a
    /// conversion, up to tol. Not a batch.
    bool representsa(const std::string &type, Tol tol = std::nullopt) const;

    /// The capsules of one shape as one batch along a new first axis, each member empty where its
    /// capsule is.
    static Capsule stack(const std::vector<Capsule> &Cs);

    /// The volume (...): the ball of radius r plus the cylinder of length 2 |g| and radius r
    /// over the (n-1)-ball; 0 for the empty capsule.
    Tensor volume() const;

  protected:
    // Implementation of ContSet -------------------------------------------------------------------

    int64_t dim_impl() const override { return c_.shape().back(); }
    Tensor center_impl() const override;
    Set reduce_impl(int order) const override;
    Set translate_impl(const Tensor &v) const override;
    Tensor support_function_impl(const Tensor &d) const override;
    SupportVector support_vector_impl(const Tensor &d) const override;
    Interval interval_impl() const override;
    // the random points and the projection
    Tensor rand_point_impl(int64_t num_samples, Rng &rng) const override;
    Tensor rand_point_type_impl(int64_t num_samples, const std::string &type,
                                Rng &rng) const override {
        return rand_point(num_samples, type, rng);
    }
    Set project_impl(const std::vector<int64_t> &dims) const override;
    Tensor vertices_impl() const override;
    bool representsa_impl(const std::string &type, Tol tol) const override {
        return representsa(type, tol);
    }
    Tensor volume_impl(const std::string &, int) const override { return volume(); }
    Record record_impl() const override;
    Mask contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const override;

    bool is_bounded_impl() const override;
    bool is_full_dim_impl(Tol tol) const override;
    Set linear_map_impl(const Tensor &M) const override;
    Set lift_impl(int64_t N, const std::vector<int64_t> &proj) const override;
    Set enclose_impl(const ContSet &S2) const override;

  private:
    // Private -------------------------------------------------------------------------------------

    /// The parts as they are, without the checks of the constructor.
    struct Unchecked {};

    /// The capsule of the columns c and g (..., n, 1) and radius r (..., 1, 1), stored as the
    /// vectors (..., n) and the radius (...), with the empty members `empty`.
    Capsule(Unchecked, const Tensor &c, const Tensor &g, const Tensor &r, EmptyMask empty = {});

    /// The center and the generator as columns (..., n, 1) and the radius as (..., 1, 1),
    /// on which the algorithms run.
    Tensor cc() const { return c_.expand_dims(-1); }
    Tensor gc() const { return g_.expand_dims(-1); }
    Tensor rc() const { return r_.expand_dims(-1).expand_dims(-1); }
    Tensor rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const;
};

// C + S sums, and a point v translates; C - v translates by -v.

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
