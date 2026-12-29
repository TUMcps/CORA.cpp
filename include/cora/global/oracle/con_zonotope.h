// con_zonotope - lean::ConZonotope, a constrained zonotope of exact values, computed by CORALean
//
// Syntax:
//           lean::ConZonotope cz(cora_cz);
//           lean::ConZonotope r = cz.intersect(cz2);
//           r.gather();
//
// Parts:
//           the oracle's set is {c + G x + E | |x + E_x|_inf <= 1, Ae x = be + be_error} with
//           the error intervals of the sound float operations; at dtype nearest they are empty
//           (nominal()), else interval() is the interval the oracle proves to enclose the set
//
// Crossing:
//           gather() returns the nominal part as a cora::sets::ConZonotope, exactly or throws
//
// See also: lean/zonotope.h, lean/request.h, cora/sets/con_zonotope/con_zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

class Polytope;

/// A constrained zonotope of exact values, computed by CORALean.
class ConZonotope {
  public:
    /// An exact constrained zonotope (empty error intervals) in the current dtype.
    ConZonotope(const cora::sets::ConZonotope &cz);

    /// An exact set from a cut: the rows C x <= d of the cut are the inequalities of the oracle's
    /// polytope on the factors, the equalities A x = b its equalities.
    ConZonotope(const cora::sets::ConZonotope::Cut &cut);

    /// The dtype of the values.
    const std::string &dtype() const noexcept { return dtype_; }


    // Crossing ------------------------------------------------------------------------------------

    /// The nominal part c, G and the equalities (Ae, be) as the oracle returns them; throws if a
    /// value is not a double. The inequality rows and the error intervals are not looked at.
    cora::sets::ConZonotope nominal() const;

    /// The inequality rows A x <= b of the oracle's set, as a pair (A, b): none for an input.
    std::pair<cora::Tensor, cora::Tensor> inequalities() const;

    /// nominal() when there are no inequality rows and every error interval is empty, else it
    /// throws.
    cora::sets::ConZonotope gather() const;

    /// Whether every error interval is empty and there are no inequality rows.
    bool exact() const;

    /// The facets of the lifted zonotope cut at 0 (`conZonotope.polytope`); p is the steps of the
    /// oracle's root.
    Polytope polytope(int p = 20) const;

    /// The interval the oracle proves to enclose the set (`conZonotope.interval`).
    Interval interval() const;

    /// The interval of c + G J with J the factor bounds after k Fourier-Motzkin passes on the
    /// constraint (`conZonotope.intervalTight`).
    Interval interval_tight(int64_t k) const;

    /// An interval from dual certificates and the multipliers it was made from
    /// (`conZonotope.intervalCert`).
    struct Cert {
        /// The interval enclosure of the set.
        Interval I;
        /// The certificate weights of the interval.
        cora::sets::ConZonotope::Certificate weights;
    };

    /// The interval at the multipliers w, bit for bit; the multipliers are the ones sent.
    Cert interval_cert(const cora::sets::ConZonotope::Certificate &w) const;

    /// The interval at the multipliers of the oracle's own exact simplex, which it returns.
    Cert interval_cert() const;


    // Set operations ---------------------------------------------------------------------------

    /// The intersection with another constrained zonotope.
    ConZonotope intersect(const ConZonotope &cz2) const;
    /// `conZonotope.intersectHPolytopeFactors`: a factor per inequality of P, none if empty.
    std::optional<ConZonotope> intersect_factors(const cora::sets::Polytope &P) const;

    /// The convex hull of the constrained zonotope and another one.
    ConZonotope convex_hull(const ConZonotope &cz2) const;

    /// The Cartesian product of the constrained zonotope and another one.
    ConZonotope cart_prod(const ConZonotope &cz2) const;

    /// The intersection with another constrained zonotope under the map R, as CORA's conIntersect.
    ConZonotope con_intersect(const ConZonotope &cz2, const Tensor &R) const;

    /// The enclosure of this set and M * this + cz2 (the oracle's `enclose`).
    ConZonotope enclose(const Tensor &M, const ConZonotope &cz2) const;

    /// The enclosure of this set and cz2, a linear image with its constraints on the common
    /// factors, as CORA.cpp's (`conZonotope.encloseShared`).
    ConZonotope enclose_shared(const ConZonotope &cz2) const;

    /// The zonotope-like strips |C x - y| <= phi at the gain Lambda.
    ConZonotope intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                const Tensor &Lambda) const;

    /// The cubic map T_ij x x x; method "zeros" of compact.
    ConZonotope cub_map(const std::vector<std::vector<Tensor>> &T) const;

    /// The constrained zonotope without redundancy.
    ConZonotope compact(const std::string &method = "zeros", double tol = 0) const;

    /// The empty constrained zonotope of n dimensions.
    static ConZonotope empty(int64_t n);

    /// The constrained zonotope that holds only the origin.
    static ConZonotope origin(int64_t n);

    /// The sum with a constrained zonotope and the image M * this.
    ConZonotope plus(const ConZonotope &cz2) const;

    /// The image under the matrix M, as CORA's mtimes.
    ConZonotope mtimes(const Tensor &M) const;

    /// The projection onto dims and the lift to N dimensions with state i at position dims[i].
    ConZonotope project(const std::vector<int64_t> &dims) const;

    /// The constrained zonotope lifted to N dimensions, its coordinates at the positions dims.
    ConZonotope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// Girard's reduction to the order, and the quadratic map with the matrices Q.
    ConZonotope reduce(int order) const;

    /// The image under the quadratic map with the matrices Q.
    ConZonotope quad_map(const std::vector<Tensor> &Q) const;

    /// CORA.cpp's quad_map of the stored factors (`conZonotope.quadMapTri`): a set with
    /// constraints is rescaled first (`rescale_iter`).
    ConZonotope quad_map_tri(const std::vector<Tensor> &Q) const;

    /// The cubic map with one generator per monomial (`conZonotope.cubMapMerged`).
    ConZonotope cub_map_merged(const std::vector<std::vector<Tensor>> &T) const;

    /// The halves of the set cut at the center of the interval in coordinate dim.
    std::pair<ConZonotope, ConZonotope> split(int64_t dim) const;
    /// The halves cut at the middle (inf + sup) / 2 of coordinate dim of the given interval I.
    std::pair<ConZonotope, ConZonotope> split(int64_t dim, const Interval &I) const;
    /// The set with factor j scaled from [lo_j, hi_j] to [-1, 1] (`conZonotope.rescale`).
    ConZonotope rescale(const Tensor &lo, const Tensor &hi) const;
    /// `conZonotope.rescaleIter`: rescaled at CORALean's proven ranges, none if certified empty.
    std::optional<ConZonotope> rescale_iter(double eps) const;
    /// The dimension (`conZonotope.dim`).
    int64_t dim() const;

    /// Structural equality; a proof of emptiness (a true proves it); whether the sets intersect,
    /// proved only when disjoint (the value false with proved set).
    bool isequal(const ConZonotope &cz2, double tol = 0) const;

    /// Whether the set represents the empty set.
    bool representsa_empty() const;

    /// Whether the constrained zonotope intersects another set.
    Certified is_intersecting(const ConZonotope &cz2, double tol = 0) const;

    /// A zonotope or an interval as a constrained zonotope without constraints.
    static ConZonotope from_zonotope(const Zonotope &Z);

    /// The constrained zonotope of an interval.
    static ConZonotope from_interval(const Interval &I);

    /// Whether the constrained zonotope is bounded.
    bool is_bounded() const;

    /// An upper bound of the support function along dir (a linear program's bound).
    double support_function(const Tensor &dir) const;

    /// Whether the oracle proves that the point (n, 1) is in the set, and that the set has an
    /// interior point: the certificate is a right inverse of G; a set with an equality row is
    /// never proved (false says only that no proof was found).
    bool contains(const Tensor &point, double tol = 0) const;

    /// Whether the constrained zonotope has a nonempty interior.
    bool is_full_dim(double tol = 0) const;

    /// The constrained zonotope as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The constrained zonotope of a JSON value of the wire format of the oracle.
    static ConZonotope from_json(const std::string &dtype, const Json &j);

  private:
    ConZonotope(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    std::string dtype_;
    Json json_;
};

/// The factor interval of {x in [-1, 1]^q | C x <= d}, C (p, q), d (p, 1), after k passes of Koller
/// et al., ICLR 2026, Prop. 3 from the unit box (`conZonotope.fourierMotzkinBounds`).
Interval fourier_motzkin_bounds(const Tensor &C, const Tensor &d, int64_t k);

/// The weak-duality bound of w' beta over beta in [-1, 1]^q with C beta <= d at the multipliers
/// lambda (p, 1), clamped at 0, at least lambda = 0's (`conZonotope.dualBound`).
double dual_bound(const Tensor &C, const Tensor &d, const Tensor &w, const Tensor &lambda);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
