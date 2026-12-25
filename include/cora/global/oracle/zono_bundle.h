// zono_bundle - lean::ZonoBundle, a zonotope bundle of exact values, computed by CORALean
//
// Syntax:
//           lean::ZonoBundle bundle(cora_bundle);
//           lean::ZonoBundle r = bundle.intersect(other);
//           r.nominal();
//
// Parts:
//           the oracle's bundle is a list of lean zonotopes, each with its own error interval (at
//           dtype nearest they are empty); interval() is the interval the oracle proves to enclose
//           it
//
// Crossing:
//           nominal() returns the nominal parts of the members as a cora::sets::ZonoBundle, exactly
//           or throws
//
// See also: lean/zonotope.h, lean/con_zonotope.h, lean/request.h, zono_bundle/zono_bundle.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A zonotope bundle of exact values, computed by CORALean.
class ZonoBundle {
  public:
    /// An exact bundle (empty error intervals) in the current dtype.
    ZonoBundle(const cora::sets::ZonoBundle &bundle);

    /// The bundle of the zonotopes.
    explicit ZonoBundle(std::vector<Zonotope> zonotopes);

    /// The members, each a lean zonotope with its error interval.
    const std::vector<Zonotope> &zonotopes() const noexcept { return Z_; }

    /// The nominal part of every member as a cora::sets::ZonoBundle; throws if a value is not a
    /// double.
    cora::sets::ZonoBundle nominal() const;


    // Operations ---------------------------------------------------------------------------------

    /// The image under M, the pairwise sum with a bundle, the projection onto dims, the quadratic
    /// map with the matrices Q, the reduction of every member to the order (Girard) and the bundle
    /// with member `index` (0-based) replaced; the bundle {0} of n dimensions.
    ZonoBundle linear_map(const Tensor &M) const;

    /// The Minkowski sum of the zonotope bundle and another set.
    ZonoBundle plus(const ZonoBundle &other) const;

    /// The projection of the zonotope bundle onto the dimensions dims.
    ZonoBundle project(const std::vector<int64_t> &dims) const;

    /// The image under the quadratic map with the matrices Q.
    ZonoBundle quad_map(const std::vector<Tensor> &Q) const;
    /// CORA's quadMap, each member by the quadratic map of CORA (`zonoBundle.quadMapCora`).
    ZonoBundle quad_map_cora(const std::vector<Tensor> &Q) const;

    /// The zonotope bundle reduced to at most the given order of generators.
    ZonoBundle reduce(int order) const;

    /// The two halves of the zonotope Lambda B along its generator j, each added to the bundle
    /// (`zonoBundle.split`).
    std::pair<ZonoBundle, ZonoBundle> split(const Tensor &Lambda, const Interval &B,
                                            int64_t j) const;

    /// CORA's reduceCombined "methC" and shrink (`zonoBundle.reduceCombined`, `.shrink`).
    Zonotope reduce_combined() const;
    /// The bundle with every zonotope shrunk to the intersection (`zonoBundle.shrink`).
    ZonoBundle shrink() const;

    /// The bundle with the zonotope at the index replaced.
    ZonoBundle replace(int64_t index, const Zonotope &Z) const;

    /// The zonotope bundle that holds only the origin.
    static ZonoBundle origin(int64_t n);

    /// The member of least volume, and an upper bound of the support function along dir (a linear
    /// program's bound, summed in the oracle's own order).
    Zonotope zonotope() const;

    /// The support function of the zonotope bundle in the direction dir.
    double support_function(const Tensor &dir) const;

    /// The intersection of the zonotope bundle and another one.
    ZonoBundle intersect(const ZonoBundle &other) const;

    /// The Cartesian product of the zonotope bundle and another one.
    ZonoBundle cart_prod(const ZonoBundle &other) const;

    /// CORA's enclose(this, other) of two bundles of as many members: member i encloses member i of
    /// both (`zonoBundle.encloseCora`).
    ZonoBundle enclose_cora(const ZonoBundle &other) const;

    /// The enclosure of this bundle and M * this + other (the oracle's `enclose`).
    ZonoBundle enclose(const Tensor &M, const ZonoBundle &other) const;


    // Scaling -------------------------------------------------------------------------------------

    /// Every member scaled about its center by factor (n, 1).
    ZonoBundle enlarge(const Tensor &factor) const;

    /// Every member lifted: state i at position dims[i], N = dims.size().
    ZonoBundle lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The empty zonotope bundle of n dimensions.
    static ZonoBundle empty(int64_t n);

    /// A zonotope and an interval as a bundle of one member (`zonotope.zonoBundle`,
    /// `interval.zonoBundle`).
    static ZonoBundle from_zonotope(const Zonotope &Z);

    /// The bundle of a single interval.
    static ZonoBundle from_interval(const Interval &I);

    /// The constrained zonotope of the bundle (`zonoBundle.conZonotope`).
    ConZonotope con_zonotope() const;

    /// The interval the oracle proves to enclose the bundle (`zonoBundle.interval`).
    Interval interval() const;

    /// Whether the zonotope bundle is bounded.
    bool is_bounded() const;

    /// A true `disjoint` proves the interval enclosures of the two bundles are apart (the answer of
    /// CORA's "approx"): the result is certified, true (intersecting) unproved, false proved.
    Certified is_intersecting(const ZonoBundle &other, double tol = 0) const;

    /// The exact test of the two bundles: a true `disjoint` proves that they share no point.
    Certified is_intersecting_exact(const ZonoBundle &other, double tol = 0) const;

    /// Whether the zonotope bundle equals another one.
    bool isequal(const ZonoBundle &other, double tol = 0) const;

    /// The zonotope bundle as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The zonotope bundle of a JSON value of the wire format of the oracle.
    static ZonoBundle from_json(const std::string &dtype, const Json &j);

  private:
    std::vector<Zonotope> Z_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
