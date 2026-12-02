// zono_bundle - lean::ZonoBundle, a zonotope bundle of exact values, computed by CORALean
//
// Syntax:
//           lean::ZonoBundle bundle(cora_bundle);   lean::ZonoBundle r = bundle.intersect(other);
//           r.nominal();
//
// Operations:
//           one method per `zonoBundle.*` op of the oracle, named as CORA.cpp names CORA's (`and`
//             is intersect, `cartProd` cart_prod); the ops of CORA's methods that CORA.cpp ports
//
// Parts:
//           the oracle's bundle is a list of lean zonotopes, each with its own error box (at
//           dtype nearest they are empty); interval() is the box the oracle proves to enclose it
//
// Crossing:
//           nominal() returns the nominal parts of the members as a cora::ZonoBundle, exactly or
//           throws
//
// See also: lean/zonotope.h, lean/con_zonotope.h, lean/request.h, zono_bundle/zono_bundle.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"

namespace cora::lean {

class ZonoBundle {
  public:
    /// An exact bundle (empty error boxes) in the current dtype.
    ZonoBundle(const cora::ZonoBundle &bundle);
    explicit ZonoBundle(std::vector<Zonotope> zonotopes);

    /// The members, each a lean zonotope with its error box.
    const std::vector<Zonotope> &zonotopes() const noexcept { return Z_; }

    /// The nominal part of every member as a cora::ZonoBundle; throws if a value is not a double.
    cora::ZonoBundle nominal() const;


    // Operations ---------------------------------------------------------------------------------

    /// The image under M, the pairwise sum with a bundle, the projection onto dims, the quadratic
    /// map with the matrices Q, the reduction of every member to the order (Girard) and the bundle
    /// with member `index` (0-based) replaced; the bundle {0} of n dimensions.
    ZonoBundle linear_map(const Tensor &M) const;
    ZonoBundle plus(const ZonoBundle &other) const;
    ZonoBundle project(const std::vector<int64_t> &dims) const;
    ZonoBundle quad_map(const std::vector<Tensor> &Q) const;
    /// CORA's quadMap, each member by the quadratic map of CORA (`zonoBundle.quadMapCora`).
    ZonoBundle quad_map_cora(const std::vector<Tensor> &Q) const;
    ZonoBundle reduce(int order) const;
    ZonoBundle replace(int64_t index, const Zonotope &Z) const;
    static ZonoBundle origin(int64_t n);

    /// The member of least volume, and an upper bound of the support function along dir (a linear
    /// program's bound, summed in the oracle's own order).
    Zonotope zonotope() const;
    double support_function(const Tensor &dir) const;

    ZonoBundle intersect(const ZonoBundle &other) const;
    ZonoBundle cart_prod(const ZonoBundle &other) const;

    /// CORA's enclose(this, other) of two bundles of as many members: member i encloses member i of
    /// both (`zonoBundle.encloseCora`).
    ZonoBundle enclose_cora(const ZonoBundle &other) const;

    /// The enclosure of this bundle and M * this + other (the oracle's `enclose`).
    ZonoBundle enclose(const Tensor &M, const ZonoBundle &other) const;

    /// Every member scaled about its center by factor (n, 1).
    ZonoBundle enlarge(const Tensor &factor) const;

    /// Every member lifted: state i at position dims[i], N = dims.size().
    ZonoBundle lift(int64_t N, const std::vector<int64_t> &dims) const;

    static ZonoBundle empty(int64_t n);

    /// A zonotope and a box as a bundle of one member (`zonotope.zonoBundle`,
    /// `interval.zonoBundle`).
    static ZonoBundle from_zonotope(const Zonotope &Z);
    static ZonoBundle from_interval(const Interval &I);

    /// The constrained zonotope of the bundle (`zonoBundle.conZonotope`).
    ConZonotope con_zonotope() const;

    /// The box the oracle proves to enclose the bundle (`zonoBundle.interval`).
    Interval interval() const;

    bool is_bounded() const;

    /// A true `disjoint` proves the boxes around the two bundles are apart (the answer of CORA's
    /// "approx"): the result is certified, true (intersecting) unproved, false proved.
    Certified is_intersecting(const ZonoBundle &other, double tol = 0) const;

    bool isequal(const ZonoBundle &other, double tol = 0) const;

    Json to_json() const;
    static ZonoBundle from_json(const std::string &dtype, const Json &j);

  private:
    std::vector<Zonotope> Z_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
