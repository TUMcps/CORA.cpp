// con_poly_zono - lean::ConPolyZono, a constrained polynomial zonotope of CORALean
//
// Syntax:
//           lean::ConPolyZono S(cora_cpz);
//           lean::ConPolyZono r = S.intersect(S2);
//           r.gather();
//
// Parts:
//           the oracle's set {c, G, GI, Exp, E, A, b, EC, b_error}: the polynomial part on the
//           wire of lean::PolyZonotope and the rows A mu_EC(a) = b with their slack; at dtype
//           nearest the error interval and the slack are zero. A result has no identifiers:
//           gather() gives it 1..p
//
// Crossing:
//           gather() returns the set as a cora::sets::ConPolyZono, exactly, or throws
//
// See also: lean/poly_zonotope.h, lean/request.h, cora/sets/con_poly_zono/con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/taylm.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

class Reply;

/// A constrained polynomial zonotope of CORALean.
class ConPolyZono {
  public:
    /// An exact set (empty error interval, no slack) in the current dtype, with its identifiers.
    ConPolyZono(const cora::sets::ConPolyZono &S);

    /// The oracle's conversions of a zonotope, a polynomial zonotope and a constrained zonotope.
    static ConPolyZono from_zonotope(const cora::sets::Zonotope &Z);

    /// The set of a polynomial zonotope of CORA.cpp.
    static ConPolyZono from_poly_zonotope(const cora::sets::PolyZonotope &P);

    /// The set of a constrained zonotope of CORA.cpp.
    static ConPolyZono from_con_zonotope(const cora::sets::ConZonotope &cz);

    /// The set of a polytope with the box that holds it (`polytope.conPolyZono`): encloses their
    /// intersection.
    static ConPolyZono from_polytope(const cora::sets::Polytope &P,
                                     const cora::sets::Interval &box);

    /// The set of a capsule (`capsule.conPolyZono`).
    static ConPolyZono from_capsule(const cora::sets::Capsule &C);

    /// Whether the set may meet the polytope or the box (`conPolyZono.isIntersecting`): false
    /// proves them disjoint.
    bool is_intersecting(const cora::sets::Polytope &P) const;
    /// Against a box.
    bool is_intersecting(const cora::sets::Interval &I) const;
    /// Against a zonotope.
    bool is_intersecting(const cora::sets::Zonotope &Z) const;
    /// Against a constrained zonotope.
    bool is_intersecting(const cora::sets::ConZonotope &cz) const;
    /// Against a zonotope bundle.
    bool is_intersecting(const cora::sets::ZonoBundle &bundle) const;
    /// Against a polynomial zonotope.
    bool is_intersecting(const cora::sets::PolyZonotope &poly) const;
    /// Against a constrained polynomial zonotope.
    bool is_intersecting(const cora::sets::ConPolyZono &other) const;
    /// Against a capsule.
    bool is_intersecting(const cora::sets::Capsule &C) const;

    /// The difference with a zonotope (`conPolyZono.minkDiff`) and with the hull of the vertex
    /// columns V (n, k) (`conPolyZono.minkDiffV`).
    ConPolyZono mink_diff(const cora::sets::Zonotope &Z) const;
    /// The difference with the hull of the vertex columns V (n, k).
    ConPolyZono mink_diff_v(const Tensor &V) const;

    /// The set of the Taylor models, one per coordinate (`taylm.conPolyZono`): their polynomial
    /// zonotope without rows.
    static ConPolyZono from_taylm(const std::vector<Taylm> &T);

    /// The set of an ellipsoid (`ellipsoid.conPolyZono`), from CORA.cpp's decomposition of its
    /// shape matrix.
    static ConPolyZono from_ellipsoid(const cora::sets::Ellipsoid &E);

    /// The set {0} and the empty set of n dimensions.
    static ConPolyZono origin(int64_t n);

    /// The empty constrained polynomial zonotope of n dimensions.
    static ConPolyZono empty(int64_t n);

    /// The set as CORA.cpp's, the identifiers 1..p; throws if the error interval or a slack is not
    /// 0.
    cora::sets::ConPolyZono gather() const;


    // Operations ----------------------------------------------------------------------------------

    /// The image of the set under a matrix M.
    ConPolyZono linear_map(const Tensor &M) const;

    /// The Minkowski sum of the constrained polynomial zonotope and another set.
    ConPolyZono plus(const ConPolyZono &S) const;

    /// The sum that CORALean computes exactly, without enclosing.
    ConPolyZono exact_plus(const ConPolyZono &S) const;

    /// The set of the segments between the points of this set and of S at equal factors, which
    /// share factors, exponents and constraints.
    ConPolyZono enclose(const ConPolyZono &S) const;

    /// The Cartesian product of the constrained polynomial zonotope and another one.
    ConPolyZono cart_prod(const ConPolyZono &S) const;

    /// The intersection of the constrained polynomial zonotope and another one.
    ConPolyZono intersect(const ConPolyZono &S) const;

    /// The linear combination of the set and another one.
    ConPolyZono linear_combination(const ConPolyZono &S) const;

    /// The convex hull of the constrained polynomial zonotope and another one.
    ConPolyZono convex_hull(const ConPolyZono &S) const;

    /// The coordinates dims, and the permutation with state i at position dims[i].
    ConPolyZono project(const std::vector<int64_t> &dims) const;

    /// The constrained polynomial zonotope lifted to N dimensions, its coordinates at the positions
    /// dims.
    ConPolyZono lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// CORALean's compact and reduce (girard) at the order.
    ConPolyZono compact() const;

    /// The constrained polynomial zonotope reduced to at most the given order of generators.
    ConPolyZono reduce(int order) const;

    /// CORA.cpp's quad_map (`conPolyZono.quadMap`, at nearest): the matrices Q of the n x n forms.
    ConPolyZono quad_map(const std::vector<Tensor> &Q) const;

    /// CORA.cpp's rescale (`conPolyZono.rescale`, at nearest) on the contracted domain D of the
    /// factors (CORA.cpp's contractor result, one interval per identifier in their order); without
    /// rows D may be left out.
    ConPolyZono rescale(const std::optional<Interval> &D) const;

    /// The halves of the interval I along coordinate dim, intersected with the set (splitWith).
    std::pair<ConPolyZono, ConPolyZono> split(int64_t dim, const Interval &I) const;

    /// The factor id as cen + rad a; its halves [-1, 0] and [0, 1]; the longest factor's halves.
    ConPolyZono get_subset(int64_t id, double cen, double rad) const;

    /// The two sets that split the dependent factor id.
    std::pair<ConPolyZono, ConPolyZono> split_dep_factor(int64_t id) const;


    // Splits --------------------------------------------------------------------------------------

    /// The two sets that split the longest generator.
    std::pair<ConPolyZono, ConPolyZono> split_longest_gen() const;

    /// The dimension, the center, the interval, the zonotope and the polynomial part.
    int64_t dim() const;

    /// The center of the constrained polynomial zonotope.
    Tensor center() const;

    /// The interval enclosure of the constrained polynomial zonotope.
    Interval interval() const;

    /// The constrained polynomial zonotope as a zonotope.
    Zonotope zonotope() const;

    /// The set as a polynomial zonotope.
    PolyZonotope poly_zonotope() const;

    /// Structural equality at tol 0, and whether the set has no generator.
    bool isequal(const ConPolyZono &S) const;

    /// Whether the set represents a single point.
    bool representsa_point() const;

    /// The constrained polynomial zonotope as JSON, the wire format of the oracle.
    Json to_json() const { return json_; }

    /// The element type of the values.
    const std::string &dtype() const noexcept { return dtype_; }

  private:
    /// The set of the reply member `key` (default `cPZ`), in the current dtype.
    static ConPolyZono of_reply(const Reply &r, const char *key = "cPZ");

    ConPolyZono(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    std::string dtype_;
    Json json_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
