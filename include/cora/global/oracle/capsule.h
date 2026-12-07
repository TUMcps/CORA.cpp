// capsule - lean::Capsule, a capsule of exact values, computed by CORALean
//
// Syntax:
//           lean::Capsule C(cora_capsule);
//           lean::Capsule R = C.convex_hull(C2);
//           R.gather();
//
// Operations:
//           one method per `capsule.*` op of the oracle, named as CORA.cpp names CORA's
//           (`mtimes` is linear_map, `convHull` convex_hull, `isIntersecting` is_intersecting);
//           k is the number of Newton steps of the square roots, which CORA has no argument for
//
// Parts:
//           the oracle's set is the capsule c, g, r plus the error box E of the sound float
//           operations; at dtype nearest the box is empty (nominal())
//
// Crossing:
//           gather() returns the nominal part as a cora::sets::Capsule, exactly or throws
//
// See also: lean/request.h, lean/interval.h, cora/cont_set/capsule/capsule.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"

#include <vector>

namespace cora::lean {

class Polytope;
class Zonotope;

/// A capsule of exact values, computed by CORALean.
class Capsule {
  public:
    /// An exact capsule (empty error box) in the current dtype.
    Capsule(const cora::sets::Capsule &C);

    /// The dtype of the values.
    const std::string &dtype() const noexcept { return dtype_; }

    /// The nominal part c, g and r as the oracle returns them; the error box is not looked at.
    /// Throws if a value is not a double.
    cora::sets::Capsule nominal() const;

    /// Whether the error box is empty (all zero).
    bool exact() const;

    /// nominal() when the error box is empty, else it throws.
    cora::sets::Capsule gather() const;


    // Operations -------------------------------------------------------------------------------

    /// The stored center (`capsule.center`) and the box that encloses the capsule (`interval`).
    Tensor center() const;

    /// The box around the capsule.
    Interval interval() const;

    /// Whether the point p (n, 1) is in the capsule; a proof when true (`capsule.contains`).
    Certified contains(const Tensor &p) const;

    /// Whether the capsule meets C2; a proof of disjointness when false (`capsule.isIntersecting`).
    Certified is_intersecting(const Capsule &C2, int k = 100) const;

    /// Whether the capsule is bounded.
    bool is_bounded() const;

    /// Whether the capsule has a nonempty interior.
    bool is_full_dim() const;

    /// Whether the capsule equals another one.
    bool isequal(const Capsule &C2, double tol = 0) const;

    /// The convex hull of the capsule and another one.
    Capsule convex_hull(const Capsule &C2, int k = 100) const;

    /// The sum with C2 (`capsule.plus`), the projection onto dims (`capsule.project`) and the
    /// order reduction (`capsule.reduce`, a capsule stays itself).
    Capsule plus(const Capsule &C2, int k = 100) const;

    /// The projection of the capsule onto the dimensions dims.
    Capsule project(const std::vector<int64_t> &dims) const;

    /// The capsule reduced to at most the given order of generators.
    Capsule reduce(int order) const;

    /// |g| + r (`capsule.radius`), the volume (`capsule.volume`, p steps of pi) and the support
    /// function along d (`capsule.supportFunc`, type upper): bounds, not exact values.
    double radius(int k = 100) const;

    /// The volume of the capsule.
    double volume(int p = 100, int k = 100) const;

    /// The support function of the capsule in the direction dir.
    double support_function(const Tensor &d, int p = 100) const;


    // Representations -----------------------------------------------------------------------------

    /// Whether the capsule is a point or the origin (`capsule.representsa`, tolerance 0).
    bool representsa(const std::string &type, double tol = 0) const;

    /// The zonotope of the segment and the box of the ball (`capsule.zonotope`).
    Zonotope zonotope() const;

    /// The halfspace polytope [B'; -B'] x <= support values (`capsule.polytope`), B the
    /// Gram-Schmidt basis of g; p is the number of Newton steps of the row lengths.
    Polytope polytope(int p = 100) const;

    /// The image of the capsule under a matrix M.
    Capsule linear_map(const Tensor &M, int k = 100) const;

    /// The capsule lifted to N dimensions, its coordinates at the positions dims.
    Capsule lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The hull of this capsule and M * C2 (CORA's code of enclose; it misses C2's sum).
    Capsule enclose(const Tensor &M, const Capsule &C2, int k = 100) const;

    /// The smallest capsule around the points.
    static Capsule enclose_points(const Tensor &points, int k = 100);

    /// The empty capsule of n dimensions.
    static Capsule empty(int64_t n);

    /// The capsule that holds only the origin.
    static Capsule origin(int64_t n);

    /// The capsule as JSON, the wire format of the oracle.
    Json to_json() const;

    /// The capsule of a JSON value of the wire format of the oracle.
    static Capsule from_json(const std::string &dtype, const Json &j);

  private:
    Capsule(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    std::string dtype_;
    Json json_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
