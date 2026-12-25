// polytope - lean::Polytope, a polytope of exact values in either form, computed by CORALean
//
// Syntax:
//           lean::Polytope P(cora_polytope);
//           lean::Polytope R = P.intersect(P2);
//           R.gather();
//
// Parts:
//           the halfspace form is {A x <= b, Ae x = be} widened by error intervals of the sound
//           float operations, the vertex form {V}; at dtype nearest the errors are empty (exact())
//
// Crossing:
//           gather() returns the nominal part as a cora::sets::Polytope, exactly or throws
//
// See also: lean/con_zonotope.h, lean/request.h, cora/sets/polytope/polytope.h

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// A polytope of exact values in either form, computed by CORALean.
class Polytope {
  public:
    /// An exact polytope (empty error intervals) in the current dtype: its halfspaces if it has
    /// them, else its vertices.
    Polytope(const cora::sets::Polytope &P);

    /// The element type of the values.
    const std::string &dtype() const noexcept { return dtype_; }

    /// Whether the set is given by vertices.
    bool vertices() const { return json_.find("V") != nullptr; }

    /// Whether every error interval is empty.
    bool exact() const;

    /// The nominal part as the oracle returns it; throws if a value is not a double.
    cora::sets::Polytope nominal() const;

    /// nominal() when every error interval is empty, else it throws.
    cora::sets::Polytope gather() const;


    // Halfspace form ---------------------------------------------------------------------------

    /// The whole space of n dimensions, as a polytope.
    static Polytope inf(int64_t n);

    /// The empty polytope of n dimensions.
    static Polytope empty(int64_t n);

    /// The Cartesian product of the polytope and another one.
    Polytope cart_prod(const Polytope &P2) const;

    /// The interval I or the zonotope Z inside the halfspaces (the oracle's `contains`, a proof).
    bool contains(const Interval &I, double tol = 0) const;

    /// Whether the polytope contains another set.
    bool contains(const Zonotope &Z, double tol = 0) const;

    /// Whether the halfspace polytope holds the point x (n, 1), decided exactly
    /// (`polytope.containsPoint`); a polytope without error boxes is always decided.
    bool contains_point(const Tensor &x) const;


    // Both forms -------------------------------------------------------------------------------

    /// The intersection with another polytope.
    Polytope intersect(const Polytope &P2) const;


    // Vertex form ------------------------------------------------------------------------------

    /// The interval enclosure of the vertices (`interval`; `box` is the same).
    Interval interval() const;

    /// The interval that holds the mean of the vertices (`center`).
    Interval center() const;

    /// The convex hull of the polytope and another one.
    Polytope convex_hull(const Polytope &P2) const;

    /// The polytope as a constrained zonotope.
    ConZonotope con_zonotope() const;

    /// The smallest polytope around the points.
    static Polytope enclose_points(const Tensor &points);

    /// An interval as a polytope (`interval.polytope`).
    static Polytope from_interval(const Interval &I);

    /// The empty set and the full space of R^n as polytopes (`emptySet.polytope`,
    /// `fullspace.polytope`).
    static Polytope from_empty_set(int64_t n);

    /// The whole space of n dimensions, as a polytope.
    static Polytope from_fullspace(int64_t n);

    /// A zonotope as its facets (`zonotope.polytope`); p is the steps of the oracle's root.
    static Polytope from_zonotope(const Zonotope &Z, int p = 20);


    // The operations of the second batch ---------------------------------------------------------

    /// The origin of R^n (`origin`).
    static Polytope origin(int64_t n);

    /// The rows of both (Polytope::stack_rows; `polytope.stackRows`, HPolytope.stackRows).
    Polytope stack_rows(const Polytope &P2) const;

    /// The rows read at c + diag(r) d (Polytope::rescale_cols; `polytope.rescaleCols`,
    /// HPolytope.rescaleCols).
    Polytope rescale_cols(const cora::Tensor &c, const cora::Tensor &r) const;

    /// The columns `cols` of the rows (Polytope::select_cols; `polytope.selectCols`,
    /// HPolytope.selectCols).
    Polytope select_cols(const std::vector<int64_t> &cols) const;

    /// The rows `rows` and the equality rows `eq_rows` of the halfspaces (`selectRows`).
    Polytope select_rows(const std::vector<int64_t> &rows,
                         const std::vector<int64_t> &eq_rows) const;

    /// `isBounded` and `isFullDim` of a vertex polytope, `isequal` and `representsa` (fullspace) of
    /// a halfspace polytope.
    bool is_bounded() const;

    /// Whether the polytope has a nonempty interior.
    bool is_full_dim() const;

    /// Whether the polytope equals another one.
    bool isequal(const Polytope &P2) const;

    /// Whether the polytope represents the whole space.
    bool represents_fullspace() const;

    /// Whether the set misses the interval or the zonotope: a proof when true (`isIntersecting`).
    Certified is_disjoint(const Interval &I) const;

    /// Whether the polytope is disjoint from a zonotope.
    Certified is_disjoint(const Zonotope &Z) const;

    /// Whether two polytopes share no point: a proof when true.
    Certified is_disjoint(const Polytope &P2) const;

    /// Halfspace form: `minus` by a point, `lift`; both forms: `projectHighDim`.
    Polytope minus(const Tensor &v) const;

    /// The polytope lifted to N dimensions, its coordinates at the positions dims.
    Polytope lift(int64_t N, const std::vector<int64_t> &dims) const;

    /// The polytope in N dimensions with its coordinates at the positions dims.
    Polytope project_high_dim(int64_t N, const std::vector<int64_t> &dims) const;

    /// CORA's not: the opposite halfspace shifted by eps (`polytope.not`); CORA.cpp's eps is 2^-52.
    Polytope complement(double eps) const;

    /// CORA's minkDiff of an interval, offsets lowered by its support function
    /// (`polytope.minkDiffCora`).
    Polytope mink_diff_cora(const Interval &I) const;

    /// CORA.cpp's normalizeConstraints of type "b": every row divided by its offset's magnitude, an
    /// equality by the offset, the rounding paid in the offsets over the interval dom
    /// (`polytope.normalizeConstraintsCora`).
    Polytope normalize_constraints_cora(const Interval &dom) const;

    /// The one halfspace over dom that contains the set over dom ("outer") or lies in it
    /// ("inner") (`polytope.reduceOverDomain`).
    Polytope reduce_over_domain(const Interval &dom, const std::string &type) const;

    /// Vertex form: `mtimes`, `plus`, `or`, `project` and the bound of `supportFunc`.
    Polytope linear_map(const Tensor &M) const;

    /// The Minkowski sum of the polytope and another set.
    Polytope plus(const Polytope &P2) const;

    /// The union of the polytope and another one, enclosed.
    Polytope unite(const Polytope &P2) const;

    /// The projection of the polytope onto the dimensions dims.
    Polytope project(const std::vector<int64_t> &dims) const;

    /// The support function of the polytope in the direction dir.
    double support_function(const Tensor &dir) const;

    /// The polytope as JSON, the wire format of the oracle.
    Json to_json() const { return json_; }

    /// The polytope of a JSON value of the wire format of the oracle.
    static Polytope from_json(const std::string &dtype, const Json &j) { return {dtype, j}; }

  private:
    Polytope(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    std::string dtype_;
    Json json_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
