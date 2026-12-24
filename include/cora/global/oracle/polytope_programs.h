// polytope_programs - lean::polytope_programs, the linear programs over a polytope in CORALean
//
// Syntax:
//           lean::PolytopePrograms r = lean::polytope_programs(P, directions);
//           lean::HullPrograms h = lean::hull_programs(points, queries);
//           bool in = lean::hull_weights(points, x, support);
//           lean::BoxPrograms b = lean::box_programs(P, lb, ub, costs);
//           lean::CertifiedPrograms rc = lean::polytope_programs_certified(P, directions);
//           lean::CertifiedBoxPrograms bc = lean::box_programs_certified(P, lb, ub, costs);
//
// Inputs:
//           P - the halfspace polytope {A x <= b, Ae x = be} (rows of n numbers)
//           directions - the directions of the support functions
//           points - a cloud
//           queries - points tested against the hull of the cloud
//           lb - the lower bounds of the box
//           ub - the upper bounds of the box
//           costs - the costs of the programs over P and the box
//
// Outputs:
//           r - the supports, emptiness, boundedness, box and Chebyshev center
//           h - the memberships proved by weights that hold exactly, and the extreme points
//           b - the emptiness, ranges, maxima, bounds and Chebyshev center
//           rc - the supports, emptiness, boundedness and box an exact check proves
//           bc - the emptiness, ranges, maxima and bounds an exact check proves
//
// See also: lean/request.h, lean/linprog.h, sets/polytope/private/priv.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       16-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {
// Data and solver answers -------------------------------------------------------------------------

/// A polytope in halfspace form on the host: n coordinates, the rows A x <= b and Ae x = be.
struct HalfspaceData {
    /// The number of coordinates.
    int64_t n = 0;
    /// The inequality rows and their offsets.
    std::vector<std::vector<double>> A;
    /// The offsets of the inequality rows.
    std::vector<double> b;
    /// The equality rows.
    std::vector<std::vector<double>> Ae;
    /// The offsets of the equality rows.
    std::vector<double> be;
};

/// The optimum of a linear function over a polytope: "optimal", "infeasible" or "unbounded", the
/// value and a point.
struct SupportAnswer {
    /// How the program ended.
    std::string status;
    /// The value.
    double value = 0;
    /// The point.
    std::vector<double> x;
};

/// The maximum and the minimum along one direction.
struct SupportPair {
    /// The maximum.
    SupportAnswer upper;
    /// The minimum.
    SupportAnswer lower;
};

/// The answers of `polytope.programs`.
struct PolytopePrograms {
    /// The supports along the directions.
    std::vector<SupportPair> supports;
    /// Whether the set is empty and whether it is bounded; none in one dimension.
    std::optional<bool> is_empty, is_bounded;
    /// The least and the largest value of each coordinate; none if the set is empty.
    std::optional<std::pair<std::vector<double>, std::vector<double>>> box;
    /// The center of the largest ball; none if the set is empty.
    std::optional<std::vector<double>> chebyshev;
};

/// The answers of `polytope.hullPrograms`.
struct HullPrograms {
    /// Whether each query point is in the hull.
    std::vector<bool> in_hull;
    /// The indices of the extreme points.
    std::vector<int64_t> extreme;
};

/// The answers of `polytope.boxPrograms`.
struct BoxPrograms {
    /// Whether no point of the polytope lies in the box.
    bool empty = false;
    /// Per cost the least and the largest value, none if there is no point or no bound.
    std::vector<std::optional<std::pair<double, double>>> ranges;
    /// Per cost the largest value and a point that takes it, none if empty or unbounded.
    std::vector<std::optional<std::pair<double, std::vector<double>>>> maxima;
    /// The least and the largest value of each coordinate.
    std::pair<std::vector<double>, std::vector<double>> bounds;
    /// The center of the largest ball in the polytope and the box.
    std::optional<std::vector<double>> chebyshev;
};


// The checked answers -----------------------------------------------------------------------------

/// Bounds of a linear function over a set that an exact check proves; none where unproved.
struct CertifiedBounds {
    /// At most the least value.
    std::optional<double> lower;
    /// At least the largest value.
    std::optional<double> upper;
};

/// The answers of `polytope.programs` with `certify` (LinProg.certify).
struct CertifiedPrograms {
    /// The bounds along the directions.
    std::vector<CertifiedBounds> supports;
    /// True by a Farkas certificate, false by a point that holds exactly, none where neither.
    std::optional<bool> is_empty;
    /// Whether both ends of every coordinate have a proved bound.
    bool is_bounded = false;
    /// The proved bounds of every coordinate.
    std::vector<CertifiedBounds> box;
};

/// The answers of `polytope.boxPrograms` with `certify` (LinProg.certify).
struct CertifiedBoxPrograms {
    /// True by a Farkas certificate, false by a point that holds exactly, none where neither.
    std::optional<bool> empty;
    /// Per cost the proved bounds of its least and its largest value.
    std::vector<CertifiedBounds> ranges;
    /// Per cost a proved bound of its largest value.
    std::vector<std::optional<double>> maximum_values;
    /// Per cost the maximizer if it holds exactly.
    std::vector<std::optional<std::vector<double>>> maximum_points;
    /// The proved bounds of every coordinate.
    std::vector<CertifiedBounds> bounds;
};

/// The programs of `priv_linear_programs.cpp` over P: the supports along the directions, emptiness,
/// boundedness, the box and the Chebyshev center.
PolytopePrograms polytope_programs(const HalfspaceData &P,
                                   const std::vector<std::vector<double>> &directions);

/// Membership of each query in the hull of the points, only with weights that hold exactly
/// (`polytope.hullPrograms` with `certify`, LinProg.inHullCertified), and the extreme points with
/// each drop proved.
HullPrograms hull_programs(const std::vector<std::vector<double>> &points,
                           const std::vector<std::vector<double>> &queries);

/// Whether exact weights on the points at the positions `support` prove x in the hull of the points
/// (`polytope.hullWeights`); no solver runs.
bool hull_weights(const std::vector<std::vector<double>> &points, const std::vector<double> &x,
                  const std::vector<std::size_t> &support);

/// The programs of `Polytope::linear_programs(lb, ub)` for the costs.
BoxPrograms box_programs(const HalfspaceData &P, const std::vector<double> &lb,
                         const std::vector<double> &ub,
                         const std::vector<std::vector<double>> &costs);

/// The programs over P with the solver's answers checked: the supports along the directions,
/// emptiness, boundedness and the box.
CertifiedPrograms polytope_programs_certified(const HalfspaceData &P,
                                              const std::vector<std::vector<double>> &directions);

/// The programs of `Polytope::linear_programs(lb, ub)` for the costs, the answers checked.
CertifiedBoxPrograms box_programs_certified(const HalfspaceData &P, const std::vector<double> &lb,
                                            const std::vector<double> &ub,
                                            const std::vector<std::vector<double>> &costs);

/// polytope.keepRows: whether the inequality rows of P at the positions `keep`, with all its
/// equalities, are proved the set of P (CORALean's LinProg.keepRowsCertified).
bool polytope_keep_rows(const HalfspaceData &P, const std::vector<int64_t> &keep);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
