// con_zonotope_programs - lean::con_zonotope_programs, the programs of a constrained zonotope
//
// Syntax:
//           lean::ConZonotopePrograms r = lean::con_zonotope_programs(Z, directions);
//           r = lean::con_zonotope_programs(Z, directions, certify);
//
// Inputs:
//           Z - the set on the host (n, m, c, G, A, b)
//           directions - the directions of the ranges and supports
//           certify - whether the answers are checked (optional, false)
//
// Outputs:
//           r - the emptiness, the range of every factor, per direction the range and the support
//
// See also: lean/request.h, lean/polytope_programs.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

/// A constrained zonotope on the host: c (n), G (n rows of m), A (rows of m) and b.
struct ConZonotopeData {
    /// The dimension and the number of factors.
    int64_t n = 0, m = 0;
    /// The center.
    std::vector<double> c;
    /// The generators, one row per dimension.
    std::vector<std::vector<double>> G;
    /// The constraint rows on the factors.
    std::vector<std::vector<double>> A;
    /// Their offsets.
    std::vector<double> b;
};

/// The answers for one direction.
struct ConZonotopeDirection {
    /// The range of d'(c + G x), none if no factors exist.
    std::optional<std::pair<double, double>> range;
    /// The largest value of d'(c + G x) and its point, none if no factors exist.
    std::optional<std::pair<double, std::vector<double>>> support;
};

/// The answers of `conZonotope.factorPrograms`.
struct ConZonotopePrograms {
    /// Whether no factor vector satisfies the constraints.
    bool is_empty = false;
    /// The least and the largest value of every factor.
    std::pair<std::vector<double>, std::vector<double>> factor_ranges;
    /// The answers per direction.
    std::vector<ConZonotopeDirection> directions;
};

/// The rows C x <= d on the factors that `cut` of a polytope gives.
struct ConZonotopeCut {
    /// The rows on the factors, one per halfspace, equality and negated equality.
    std::vector<std::vector<double>> C;
    /// Their offsets.
    std::vector<double> d;
};

/// The programs of the set for the directions. With certify the answers are checked: a bound not
/// proved is NaN, and a support gives the factors x that hold exactly (none if not proved) instead
/// of a point.
ConZonotopePrograms con_zonotope_programs(const ConZonotopeData &Z,
                                          const std::vector<std::vector<double>> &directions,
                                          bool certify = false);

/// The cut of the set by the polytope {A x <= b, Ae x = be} (rows of n numbers), as CORALean
/// carries its rows onto the factors.
ConZonotopeCut con_zonotope_cut(const ConZonotopeData &Z, const std::vector<std::vector<double>> &A,
                                const std::vector<double> &b,
                                const std::vector<std::vector<double>> &Ae,
                                const std::vector<double> &be);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
