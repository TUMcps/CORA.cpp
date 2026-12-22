// con_zonotope_programs - lean::con_zonotope_cut, the rows of a cut on the factors
//
// Syntax:
//           lean::ConZonotopeCut r = lean::con_zonotope_cut(Z, A, b, Ae, be);
//
// Inputs:
//           Z - the set on the host (n, m, c, G, A, b)
//           A - the matrix of the polytope's halfspaces A x <= b
//           b - their offsets
//           Ae - the matrix of the polytope's equalities Ae x = be
//           be - their offsets
//
// Outputs:
//           r - the rows C x <= d on the factors
//
// See also: lean/request.h, lean/polytope_programs.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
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

/// The rows C x <= d on the factors that `cut` of a polytope gives.
struct ConZonotopeCut {
    /// The rows on the factors, one per halfspace, equality and negated equality.
    std::vector<std::vector<double>> C;
    /// Their offsets.
    std::vector<double> d;
};

/// The cut of the set by the polytope {A x <= b, Ae x = be} (rows of n numbers), as CORALean
/// carries its rows onto the factors.
ConZonotopeCut con_zonotope_cut(const ConZonotopeData &Z, const std::vector<std::vector<double>> &A,
                                const std::vector<double> &b,
                                const std::vector<std::vector<double>> &Ae,
                                const std::vector<double> &be);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
