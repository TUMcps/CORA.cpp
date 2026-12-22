// priv_rescale_iter - CORALean ranges of the factors of a constrained zonotope ("iter")
//
// ConZonotope.rescaleIterFloat up to the rescaling: the multipliers are the rows of I after
// Gauss-Jordan elimination of [A I] with the pivot of the largest share of its row (the CORA
// tolerance from [A b]); each combination of the original constraints, alpha x = beta with alpha
// and beta in intervals, narrows the factors in order in one pass from [-1, 1], each narrowed
// range used at once. The multipliers need no proof: any give valid rows.
//
// Syntax:
//           std::optional<FactorRanges> r = priv_rescale_iter(A, b, m, eps);
//
// Inputs:
//           A - the constraint matrix (p x m, row-major)
//           b - the offsets (p)
//           m - the number of factors
//           eps - the machine epsilon of the pivot tolerance
//
// Outputs:
//           r - the ranges [lo, hi] of the factors; none where a range is certified empty
//
// See also: ConZonotope::rescale
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/private/priv_ksi_iterative.m
// CORALean: ContSet/ConZonotope/Float/Operations/RescaleIter.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::sets {

/// The ranges [lo_j, hi_j] of the factors.
struct FactorRanges {
    std::vector<double> lo, hi;
};

/// The ranges of the m factors with A x = b (A row-major), none where one is certified empty.
std::optional<FactorRanges> priv_rescale_iter(const std::vector<double> &A,
                                              const std::vector<double> &b, int64_t m, double eps);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
