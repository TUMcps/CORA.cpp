// linprog_scale_rows - the rows of a linear program scaled by powers of two
//
// The tolerances of the solver are absolute.
//
// Syntax:
//           LinProg scaled = linprog_scale_rows(lp);
//           LinProg scaled = linprog_scale_rows(lp, keep);
//
// Inputs:
//           lp - the program
//           keep - optional: rows with the largest coefficient in [1 / keep, keep] stay; default: 1
//
// Outputs:
//           scaled - the program with every row of the constraints multiplied by a power of two
//
// See also: linprog

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: split from linprog.cpp
// CORALean: Global/LinProg/Certify/Operations/ScaleRows.lean
// CORA.cpp: coracpp/global/linprog_scale_rows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of A x <= b (A row-major with n columns) whose largest coefficient is outside
/// [1 / keep, keep], multiplied by powers of two, exactly.
void aux_scale_rows(std::vector<double> &A, std::vector<double> &b, std::size_t n, double keep) {
    for (std::size_t i = 0; i < b.size(); ++i) {
        double coefficient = 0, largest = std::abs(b[i]);
        double smallest = std::numeric_limits<double>::infinity();
        const auto count = [&](double x) {
            largest = std::max(largest, std::abs(x));
            smallest = x != 0 ? std::min(smallest, std::abs(x)) : smallest;
        };
        count(b[i]);
        for (std::size_t j = 0; j < n; ++j) {
            coefficient = std::max(coefficient, std::abs(A[i * n + j]));
            count(A[i * n + j]);
        }
        if (!(coefficient > 0) || !std::isfinite(largest) ||
            (coefficient >= 1.0 / keep && coefficient <= keep)) {
            continue;
        }
        // up: the largest value stays finite; down: the smallest one stays a normal number
        const int wanted = -std::ilogb(coefficient);
        const int e = wanted > 0 ? std::min(wanted, 1023 - std::ilogb(largest))
                                 : std::max(wanted, std::min(0, -1022 - std::ilogb(smallest)));
        b[i] = std::ldexp(b[i], e);
        for (std::size_t j = 0; j < n; ++j) {
            A[i * n + j] = std::ldexp(A[i * n + j], e);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinProg linprog_scale_rows(LinProg lp, double keep) {
    // 1. the number of columns
    const std::size_t n = std::size_t(lp.n);
    // 2. the inequalities: a positive factor keeps their direction
    aux_scale_rows(lp.Aineq, lp.bineq, n, keep);
    // 3. the equalities
    aux_scale_rows(lp.Aeq, lp.beq, n, keep);
    // 4. the program with the same cost and bounds
    return lp;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
