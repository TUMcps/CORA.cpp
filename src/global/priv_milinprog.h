// priv_milinprog - the rows of a mixed-integer program and the relaxation of one node
//
// A relaxation propagates the bounds of the node along the rows, removes what they fix or make
// redundant and solves the rest with linprog. The verdict "no point" comes from the propagation or
// from the least total violation of the rows, never from a linear program that failed.
//
// Syntax:
//           std::vector<MilpRow> rows = detail::priv_milinprog_rows(lp);
//           MilpRelaxation r = detail::priv_milinprog_relax(rows, f, lb, ub, integer, programs);
//
// Inputs:
//           rows - the constraints, sparse
//           f - cost (n)
//           lb - the lower bounds of the node (n), -Inf where there is none
//           ub - its upper bounds (n), Inf where there is none
//           integer - which variables are integers (n)
//           programs - counts the linear programs solved
//
// Outputs:
//           r - status, the point x (n) and its value
//
// See also: milinprog

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls the intlinprog of MATLAB

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/linprog.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::detail {

/// One constraint sum a_j x_j <= rhs, or = rhs, its nonzero entries only.
struct MilpRow {
    std::vector<std::pair<int, double>> a;
    double rhs = 0;
    bool equality = false;
};

/// The relaxation of one node: no integrality, the node's bounds.
struct MilpRelaxation {
    enum class Status { optimal, infeasible, unbounded, failed };
    Status status = Status::failed;
    std::vector<double> x;
    double value = 0;
};

/// The rows of the program, the inequalities first.
std::vector<MilpRow> priv_milinprog_rows(const LinProg &lp);

/// Solves the relaxation over the bounds lb, ub.
MilpRelaxation priv_milinprog_relax(const std::vector<MilpRow> &rows, const std::vector<double> &f,
                                    std::vector<double> lb, std::vector<double> ub,
                                    const std::vector<char> &integer, int64_t &programs);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
