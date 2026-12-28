// milinprog - mixed-integer linear programs, solved by branch and bound
//
// Solves  min f'x  s.t.  Aineq x <= bineq,  Aeq x = beq,  lb <= x <= ub,  x_j integer for j in
// intcon, by branch and bound on linprog: best bound first with a dive for the first solution,
// bounds propagated along the rows, a rounding heuristic. Verdicts hold within tolerances, they
// are no certificate. A returned point is checked: within its bounds, its integers exact, no row
// missed by more than row_tol. "infeasible" is never the answer to a linear program that failed.
//
// Syntax:
//           MiLinProgResult r = milinprog(problem);
//           MiLinProgResult r = milinprog(problem, options);
//
// Outputs:
//           r - status, the point x with its value fval, the lower bound of all points and the
//             numbers of nodes and linear programs
//
// See also: linprog.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls the intlinprog of MATLAB
// CORA.cpp: coracpp/global/milinprog

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora {

/// A mixed-integer linear program: a linear program and the variables that must be integers.
struct MiLinProg {
    LinProg lp;              ///< cost, constraints and bounds; an empty bound vector means none
    std::vector<int> intcon; ///< the indices of the integer variables, from 0
};

/// The limits and choices of milinprog.
struct MiLinProgOptions {
    int64_t max_nodes = 100000;                                ///< most nodes of the search tree
    double max_time = std::numeric_limits<double>::infinity(); ///< most seconds
    double gap_abs = numerics::kMilpGap;   ///< optimal once value - bound <= gap_abs
    double gap_rel = numerics::kMilpGap;   ///< or <= gap_rel |value|
    double row_tol = numerics::kMilpRow;   ///< most a returned point misses a row, absolute
    std::string branching = "pseudo_cost"; ///< "pseudo_cost" or "most_fractional"
    bool heuristic = true;                 ///< round relaxations to find solutions early
};

/// The answer of milinprog.
struct MiLinProgResult {
    /// How the search ended.
    enum class Status {
        /// x is optimal within the gap.
        optimal,
        /// No point exists (within the tolerances).
        infeasible,
        /// The values of the points have no lower bound.
        unbounded,
        /// x is a point, a limit ended the search before its optimality.
        feasible,
        /// A limit or failed linear programs ended the search without a point.
        no_answer,
    };
    /// How the search ended.
    Status status = Status::no_answer;
    /// The best point; empty if there is none.
    std::vector<double> x;
    /// Its value f'x; NaN without a point.
    double fval = std::numeric_limits<double>::quiet_NaN();
    /// No point has a smaller value (within the tolerances); -Inf where nothing is known.
    double bound = -std::numeric_limits<double>::infinity();
    int64_t nodes = 0;    ///< nodes of the search tree solved
    int64_t programs = 0; ///< linear programs solved
    double time = 0;      ///< seconds
};

/// The name of a status, "optimal", "infeasible", "unbounded", "feasible" or "no_answer".
std::string to_string(MiLinProgResult::Status status);

/// Solves the mixed-integer linear program by branch and bound.
MiLinProgResult milinprog(const MiLinProg &problem, const MiLinProgOptions &options = {});

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
