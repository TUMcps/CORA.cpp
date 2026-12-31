// linprog - linear programs: the solver behind them and the check of its answers
//
// Solves  min f'x  s.t.  Aineq x <= bineq,  Aeq x = beq,  lb <= x <= ub  for the small programs
// of set computations (a few hundred variables); the matrices are row-major on the host.
//
// Syntax:
//           LinProgResult r = linprog(lp);
//           std::vector<LinProgResult> rs = linprog(lp, {f1, f2});
//           std::vector<LinProgResult> as = linprog(lp, G, c, {d1, d2});
//           LinProgCheckScope on("on");
//           LinProgSolverScope own(solver);
//           LinProgResult r = linprog(linprog_scale_rows(lp));
//
// Outputs:
//           r - status, x, fval and the multipliers: the solver's, candidates only, set if optimal;
//             the multipliers are those of f'x + lambda'(Aineq x - bineq) + mu'(Aeq x - beq) at the
//             optimal basis (lambda >= 0, mu free), those of the bounds are not given. lower,
//             upper, feasible and empty are what a caller may rely on: checked, only what is proved
//             in exact arithmetic is set; unchecked, they repeat the solver's answer
//
// See also: contDynamics/linear_sys/private/priv_verify_ra_zonotope.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/global/linprog

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "cora/global/tensor/tensor.h"

namespace cora {

/// A linear program; an empty bound vector means no bound (-inf / +inf), and an empty
/// constraint matrix means no constraints of that kind.
struct LinProg {
    int n = 0;                        ///< number of variables
    std::vector<double> f;            ///< cost (n)
    std::vector<double> Aineq, bineq; ///< (m_ineq, n) row-major, and (m_ineq)
    std::vector<double> Aeq, beq;     ///< (m_eq, n) row-major, and (m_eq)
    std::vector<double> lb, ub;       ///< (n) each, or empty
};

/// The answer of linprog: the solver's, and what of it a caller may rely on.
struct LinProgResult {
    /// How the solver ended.
    enum class Status {
        /// An optimal solution was found.
        optimal,
        /// The program has no feasible point.
        infeasible,
        /// The program is unbounded.
        unbounded,
    };
    /// How the solver ended.
    Status status = Status::infeasible;
    /// The optimal point.
    std::vector<double> x;

    /// The optimal value; NaN if there is none.
    double fval = std::numeric_limits<double>::quiet_NaN();
    /// The dual variables of the inequalities.
    std::vector<double> dual_ineq;
    /// The dual variables of the equalities.
    std::vector<double> dual_eq;
    /// At most the cost of every feasible point; -Inf where none is proved.
    double lower = -std::numeric_limits<double>::infinity();
    /// At least the cost of the feasible point x; +Inf where none is proved.
    double upper = std::numeric_limits<double>::infinity();
    /// x meets every row and bound (checked: exactly).
    bool feasible = false;
    /// The program has no feasible point (checked: a Farkas certificate).
    bool empty = false;
};


// The exact check ---------------------------------------------------------------------------------

/// Whether the solver's answers are checked exactly now: "on" and "off" say it, "auto" (the
/// default) checks while this thread's backend (not that of a set's tensors) is lean or a solver of
/// one's own is in force (LinProgSolverScope).
bool linprog_checked();

/// Whether the absolute tolerances of the solver cannot judge the data: a tensor with an entry
/// above 2^40, or one whose largest entry is below 2^-40.
bool linprog_badly_scaled(std::initializer_list<Tensor> data);

/// linprog_checked, and under "auto" also true if badly_scaled.
bool linprog_checked_if(bool badly_scaled);

/// linprog_checked, and under "auto" also for badly scaled data.
bool linprog_checked_for(std::initializer_list<Tensor> data);

/// The setting in force on this thread, "auto", "on" or "off": its innermost LinProgCheckScope,
/// else the process default.
std::string current_linprog_check();

/// The process default, for threads without a LinProgCheckScope: "auto", "on" or "off" (initially
/// $CORACPP_LINPROG_CHECK, else "auto"). Raises Error::wrong_value for any other string.
void set_default_linprog_check(const std::string &check);

/// Sets on this thread whether the solver's answers are checked exactly, until the scope ends.
class LinProgCheckScope {
  public:
    /// "auto", "on" or "off"; raises Error::wrong_value for any other string.
    explicit LinProgCheckScope(const std::string &check);

    /// Restores the setting that was in force before.
    ~LinProgCheckScope();

    /// A scope cannot be copied.
    LinProgCheckScope(const LinProgCheckScope &) = delete;

    /// A scope cannot be assigned.
    LinProgCheckScope &operator=(const LinProgCheckScope &) = delete;

  private:
    signed char previous_;
};


// A solver of one's own ---------------------------------------------------------------------------

/// A solver of linear programs: an answer for each of the costs over the constraints of lp (whose
/// cost f is not used). It sets status, x and the multipliers of the rows, dual_ineq and dual_eq
/// (without them few bounds are proved); fval, lower, upper, feasible and empty are not read.
using LinProgSolver = std::function<std::vector<LinProgResult>(
    const LinProg &lp, const std::vector<std::vector<double>> &costs)>;

/// Sets the solver of this thread until the scope ends. Each answer is checked exactly, and the
/// built-in solver answers where the check does not confirm it, under the check "off", for steps
/// that never check, and on threads that a computation starts.
class LinProgSolverScope {
  public:
    /// The solver; an empty one stands for the built-in solver.
    explicit LinProgSolverScope(LinProgSolver solver);

    /// Restores the solver that was in force before.
    ~LinProgSolverScope();

    /// A scope cannot be copied.
    LinProgSolverScope(const LinProgSolverScope &) = delete;

    /// A scope cannot be assigned.
    LinProgSolverScope &operator=(const LinProgSolverScope &) = delete;

  private:
    LinProgSolver solver_;
    const LinProgSolver *previous_;
};

/// Sets the solver of this thread as LinProgSolverScope, until it is set again; an empty one stands
/// for the built-in solver.
void set_linprog_solver(LinProgSolver solver);


// The scaling -------------------------------------------------------------------------------------

/// The same program with every constraint row whose largest coefficient is outside [1 / keep, keep]
/// times the power of two that brings it into [1, 2), or as near as the row stays exact. The
/// tolerances of the solver are absolute. Its multipliers belong to the scaled rows.
LinProg linprog_scale_rows(LinProg lp, double keep = 1.0);


// The programs ------------------------------------------------------------------------------------

// An unset check: linprog_checked, under "auto" also for data beyond 2^40 or a row below 2^-40

/// The name of a status, "optimal".
std::string to_string(LinProgResult::Status status);

/// The solution of a linear program: the solver's answer for the minimum of lp. With check lower,
/// upper, feasible and empty hold in exact arithmetic, and data that is not finite claims nothing;
/// without it they are the answer.
LinProgResult linprog(const LinProg &lp, std::optional<bool> check = std::nullopt);

/// linprog for each of the costs over the constraints of lp (its cost f is not used), one result
/// per cost; the constraints are prepared (and phase 1 of the simplex method run) once.
std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<std::vector<double>> &costs,
                                   std::optional<bool> check = std::nullopt);

/// linprog for the functions d'(c + G x) of the directions over the program's points: G (row-major)
/// has a row per entry of c and lp.n columns; fval, lower and upper include d'c, and the check
/// reads G'd and d'c exactly, a bound rounded once, outward. Without variables only lower is given.
std::vector<LinProgResult> linprog(const LinProg &lp, const std::vector<double> &G,
                                   const std::vector<double> &c,
                                   const std::vector<std::vector<double>> &directions,
                                   std::optional<bool> check = std::nullopt);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
