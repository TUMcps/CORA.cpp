// linprog - a dense linear program solver (two-phase simplex)
//
// Solves  min f'x  s.t.  Aineq x <= bineq,  Aeq x = beq,  lb <= x <= ub  for the small programs
// of set computations (a few hundred variables); the matrices are row-major on the host.
//
// Syntax:
//           LinProgResult r = linprog(lp);
//           std::vector<LinProgResult> rs = linprog_costs(lp, {f1, f2});
//           std::vector<LinProgCertificate> qs = linprog_certify(lp, {f1, f2});
//           std::vector<LinProgCertificate> as = linprog_certify_affine(lp, G, c, {d1, d2});
//           LinProgCheckScope on("on");
//           LinProgResult r = linprog(linprog_scale_rows(lp));
//
// See also: contDynamics/linear_sys/private/priv_verify_ra_zonotope.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/global/linprog

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <limits>
#include <optional>
#include <string>
#include <vector>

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

/// The outcome: x, fval and the multipliers are only set if the status is Optimal. The multipliers
/// of f'x + lambda'(Aineq x - bineq) + mu'(Aeq x - beq) at the optimal basis: lambda >= 0, mu free.
/// Candidates only, to be checked by weak duality; the multipliers of the bounds are not given.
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
};

/// The minimizer and minimal value of the program, or the reason there is none.
LinProgResult linprog(const LinProg &lp);

/// The programs of lp (its cost f is not used) with each of the costs, one result per cost. The
/// results are those of linprog with that cost; the constraints are prepared (and phase 1 of the
/// simplex method run) once, which the costs share.
std::vector<LinProgResult> linprog_costs(const LinProg &lp,
                                         const std::vector<std::vector<double>> &costs);


// The exact check ---------------------------------------------------------------------------------

/// Whether the solver's answers are checked exactly now: "on" and "off" say it, "auto" (the
/// default) checks while this thread's backend (not that of a set's tensors) is lean.
bool linprog_checked();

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


// The scaling -------------------------------------------------------------------------------------

/// The same program with every constraint row whose largest coefficient is outside [1 / keep, keep]
/// times the power of two that brings it into [1, 2), or as near as the row stays exact. The
/// tolerances of the solver are absolute. Its multipliers belong to the scaled rows.
LinProg linprog_scale_rows(LinProg lp, double keep = 1.0);

/// What an exact check proves of the solver's answer to one cost; each part is absent (false)
/// where the check fails. The values hold of the program in exact arithmetic, whatever the solver
/// answered. Unchecked (linprog_checked), they are the solver's answer within its tolerance.
struct LinProgCertificate {
    /// At most the cost of every feasible point.
    std::optional<double> lower;
    /// At least the cost of the feasible point `point`.
    std::optional<double> upper;
    /// A point that meets every row and bound exactly (the solver's minimizer).
    std::optional<std::vector<double>> point;
    /// The program has no feasible point (a Farkas certificate).
    bool empty = false;
    /// The solver's answer that was checked.
    LinProgResult solved;
};

/// linprog_costs(lp, costs) checked exactly: per cost a lower bound, a feasible point with its
/// upper bound and emptiness, each only where proved; unchecked (linprog_checked), the solver's
/// answer. Nothing is claimed of a program or cost that is not finite (infinite bounds may be).
std::vector<LinProgCertificate> linprog_certify(const LinProg &lp,
                                                const std::vector<std::vector<double>> &costs);

/// The functions d'(c + G x) of the directions over the program's points, checked: G (row-major)
/// has a row per entry of c and lp.n columns; the check is exact, a bound rounded once, outward.
/// Without variables only the lower bound is given.
std::vector<LinProgCertificate>
linprog_certify_affine(const LinProg &lp, const std::vector<double> &G,
                       const std::vector<double> &c,
                       const std::vector<std::vector<double>> &directions);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
