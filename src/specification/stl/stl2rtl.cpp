// stl2rtl - the formula of reachset temporal logic of a formula of signal temporal logic
//
// The formula is taken to sampled time of step dt (sampled_time, unless it is in sampled time
// already), its nested next operators are combined (combine_next) and it is put into conjunctive
// normal form, the form of Eq. (16) of Roehm et al. [1]. Each clause becomes a disjunction of
// formulas X[a] A(phi) by [1, Lemma 2]: its disjuncts are grouped by the step a of their next
// (none: a = 0); in a group, the operands rho of F[0, 1] are joined into one disjunction, read on
// the set over step a (X[a + 1/2] A(rho)), every operand psi of G[0, 1] becomes X[a + 1/2] A(psi |
// rho), and every non-temporal disjunct phi becomes X[a] A(phi), read on the set at time point a.
// The result is the conjunction of the clauses, and the clauses themselves. The normal form grows
// exponentially with the nesting of the formula: above kMaxClauses clauses it raises
// Error::not_supported. Raises Error::wrong_value for a dt that is not positive and finite.
//
// Syntax:
//           [psi, clauses] = phi.stl2rtl(dt);
//           [psi, clauses] = phi.stl2rtl(dt, is_sampled);
//
// Inputs:
//           phi - a formula
//           dt - the time step of the reachable sets, positive and finite
//           is_sampled - whether phi is in sampled time already; optional, default: false
//
// Outputs:
//           psi - the formula of reachset temporal logic
//           clauses - the conjuncts of psi, each the list of its disjuncts X[a] A(phi)
//
// See also: sampled_time, rtl.h, model_check_reach_set
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/stl2rtl.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Size Limit ----------------------------------------------------------------------------------

/// The most clauses of the conjunctive normal form that is built.
constexpr double kMaxClauses = 1e5;

/// The number of clauses of the conjunctive normal form of a formula in negation normal form, an
/// upper bound: a conjunction adds the clauses of its operands, a disjunction multiplies them.
double aux_cnf_size(const Stl &phi) {
    switch (phi.kind()) {
    case StlKind::and_:
        return aux_cnf_size(phi.lhs()) + aux_cnf_size(phi.rhs());
    case StlKind::or_:
        return aux_cnf_size(phi.lhs()) * aux_cnf_size(phi.rhs());
    case StlKind::next:
        return aux_cnf_size(phi.lhs());
    default:
        return 1;
    }
}


// The Conversion ----------------------------------------------------------------------------------

/// The disjuncts of a clause grouped by the step of their next (0 without one), the next removed.
std::map<int64_t, std::vector<Stl>> aux_groups(const Stl &clause) {
    std::map<int64_t, std::vector<Stl>> groups;
    for (const Stl &d : clause.get_clauses("dnf")) {
        if (d.kind() == StlKind::next) {
            groups[std::llround(d.from())].push_back(d.lhs());
        } else {
            groups[0].push_back(d);
        }
    }
    return groups;
}

/// The disjunction of two formulas, where the first may be none.
Stl aux_or(const std::optional<Stl> &a, const Stl &b) { return a ? *a | b : b; }

/// The disjuncts X[a] A(phi) of one group of step a ([1, Lemma 2]).
void aux_group(const std::vector<Stl> &group, double a, std::vector<Rtl> &out) {
    // the operands of finally joined; those of globally and the rest one by one
    std::optional<Stl> rho;
    std::vector<Stl> glob, rest;
    for (const Stl &d : group) {
        if (d.kind() == StlKind::finally) {
            rho = aux_or(rho, d.lhs());
        } else if (d.kind() == StlKind::globally) {
            glob.push_back(d.lhs());
        } else {
            rest.push_back(d);
        }
    }
    // finally and globally read the set over the step, the rest the set at the time point
    if (rho) {
        out.push_back(Rtl(*rho).next(a + 0.5));
    }
    for (const Stl &g : glob) {
        out.push_back(Rtl(rho ? g | *rho : g).next(a + 0.5));
    }
    for (const Stl &d : rest) {
        out.push_back(Rtl(d).next(a));
    }
}

/// The disjuncts of a clause, group by group in the order of their steps.
std::vector<Rtl> aux_convert_clause(const Stl &clause) {
    std::vector<Rtl> out;
    for (const auto &[a, group] : aux_groups(clause)) {
        aux_group(group, static_cast<double>(a), out);
    }
    return out;
}

/// The clauses of a formula in conjunctive normal form, each converted.
std::vector<std::vector<Rtl>> aux_convert(const Stl &cnf) {
    std::vector<std::vector<Rtl>> clauses;
    for (const Stl &clause : cnf.get_clauses("cnf")) {
        clauses.push_back(aux_convert_clause(clause));
    }
    return clauses;
}

/// Raises if the normal form of a formula would have more than kMaxClauses clauses.
void aux_check_size(const Stl &phi) {
    const double n = aux_cnf_size(phi);
    if (n > kMaxClauses) {
        std::ostringstream msg;
        msg << std::setprecision(3) << "the conjunctive normal form of the formula in sampled time "
            << "has up to " << n << " clauses, more than " << kMaxClauses
            << "; use a larger time step or a less nested formula";
        CORA_FAIL(Error::not_supported, msg.str());
    }
}

/// The conjunction of the clauses, each the disjunction of its disjuncts.
Rtl aux_conjunction(const std::vector<std::vector<Rtl>> &clauses) {
    std::optional<Rtl> res;
    for (const std::vector<Rtl> &clause : clauses) {
        std::optional<Rtl> any;
        for (const Rtl &d : clause) {
            any = any ? *any | d : d;
        }
        if (any) {
            res = res ? *res & *any : *any;
        }
    }
    return res ? *res : Rtl(Stl(true));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the time step is not positive and finite.
void aux_check_inputs(double dt) {
    if (!(dt > 0 && std::isfinite(dt))) {
        CORA_FAIL(Error::wrong_value,
                  "the time step must be positive and finite, got " + std::to_string(dt));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Rtl, std::vector<std::vector<Rtl>>> Stl::stl2rtl(double dt, bool is_sampled) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dt);
    }

    // 1. sampled time of step dt (Sec. 4.2 of [1])
    const Stl sampled = is_sampled ? *this : sampled_time(dt);
    // 2. next combined, and the normal form not too large
    const Stl combined = sampled.combine_next();
    aux_check_size(combined.negation_normal_form());
    // 3. the form of Eq. (16) of [1]: conjunctive normal form, each clause by [1, Lemma 2]
    const std::vector<std::vector<Rtl>> clauses = aux_convert(combined.conjunctive_normal_form());
    // 4. the conjunction of the clauses, and the clauses
    return {aux_conjunction(clauses), clauses};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
