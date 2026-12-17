// rtl - formulas of reachset temporal logic
//
//           psi = A phi | psi & psi | psi | psi | X[a] psi
//
// A formula of reachset temporal logic (Roehm et al. [1], Def. 2) holds of a sequence of reachable
// sets: A phi (all) holds if every state of the first set satisfies the non-temporal formula phi,
// & and | combine, and X[a] shifts by a steps. A whole a reads the set at the time point a, a + 1/2
// the set over the step from a to a + 1, so a must be a multiple of 1/2. stl2rtl of an Stl formula
// builds these formulas. The class is an immutable value that shares its sub-formulas; the
// operators & and | name and_ and or_.
//
// Syntax:
//           Rtl psi(phi);
//           Rtl psi = chi.and_(omega);
//           Rtl psi = chi.or_(omega);
//           Rtl psi = chi.next(a);
//
// Inputs:
//           phi - a formula of signal temporal logic, read on every state of a set
//           chi - a formula of reachset temporal logic
//           omega - a formula of reachset temporal logic
//           a - the shift in steps, a multiple of 1/2 (otherwise Error::wrong_value)
//
// Outputs:
//           psi - the formula
//
// See also: stl.h
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/rtl.m
// CORALean: Specification/Rtl/Rtl.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include <iosfwd>
#include <memory>
#include <string>
#include <utility>

namespace cora::specification {

/// The kinds of a node of a formula of reachset temporal logic.
enum class RtlKind {
    /// A ϕ: every state of the set satisfies the formula.
    all,
    /// A conjunction.
    and_,
    /// A disjunction.
    or_,
    /// A shift by a number of steps.
    next,
};

/// A formula of reachset temporal logic.
class Rtl {
  public:
    // Construction --------------------------------------------------------------------------------

    /// A phi: every state of the set satisfies the formula phi.
    explicit Rtl(const Stl &phi);


    // Basic ---------------------------------------------------------------------------------------

    /// The kind of the formula.
    RtlKind kind() const;

    /// The formula of signal temporal logic of an all node.
    const Stl &formula() const;

    /// The operand of next, the left operand of and and or.
    Rtl lhs() const;

    /// The right operand of and and or.
    Rtl rhs() const;

    /// The shift of a next node in steps.
    double time() const;


    // Operators -----------------------------------------------------------------------------------

    /// The conjunction with another formula.
    Rtl operator&(const Rtl &other) const;

    /// The disjunction with another formula.
    Rtl operator|(const Rtl &other) const;


    // Operations ----------------------------------------------------------------------------------

    /// The conjunction with another formula.
    Rtl and_(const Rtl &other) const;

    /// X[a] this: the formula a steps later; a must be a multiple of 1/2 (Error::wrong_value).
    Rtl next(double a) const;

    /// The disjunction with another formula.
    Rtl or_(const Rtl &other) const;

    /// The text of the formula, e.g. "(X[0.5](A(x1 < 5)) & A(x2 > 0))".
    std::string to_string() const;

  private:
    struct Node;
    std::shared_ptr<const Node> node_;
    explicit Rtl(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
};

/// Prints a formula.
std::ostream &operator<<(std::ostream &os, const Rtl &psi);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
