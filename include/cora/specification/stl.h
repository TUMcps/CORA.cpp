// stl - signal temporal logic formulas and their arithmetic, as CORA's stl
//
// A formula of signal temporal logic over the state x of a trace: true, false, a comparison of two
// arithmetic expressions, ~, &, |, until, release, finally, globally and next, with closed time
// windows (CORA's `implies` builds ~a | b and has no node of its own). Both classes are immutable
// values that share their sub-formulas. The syntax and every operation follow CORALean's float
// definitions of STL.Expr and STL.Tree (Specification/STL/), with the numbers and times doubles at
// nearest rounding; CORA's single stl class is split into StlExpr (the arithmetic, never a
// formula) and Stl (the formula), so an operation on the wrong kind cannot be written.
//
// Syntax:
//           auto x = StlExpr::variables("x", 2);   (x1, x2: StlExpr)
//           Stl phi = (x[0] < 5.0) & (x[0] - x[1] >= 0.0).finally(StlInterval(0, 2));
//           Stl psi = phi.until(Stl(true), StlInterval(1, 3));
//
// Operations:
//           the node builders are in stl.cpp (and_, or_, not_, implies, lt, le, gt, ge, plus,
//           minus, times, isequal); the others are one file each in src/specification/stl/
//
// See also: specification/stl_interval.h
//
// References:
//    [1] S. Sankaranarayanan et al. "Falsification of temporal properties of hybrid systems using
//        the cross-entropy method", HSCC 2012.

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/stl.m
// CORA: specification/@stl/and.m
// CORA: specification/@stl/or.m
// CORA: specification/@stl/not.m
// CORA: specification/@stl/implies.m
// CORA: specification/@stl/lt.m
// CORA: specification/@stl/le.m
// CORA: specification/@stl/gt.m
// CORA: specification/@stl/ge.m
// CORA: specification/@stl/plus.m
// CORA: specification/@stl/minus.m
// CORA: specification/@stl/times.m
// CORA: specification/@stl/isequal.m
// CORA: specification/@stl/modelCheckTrace.m
// CORA: specification/@stl/robustness.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

class Stl;
struct StlAccess;

/// A comparison of a predicate: <, <=, >, >= (CORALean's STL.Cmp).
enum class StlCmp {
    /// The comparison <.
    lt,
    /// The comparison <=.
    le,
    /// The comparison >.
    gt,
    /// The comparison >=.
    ge,
};

/// The comparison read from the other side: a < b is b > a.
StlCmp stl_cmp_dual(StlCmp op);

/// The comparison that holds exactly where op does not.
StlCmp stl_cmp_negate(StlCmp op);

/// The names ordered as CORA's getVariables does: shortest first, then alphabetically, each once.
void stl_sort_names(std::vector<std::string> &names);

/// Whether the formula is turned into normal form from an already negation-normal formula
/// (CORA's `nnf` flag of conjunctiveNormalForm and disjunctiveNormalForm).
enum class StlNnf {
    /// Compute the negation normal form.
    compute,
    /// The formula is already in negation normal form.
    given,
};

/// The kinds of an arithmetic expression node.
enum class StlExprKind {
    /// A variable.
    variable,
    /// A number.
    number,
    /// A sum.
    add,
    /// A difference.
    sub,
    /// A product.
    mul,
    /// A power.
    pow,
};

/// An arithmetic expression over the state: a variable x(i), a number, and sums, differences,
/// products and integer powers of them (CORALean's STL.Expr). A number converts to an expression.
class StlExpr {
  public:
    /// The number c (CORA: a numeric operand).
    StlExpr(double c = 0.0);

    /// The variable of that name and 0-based index (CORA names the i-th of stl('x', n) x<i+1>).
    static StlExpr variable(const std::string &name, int64_t index);

    /// The n variables name1, ..., namen (CORA's stl(name, n)); Error::wrong_input_in_constructor
    /// for an empty name or n < 1.
    static std::vector<StlExpr> variables(const std::string &name, int64_t n);


    // Inspection ----------------------------------------------------------------------------------

    /// The kind of the expression.
    StlExprKind kind() const;

    /// The value of a number.
    double value() const;

    /// The name of a variable, e.g. "x2", and its 0-based index.
    const std::string &name() const;

    /// The index of the variable.
    int64_t index() const;

    /// The operands of a sum, difference or product, the base of a power.
    StlExpr left() const;

    /// The right operand of the expression.
    StlExpr right() const;

    /// The exponent of a power.
    int64_t exponent() const;

    /// The names of the variables in the expression, as getVariables orders them.
    std::vector<std::string> variable_names() const;

    /// Whether the expression is built from variables and numbers by sums, differences and
    /// products with a number (the predicate is then linear, CORA's isLinearPredicate).
    bool is_linear() const;


    // Arithmetic ----------------------------------------------------------------------------------

    /// The sum of two expressions; a numeric left operand moves to the right.
    StlExpr plus(const StlExpr &other) const;

    /// The difference, the operands in the given order.
    StlExpr minus(const StlExpr &other) const;

    /// The product, the numeric operand first (if both are expressions, the right one first).
    StlExpr times(const StlExpr &other) const;

    /// The power with the integer exponent k; Error::not_supported for a non-integer exponent.
    StlExpr power(double k) const;

    // Comparisons: the formula `this op other` ----------------------------------------------------

    /// A number on the right stays there; one on the left swaps sides (dual comparison); two
    /// expressions become `this - other op 0`.
    Stl lt(const StlExpr &other) const;

    /// The formula that the expression is less than or equal to another expression.
    Stl le(const StlExpr &other) const;

    /// The formula that the expression is greater than another expression.
    Stl gt(const StlExpr &other) const;

    /// The formula that the expression is greater than or equal to another expression.
    Stl ge(const StlExpr &other) const;

    /// Same structure; sums and products compare up to the order of their operands.
    bool isequal(const StlExpr &other) const;

    /// "x1 + 2*x2", CORA's display of the expression.
    std::string to_string() const;

  private:
    struct Node;
    friend struct StlAccess;
    std::shared_ptr<const Node> node_;
    explicit StlExpr(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
    friend class Stl;
};

/// The kinds of a formula node.
enum class StlKind {
    /// The formula true.
    true_,
    /// The formula false.
    false_,
    /// A comparison of two expressions.
    comparison,
    /// A negation.
    not_,
    /// A conjunction.
    and_,
    /// A disjunction.
    or_,
    /// An until.
    until,
    /// A release.
    release,
    /// A finally.
    finally,
    /// A globally.
    globally,
    /// A next.
    next
};

/// The times of the atomic formulas of an identified formula (CORA's getTimes): entry id - 1 holds
/// the times formula number id is looked at, as points or as time intervals; both lists have the
/// same length.
struct StlTimes {
    /// The time intervals of the formula.
    std::vector<std::vector<StlInterval>> time_int;
    /// The time points of the formula.
    std::vector<std::vector<double>> time_point;
};

/// A formula of signal temporal logic (CORALean's STL.Tree).
class Stl {
  public:
    /// The formula true or false (CORA's stl(true), stl(false)).
    explicit Stl(bool value);


    // Construction --------------------------------------------------------------------------------

    /// The comparison `e1 op e2` with the sides arranged as lt, le, gt, ge do (CORA's lt.m).
    static Stl compare(StlCmp op, const StlExpr &e1, const StlExpr &e2);

    /// ~this, this & other, this | other, ~this | other.
    Stl not_() const;

    /// The conjunction with another formula.
    Stl and_(const Stl &other) const;

    /// The disjunction with another formula.
    Stl or_(const Stl &other) const;

    /// The implication of another formula.
    Stl implies(const Stl &other) const;

    /// X[a] this: this holds a time units later (a >= 0 and not NaN, else
    /// Error::wrong_input_in_constructor).
    Stl next(double a) const;

    /// F[time] this, G[time] this, this U[time] other, this R[time] other; the window must not be
    /// empty (Error::wrong_value), its ends' openness is ignored as CORALean does.
    Stl finally(const StlInterval &time) const;

    /// The formula that holds globally over a time interval.
    Stl globally(const StlInterval &time) const;

    /// The formula that holds until another formula, over a time interval.
    Stl until(const Stl &other, const StlInterval &time) const;

    /// The formula that releases another formula, over a time interval.
    Stl release(const Stl &other, const StlInterval &time) const;

    /// The same formula carrying the identifier id (CORA's id of an atomic sub-formula).
    Stl with_id(int64_t id) const;


    // Inspection ----------------------------------------------------------------------------------

    /// The kind of the formula.
    StlKind kind() const;

    /// The operand of ~, finally, globally, next; the left operand of and, or, until, release.
    Stl lhs() const;

    /// The right operand of the formula.
    Stl rhs() const;

    /// The sides and the comparison of a comparison node.
    StlExpr expr_lhs() const;

    /// The right expression of the comparison.
    StlExpr expr_rhs() const;

    /// The comparison of the formula.
    StlCmp cmp() const;

    /// The window of a temporal operator (a point for next); from() and to() are its bounds.
    const StlInterval &interval() const;

    /// The start of the time interval.
    double from() const;

    /// The end of the time interval.
    double to() const;

    /// Whether a temporal operator occurs in the formula.
    bool temporal() const;

    /// The identifier of an atomic sub-formula (0 for none).
    int64_t id() const;


    // Operations ----------------------------------------------------------------------------------

    /// Same structure; and, or and comparisons' operands compare as isequal of CORA, window bounds
    /// by value (identifiers are ignored).
    bool isequal(const Stl &other) const;

    /// The names of the variables in the formula, shortest name first, then alphabetically.
    std::vector<std::string> get_variables() const;

    /// The times at which the identified atomic sub-formulas are evaluated.
    StlTimes get_times() const;

    /// The latest and the earliest time the formula looks at.
    double maximum_time() const;

    /// The smallest time at which the formula can be decided.
    double minimum_time() const;

    /// Only until and the logic: release, finally, globally and next rewritten.
    Stl desugar() const;

    /// Negations only at atomic formulas, which negate into the comparison that fails.
    Stl negation_normal_form() const;

    /// The formula without true and false under the logic and temporal operators.
    Stl eliminate_true_false() const;

    /// The conjunctive and the disjunctive normal form over the maximal non-logic parts.
    Stl conjunctive_normal_form(StlNnf nnf = StlNnf::compute) const;

    /// The disjunctive normal form of the formula.
    Stl disjunctive_normal_form(StlNnf nnf = StlNnf::compute) const;

    /// The formula with its non-temporal sub-formulas numbered 1, 2, ... left to right, and the
    /// numbered sub-formulas.
    std::pair<Stl, std::vector<Stl>> assign_identifiers() const;

    /// Nested next operators merged and pushed through temporal & and |.
    Stl combine_next() const;

    /// The conjuncts ("cnf") or the disjuncts ("dnf") of the formula; Error::wrong_value for
    /// another type.
    std::vector<Stl> get_clauses(const std::string &type = "cnf") const;

    /// Whether the formula is a conjunction of comparisons; and whether those are linear.
    bool is_predicate() const;

    /// Whether the formula is a linear predicate.
    bool is_linear_predicate() const;

    /// Whether the uniformly sampled trace satisfies the formula at its first time: x is (m, n),
    /// one state per row (column k holds the k-th variable), t the m times. Not uniform:
    /// Error::not_supported.
    bool model_check_trace(const Tensor &x, const std::vector<double> &t) const;

    /// The robustness of the trace (CORA's robustness on x, t): positive if it satisfies the
    /// formula, negative if not, the distance of the predicates' states to the boundary
    /// at best; a trace not uniformly sampled is interpolated linearly.
    double robustness(const Tensor &x, const std::vector<double> &t) const;

    /// CORA's display: "(x1 < 5 & F[0, 2](x2 >= 0))".
    std::string to_string() const;

    /// Whether two formulas are equal.
    bool operator==(const Stl &other) const { return isequal(other); }

    /// Whether two formulas differ.
    bool operator!=(const Stl &other) const { return !isequal(other); }

  private:
    struct Node;
    friend struct StlAccess;
    std::shared_ptr<const Node> node_;
    explicit Stl(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
};


// Operators ---------------------------------------------------------------------------------------

/// The sum of two expressions.
StlExpr operator+(const StlExpr &a, const StlExpr &b);

/// The difference of two expressions.
StlExpr operator-(const StlExpr &a, const StlExpr &b);

/// The product of two expressions.
StlExpr operator*(const StlExpr &a, const StlExpr &b);

/// The formula that the first expression is less than the second.
Stl operator<(const StlExpr &a, const StlExpr &b);

/// The formula that the first expression is less than or equal to the second.
Stl operator<=(const StlExpr &a, const StlExpr &b);

/// The formula that the first expression is greater than the second.
Stl operator>(const StlExpr &a, const StlExpr &b);

/// The formula that the first expression is greater than or equal to the second.
Stl operator>=(const StlExpr &a, const StlExpr &b);

/// The conjunction of two formulas.
Stl operator&(const Stl &a, const Stl &b);

/// The disjunction of two formulas.
Stl operator|(const Stl &a, const Stl &b);

/// The negation of a formula.
Stl operator~(const Stl &a);

/// Prints an expression.
std::ostream &operator<<(std::ostream &os, const StlExpr &e);

/// Prints a formula.
std::ostream &operator<<(std::ostream &os, const Stl &phi);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
