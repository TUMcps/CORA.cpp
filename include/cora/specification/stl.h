// stl - signal temporal logic formulas and their arithmetic
//
//           phi = e1 op e2 | ~phi | phi & phi | phi | phi | X[a] phi | O[I] phi | phi O[I] phi
//
// A formula of signal temporal logic over the state x of a trace: true, false, the comparison of
// two arithmetic expressions (sums, differences, products and integer powers of variables and
// numbers) and the operators ~, &, |, next X, finally F, globally G (O[I] phi) and until U, release
// R (phi O[I] phi), with time windows I (the openness of their ends is ignored). implies builds ~a
// | b and has no node of its own. Both classes are immutable values that share their sub-formulas.
// StlExpr is the arithmetic and never a formula, Stl the formula, so an operation on the wrong kind
// cannot be written.
//
// Syntax:
//           StlExpr e(c);
//           StlExpr e = StlExpr::variable(name, index);
//           std::vector<StlExpr> x = StlExpr::variables(name, n);
//           StlExpr e = a + b;
//           StlExpr e = a - b;
//           StlExpr e = a * b;
//           StlExpr e = a.power(k);
//           Stl phi(value);
//           Stl phi = Stl::compare(op, a, b);
//           Stl phi = a < b;
//           Stl phi = a <= b;
//           Stl phi = a > b;
//           Stl phi = a >= b;
//           Stl phi = ~psi;
//           Stl phi = psi & chi;
//           Stl phi = psi | chi;
//           Stl phi = psi.implies(chi);
//           Stl phi = psi.next(delay);
//           Stl phi = psi.finally(time);
//           Stl phi = psi.globally(time);
//           Stl phi = psi.until(chi, time);
//           Stl phi = psi.release(chi, time);
//
// Inputs:
//           c - a number, the value of the expression
//           name - the name of a variable, or the stem of n variables name1, ..., namen; not empty
//           index - the 0-based index of the state component the variable stands for
//           n - the number of variables, at least 1 (otherwise Error::wrong_input_in_constructor)
//           a - an expression
//           b - an expression
//           k - the exponent of a power, an integer (otherwise Error::not_supported)
//           value - true or false, the formula that always or never holds
//           op - the comparison:
//             StlCmp::lt   <
//             StlCmp::le   <=
//             StlCmp::gt   >
//             StlCmp::ge   >=
//           psi - a formula
//           chi - a formula
//           delay - the time to wait, non-negative, not NaN (otherwise
//             Error::wrong_input_in_constructor)
//           time - the time window of the operator, not empty (otherwise Error::wrong_value)
//
// Outputs:
//           e - the expression
//           x - the n variables, the i-th of index i - 1
//           phi - the formula; a comparison with a number on the right keeps its sides, one with a
//             number on the left swaps them (dual comparison), two expressions become a - b op 0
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
// CORALean: Specification/STL/STL.lean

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

/// A comparison of a predicate: <, <=, >, >=.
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

/// The names ordered shortest first, then alphabetically, each once.
void stl_sort_names(std::vector<std::string> &names);

/// Whether a normal form starts from the formula as it is or from one that is in negation normal
/// form already (the flag of conjunctive_normal_form and disjunctive_normal_form).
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
/// products and integer powers of them. A number converts to an expression.
class StlExpr {
  public:
    /// The number c.
    StlExpr(double c = 0.0);

    /// The variable of that name and 0-based index.
    static StlExpr variable(const std::string &name, int64_t index);

    /// The n variables name1, ..., namen; Error::wrong_input_in_constructor for an empty name or
    /// n < 1.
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
    /// products with a number (a predicate of such expressions is linear).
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

    /// The text of the expression, e.g. "x1 + 2*x2".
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

/// The times of the atomic formulas of an identified formula: entry id - 1 holds the times that
/// formula number id is looked at, as points or as time intervals; both lists have the same length.
struct StlTimes {
    /// The time intervals of the formula.
    std::vector<std::vector<StlInterval>> time_int;
    /// The time points of the formula.
    std::vector<std::vector<double>> time_point;
};

/// A formula of signal temporal logic.
class Stl {
  public:
    /// The formula true or false.
    explicit Stl(bool value);


    // Construction --------------------------------------------------------------------------------

    /// The comparison `e1 op e2` with the sides arranged as lt, le, gt, ge do.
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
    /// empty (Error::wrong_value), the openness of its ends is ignored.
    Stl finally(const StlInterval &time) const;

    /// The formula that holds globally over a time interval.
    Stl globally(const StlInterval &time) const;

    /// The formula that holds until another formula, over a time interval.
    Stl until(const Stl &other, const StlInterval &time) const;

    /// The formula that releases another formula, over a time interval.
    Stl release(const Stl &other, const StlInterval &time) const;

    /// The same formula carrying the identifier id of an atomic sub-formula.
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

    /// Same structure; the operands of and and or compare in either order, window bounds by value
    /// (identifiers are ignored).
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

    /// The robustness of the trace x at the times t: positive if it satisfies the
    /// formula, negative if not, the distance of the predicates' states to the boundary
    /// at best; a trace not uniformly sampled is interpolated linearly.
    double robustness(const Tensor &x, const std::vector<double> &t) const;

    /// The text of the formula, e.g. "((x1 < 5) & F[0, 2](x2 >= 0))".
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
