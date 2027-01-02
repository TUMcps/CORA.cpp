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
//           Stl phi = Stl::proposition(name, ap);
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
//           name - the name of a variable, the stem of n variables name1, ..., namen, or the name
//             of an atomic proposition; not empty
//           index - the 0-based index of the state component the variable stands for
//           n - the number of variables, at least 1 (otherwise Error::wrong_input_in_constructor)
//           a - an expression
//           b - an expression
//           k - the exponent of a power, an integer (otherwise Error::not_supported)
//           value - true or false, the formula that always or never holds
//           ap - an atomic proposition, the set of states in which it holds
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
// Last update:   30-December-2026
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
// CORA: specification/@stl/gradientRobustness.m
// CORALean: Specification/STL/STL.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/milinprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

class Rtl;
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

/// What is known of the identified predicates of a formula (assign_identifiers) over the steps of
/// a reachable set: row id - 1, column k is the value of predicate id at step k (false_, true_, or
/// unknown when the set decides nothing).
using PredicateTable = std::vector<std::vector<Kleene>>;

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
    /// An elementary function of the left operand: sin, cos, tan, exp, sqrt, log, asin, acos,
    /// atan, sinh, cosh or tanh, named by name().
    fun,
};

/// An arithmetic expression over the state: a variable x(i), a number, and sums, differences,
/// products, integer powers and elementary functions of them. A number converts to an expression.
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

    /// The name of a variable, e.g. "x2", or of the function of a fun node, e.g. "sin".
    const std::string &name() const;

    /// The index of the variable.
    int64_t index() const;

    /// The operands of a sum, difference or product, the base of a power, the argument of a
    /// function.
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

    /// The elementary function op (sin, cos, tan, exp, sqrt, log, asin, acos, atan, sinh, cosh or
    /// tanh) of the expression; Error::wrong_value for another name.
    StlExpr apply(const std::string &op) const;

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
    /// An atomic proposition: a named set of states.
    proposition,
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

/// The robustness of a formula as a mixed-integer program (robustness_encoding_milp).
struct StlMilp {
    /// The constraints and integer variables; the cost is zero.
    MiLinProg program;
    /// The variable of component i at sample k: states[k][i].
    std::vector<std::vector<int>> states;
    /// The variable that equals the robustness.
    int robustness = -1;
    /// The names of the state components, the columns of a trace.
    std::vector<std::string> variables;
    /// The sample times.
    std::vector<double> t;
};

/// A formula of signal temporal logic.
class Stl {
  public:
    /// The formula true or false.
    explicit Stl(bool value);


    // Construction --------------------------------------------------------------------------------

    /// The comparison `e1 op e2` with the sides arranged as lt, le, gt, ge do.
    static Stl compare(StlCmp op, const StlExpr &e1, const StlExpr &e2);

    /// The atomic proposition ap under the name `name`, which other formulas and the signals of
    /// the analyzers refer to it by; Error::wrong_input_in_constructor for an empty name.
    static Stl proposition(const std::string &name, const AtomicProposition &ap);

    /// The formula that the state x (one expression per coordinate) lies in S: polytope2stl of
    /// its polytope for an interval, zonotope, polytope, constrained zonotope or zonotope bundle.
    static Stl in(const std::vector<StlExpr> &x, const sets::Set &S);

    /// The conjunction of the rows A(i,:) x <= b(i) of P, over the nonzero entries of each row.
    static Stl polytope2stl(const std::vector<StlExpr> &x, const sets::Polytope &P);

    /// A random formula over x1..xn: nr_operators random predicates combined by nr_operators
    /// random operators, windows within final_time (multiples of time_step if given), predicates
    /// switching inside domain if given; nested_ops bounds the nesting of temporal operators.
    static Stl generate_random(Rng &rng, std::optional<int64_t> dimension = std::nullopt,
                               std::optional<int64_t> nr_operators = std::nullopt,
                               std::optional<int64_t> nested_ops = std::nullopt,
                               std::optional<double> final_time = std::nullopt,
                               std::optional<double> time_step = std::nullopt,
                               const std::optional<sets::Interval> &domain = std::nullopt);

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

    /// The formula that holds until another formula, over a time interval. Half-open in every
    /// method: the other formula at a time of the window, this one before it, not at it
    /// (docs/cora-differences.md, "The until").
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

    /// The name of an atomic proposition.
    const std::string &name() const;

    /// The atomic proposition of a proposition node.
    const AtomicProposition &atomic_proposition() const;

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

    /// The formula with every comparison replaced by the atomic proposition of its set
    /// (convert2set), named by its text, and these propositions by name.
    std::pair<Stl, std::map<std::string, AtomicProposition>> combine_atomic_propositions() const;

    /// The windows moved to multiples of dt: until and finally shrink to them, release and
    /// globally grow, and a next between two multiples becomes a globally over both.
    Stl consistent_time_step(double dt) const;

    /// The set of the states that satisfy a predicate: the polytope of its rows if all
    /// comparisons are linear, else the level set; Error::not_supported for no predicate.
    sets::Set convert2set() const;

    /// The identified predicates replaced by true or false where the tables of the time-interval
    /// and the time-point steps decide them (time_point default: unknown everywhere).
    Stl eval_predicates(const PredicateTable &time_int,
                        const PredicateTable &time_point = {}) const;

    /// The Kleene signal of the desugared formula on [0, dur] from the signals of its
    /// propositions, each of duration at least dur + maximum_time().
    FiniteSignal<Kleene>
    evaluate_signal(double dur, const std::map<std::string, FiniteSignal<Kleene>> &signals) const;

    /// The Boolean signal of the desugared formula from Boolean signals of its propositions.
    FiniteSignal<bool>
    evaluate_signal(double dur, const std::map<std::string, FiniteSignal<bool>> &signals) const;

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

    /// The times at which the value of each proposition matters for the formula over the times
    /// of dom: val "any", or "true" ("false") for the times at which it occurs un-negated
    /// (negated); the signals have the duration sup(dom) + maximum_time().
    std::map<std::string, FiniteSignal<bool>> masks(const StlInterval &dom = StlInterval(0.0),
                                                    const std::string &val = "any") const;

    /// Whether the reachable set satisfies the formula: method "rtl" (Roehm et al., the default),
    /// "signals" (three-valued signals), "incremental" (four-valued, online) or "sampledTime"
    /// (predicates decided per step); false if it is not shown.
    template <class S>
    bool model_check_reach_set(const dynamics::ReachSet<S> &R,
                               const std::string &method = "rtl") const;

    /// Whether every branch of the reachable sets of a hybrid automaton satisfies the formula, by
    /// method "signals" (the other methods need a single branch).
    template <class S>
    bool model_check_reach_set(const std::vector<dynamics::ReachSet<S>> &R,
                               const std::string &method = "signals") const;

    /// Whether the uniformly sampled trace x (m, n) at the times t satisfies the formula at its
    /// first time. A window is read over the samples alone: over none, globally holds, also past
    /// the end of a short trace. Not uniform: Error::not_supported; NaN: reach_set_explosion.
    bool model_check_trace(const Tensor &x, const std::vector<double> &t) const;

    /// The robustness of the trace x at the times t: positive if it satisfies the
    /// formula, negative if not, the distance of the predicates' states to the boundary
    /// at best; a trace not uniformly sampled is interpolated linearly.
    double robustness(const Tensor &x, const std::vector<double> &t) const;

    /// The smooth robustness of the trace x at the times t and its gradient (m, n) with respect
    /// to the states: least and greatest values are replaced by softmin and softmax.
    std::pair<double, Tensor> gradient_robustness(const Tensor &x,
                                                  const std::vector<double> &t) const;

    /// The robustness on the samples x(k dt) as mixed-integer rows with the big-M constant M:
    /// that of robustness on the trace, the largest row violation in place of the distance to an
    /// unsafe set of several rows.
    StlMilp robustness_encoding_milp(double dt, double M = 1000) const;

    /// The sampled-time formula of step dt: windows scaled to steps and rewritten (Roehm et al.,
    /// Lemma 4 and Table 1) to next and windows [0, 1]; predicates that the tables decide become
    /// true or false.
    Stl sampled_time(double dt, StlNnf nnf = StlNnf::compute, const PredicateTable &time_int = {},
                     const PredicateTable &time_point = {}) const;

    /// The formula of reachset temporal logic of step dt (Roehm et al., Lemma 2), and its
    /// conjunction of clauses, each a list of disjuncts next(all(phi), time).
    std::pair<Rtl, std::vector<std::vector<Rtl>>> stl2rtl(double dt, bool is_sampled = false) const;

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
