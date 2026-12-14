// registry - the binary operations between set classes: one table of (class, class) -> function
//
// plus, intersect, unite, convex_hull, cart_prod, contains, is_intersecting and isequal between
// two sets of any classes go through one table indexed by the two class ids: an O(1) lookup, no
// string compare and no dynamic_cast. A commutative operation is stored once, the class of lower
// precedence first, and its operands are swapped to match; a pair that is not in the table
// raises Error::noops naming both classes. binary_pairs() lists the table, for the documentation
// of which pairs work. Classes defined outside the library (Python subclasses) register their pairs
// at run time by class name; those are looked up only when the table has no entry.
//
// Syntax:
//           Set S = plus(Z, I);
//           Set S = Set(Z) + Set(I);
//           bool b = contains(S1, S2, tol);
//           bool same = (Set(Z) == Set(I));
//           std::vector<BinaryPair> pairs = binary_pairs();
//           register_binary(BinaryOp::plus, "Ball", "Zonotope", f);
//
// Inputs:
//           Z - a zonotope
//           I - an interval
//           S1 - a set
//           S2 - a set of the dimension of S1
//           tol - how far apart the sets may be, the repository tolerance if not given
//           f - the function of the pair: a Set or a bool of the two operands (and tol)
//
// Outputs:
//           S - the result of the entry for the classes of the operands
//           b - whether S1 contains S2
//           same - whether the two sets are equal
//           pairs - the operation and the two class names of every implemented pair
//
// See also: sets/set.h, sets/cont_set/cont_set.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   03-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/reorder.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include <functional>
#include <optional>
#include <source_location>
#include <string>
#include <vector>

namespace cora::sets {
// The Table ---------------------------------------------------------------------------------------

/// The binary operations of the table.
enum class BinaryOp : unsigned char {
    /// The Minkowski sum of two sets.
    plus,
    /// The intersection of two sets.
    intersect,
    /// The union of two sets.
    unite,
    /// The convex hull of two sets.
    convex_hull,
    /// The Cartesian product of two sets.
    cart_prod,
    /// Whether the first set contains the second.
    contains,
    /// Whether two sets intersect.
    is_intersecting,
    /// Whether two sets are equal.
    isequal,
    /// The number of operations; not an operation.
    count,
};

/// The name of the operation, as the functions are called ("plus", "intersect", ...).
const char *binary_op_name(BinaryOp op) noexcept;

/// Whether op(A, B) = op(B, A), so that one order is stored and the other swapped.
constexpr bool is_commutative(BinaryOp op) noexcept {
    return op != BinaryOp::cart_prod && op != BinaryOp::contains;
}

/// One entry of the table: op is implemented for the classes (left, right); `custom` if it was
/// registered at run time (from Python).
struct BinaryPair {
    /// The operation of the entry.
    BinaryOp op;
    /// The class of the left operand.
    std::string left;
    /// The class of the right operand.
    std::string right;
    /// Whether a class defined outside the library registered the entry.
    bool custom = false;
};

/// The entries of the table, by operation, then class; then those registered at run time.
std::vector<BinaryPair> binary_pairs();

/// The operation of a name ("plus", "intersect", ...); an Error for an unknown name.
BinaryOp binary_op(const std::string &name);

/// Implementations for classes the table does not know (a Python subclass), by class name; the
/// table is asked first, so a registered pair never slows down a built-in one.
using SetFunction = std::function<Set(const ContSet &S1, const ContSet &S2)>;

/// A function that decides a predicate of two sets within a tolerance.
using PredicateFunction = std::function<bool(const ContSet &S1, const ContSet &S2, Tol tol)>;

/// Registers the function f for the operation op on the classes left and right.
void register_binary(BinaryOp op, const std::string &left, const std::string &right, SetFunction f);

/// Registers a predicate for the operation op on the classes left and right.
void register_binary(BinaryOp op, const std::string &left, const std::string &right,
                     PredicateFunction f);


// The Operations ----------------------------------------------------------------------------------

/// The Minkowski sum S1 + S2, in the class of the operand of lower precedence.
Set plus(const ContSet &S1, const ContSet &S2);

/// The intersection of S1 and S2.
Set intersect(const ContSet &S1, const ContSet &S2);

/// A set that encloses the union of S1 and S2.
Set unite(const ContSet &S1, const ContSet &S2);

/// A set that encloses the convex hull of S1 and S2.
Set convex_hull(const ContSet &S1, const ContSet &S2);

/// The Cartesian product {(x, y) | x in S1, y in S2}.
Set cart_prod(const ContSet &S1, const ContSet &S2);

/// Whether S2 is a subset of S1 enlarged by tol in the infinity norm. tol default: the
/// repository tolerance (docs/architecture.md).
bool contains(const ContSet &S1, const ContSet &S2, Tol tol = std::nullopt);

/// Whether S1 and S2 intersect, up to tol (same default).
bool is_intersecting(const ContSet &S1, const ContSet &S2, Tol tol = std::nullopt);

/// Whether S1 and S2 are the same set, up to tol (same default; what tol relaxes is the class's:
/// the bounds of an interval, the center and generators of a zonotope).
bool isequal(const ContSet &S1, const ContSet &S2, Tol tol = std::nullopt);

/// Whether two sets are equal: isequal, with the check of the dimensions (the operator ==).
bool eq(const ContSet &S1, const ContSet &S2, Tol tol = std::nullopt);

/// Whether two sets differ, within the tolerance.
bool ne(const ContSet &S1, const ContSet &S2, Tol tol = std::nullopt);

// Operators of Set, as of the classes: + is plus, & intersect, | unite.
inline Set operator+(const Set &S1, const Set &S2) { return plus(S1, S2); }

/// The intersection of two sets.
inline Set operator&(const Set &S1, const Set &S2) { return intersect(S1, S2); }

/// The union of two sets.
inline Set operator|(const Set &S1, const Set &S2) { return unite(S1, S2); }

/// Whether two sets are equal.
inline bool operator==(const ContSet &S1, const ContSet &S2) { return eq(S1, S2); }

/// Whether two sets differ.
inline bool operator!=(const ContSet &S1, const ContSet &S2) { return ne(S1, S2); }

namespace detail {

/// The implementations the table holds; the operands are of the classes of the entry.
using SetFn = Set (*)(const ContSet &S1, const ContSet &S2);

/// A predicate of two sets within a tolerance.
using PredicateFn = bool (*)(const ContSet &S1, const ContSet &S2, Tol tol);

/// op(S1, S2) by the table, operands swapped for a commutative op stored the other way round;
/// Error::noops if the table has neither. The unchecked core of every binary operation.
Set lookup(BinaryOp op, const ContSet &S1, const ContSet &S2);

/// The result of the predicate of op for two sets, from the table.
bool lookup(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol);

/// Raises if the operands of a binary entry differ in dimension (cart_prod excepted);
/// `context` leads the message (an operation that calls the registry names itself).
void check_operands(BinaryOp op, const ContSet &S1, const ContSet &S2);

/// Raises if the operands of a binary predicate differ in dimension, or tol is negative.
void check_operands(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol);

/// lookup behind the checks: the checked entry of the operations that have no unchecked form of
/// their own; `where` is the public function that calls it, which the messages name.
Set dispatch(BinaryOp op, const ContSet &S1, const ContSet &S2,
             std::source_location where = std::source_location::current());

/// The result of the predicate of op for two sets: the table, else the fallbacks; `where` as above.
bool dispatch(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol,
              std::source_location where = std::source_location::current());

/// The intersection of S1 and S2 by the table's function for the classes of the operands, with no
/// check of the dimensions.
Set intersect_impl(const ContSet &S1, const ContSet &S2);

/// Whether the first set contains the second, by the table of classes.
bool contains_impl(const ContSet &S1, const ContSet &S2, Tol tol);

/// Whether two sets intersect, by the table of classes.
bool is_intersecting_impl(const ContSet &S1, const ContSet &S2, Tol tol);

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
