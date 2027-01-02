// registry - the table of the binary operations between set classes, and its dispatch
//
// One entry per (operation, class, class): a captureless function that casts the operands to their
// classes and calls the class's own operation. The table is built at compile time; a lookup is two
// array indexes. A commutative entry is registered once, the class of lower precedence on the left
// (checked at compile time), and found for either order of operands. A pair that is not in the
// table is looked up among those registered at run time by class name, else Error::noops. dispatch
// checks the dimensions (Error::dimension_mismatch, except for cart_prod) and tol
// (Error::wrong_value) first. Many pairs convert the second operand to the class of the
// first (aux_add_converted). A set lies in a zonotope, a constrained zonotope or a bundle if it
// lies in the halfspaces of its facets, which are computed: this answer carries the tolerance of
// the repository. A pair of an outer class that is not convex has no containment test, nor has a
// polynomial zonotope as the inner set (its support function is only a bound): Error::noops.
//
// Syntax:
//           Set S = detail::lookup(BinaryOp::plus, S1, S2);
//           bool b = detail::lookup(BinaryOp::contains, S1, S2, tol);
//           Set S = detail::dispatch(BinaryOp::plus, S1, S2);
//           bool b = detail::dispatch(BinaryOp::contains, S1, S2, tol);
//           std::vector<BinaryPair> pairs = binary_pairs();
//           BinaryOp op = binary_op(name);
//           const char *label = binary_op_name(op);
//           register_binary(BinaryOp::plus, "Ball", "Zonotope", f);
//
// Inputs:
//           op - the operation: plus, intersect, unite, convex_hull, cart_prod, contains,
//             is_intersecting or isequal
//           S1 - the left operand
//           S2 - the right operand, of the dimension of S1 except for cart_prod
//           tol - how far apart the sets may be, nonnegative; default: the repository tolerance
//           name - the name of an operation, as in Python and in the messages
//           f - the function of a pair registered at run time, from the two operands (and tol) to a
//             Set or a bool
//
// Outputs:
//           S - the result of the entry for the classes of S1 and S2
//           b - the answer of the predicate for the classes of S1 and S2
//           pairs - every implemented pair: the built-in ones, then those registered at run time
//           op - the operation of the name; Error::wrong_value for an unknown name
//           label - the name of the operation
//
// See also: cora/sets/registry.h, plus, contains

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/reorder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/registry.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <source_location>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Table ---------------------------------------------------------------------------------------

constexpr int kClasses = static_cast<int>(ClassId::count);
constexpr int kOps = static_cast<int>(BinaryOp::count);

/// The table: a function per operation and pair of classes, or none.
struct Table {
    detail::SetFn set[kOps][kClasses][kClasses] = {};
    detail::PredicateFn predicate[kOps][kClasses][kClasses] = {};
};

/// Registers F(A, B) -> Set for the operation Op.
template <BinaryOp Op, class A, class B, class F>
constexpr void aux_add_set(Table &table, F) {
    static_assert(!is_commutative(Op) || precedence(A::kClassId) <= precedence(B::kClassId),
                  "a commutative pair is registered with the class of lower precedence first");
    table.set[static_cast<int>(Op)][static_cast<int>(A::kClassId)][static_cast<int>(B::kClassId)] =
        [](const ContSet &S1, const ContSet &S2) -> Set {
        return F{}(static_cast<const A &>(S1), static_cast<const B &>(S2));
    };
}

/// The answer of a predicate as one bool: a mask of a batch is "every member".
inline bool aux_every(bool answer) { return answer; }
inline bool aux_every(const Mask &answer) { return answer.all(); }

/// Registers F(A, B, tol) -> bool for the operation Op.
template <BinaryOp Op, class A, class B, class F>
constexpr void aux_add_predicate(Table &table, F) {
    static_assert(!is_commutative(Op) || precedence(A::kClassId) <= precedence(B::kClassId),
                  "a commutative pair is registered with the class of lower precedence first");
    table.predicate[static_cast<int>(Op)][static_cast<int>(A::kClassId)][static_cast<int>(
        B::kClassId)] = [](const ContSet &S1, const ContSet &S2, Tol tol) -> bool {
        // a batch is "every member": the generic entry answers one bool
        return aux_every(F{}(static_cast<const A &>(S1), static_cast<const B &>(S2), tol));
    };
}


/// Registers F(A, B, tol) -> bool for the operation Op and every class of Bs as the second operand.
template <BinaryOp Op, class A, class... Bs, class F>
constexpr void aux_add_predicates(Table &table, F f) {
    (aux_add_predicate<Op, A, Bs>(table, f), ...);
}


// Pairs by Conversion -----------------------------------------------------------------------------

/// The set S in the class To, unchanged if it is one already.
template <class To, class From>
decltype(auto) aux_as(const From &S) {
    if constexpr (std::is_same_v<To, From>) {
        return (S);
    } else if constexpr (std::is_same_v<To, ConPolyZono> && std::is_same_v<From, ZonoBundle>) {
        return To(ConZonotope(S));
    } else if constexpr (std::is_same_v<To, ZonoBundle>) {
        return ZonoBundle::from(Zonotope(S));
    } else {
        return To(S);
    }
}

/// The operation Op of two sets of one class.
template <BinaryOp Op, class A>
Set aux_apply(const A &S1, const A &S2) {
    if constexpr (Op == BinaryOp::plus) {
        return S1.plus(S2);
    } else if constexpr (Op == BinaryOp::intersect) {
        return S1.intersect(S2);
    } else if constexpr (Op == BinaryOp::convex_hull) {
        return S1.convex_hull(S2);
    } else {
        static_assert(Op == BinaryOp::cart_prod);
        return S1.cart_prod(S2);
    }
}

/// Registers Op for A and each class of Bs, which is converted to A, unless the pair has a function
/// already; a product also with A as the second operand.
template <BinaryOp Op, class A, class... Bs>
constexpr void aux_add_converted(Table &table) {
    constexpr int op = static_cast<int>(Op), a = static_cast<int>(A::kClassId);
    const auto add = [&table]<class B>(std::type_identity<B>) {
        constexpr int b = static_cast<int>(B::kClassId);
        if (!table.set[op][a][b]) {
            aux_add_set<Op, A, B>(
                table, [](const A &S1, const B &S2) { return aux_apply<Op>(S1, aux_as<A>(S2)); });
        }
        if constexpr (Op == BinaryOp::cart_prod) {
            if (!table.set[op][b][a]) {
                aux_add_set<Op, B, A>(table, [](const B &S1, const A &S2) {
                    return aux_apply<Op>(aux_as<A>(S1), S2);
                });
            }
        }
    };
    (add(std::type_identity<Bs>{}), ...);
}

/// Registers the sum, the intersection, the hull and the containment of the empty set with each
/// class of Bs.
template <class... Bs>
constexpr void aux_add_empty_pairs(Table &table) {
    const auto add = [&table]<class B>(std::type_identity<B>) {
        aux_add_set<BinaryOp::plus, EmptySet, B>(
            table, [](const EmptySet &E, const B &S) { return E.plus(S); });
        aux_add_set<BinaryOp::intersect, EmptySet, B>(
            table, [](const EmptySet &E, const B &S) { return E.intersect(S); });
        aux_add_set<BinaryOp::convex_hull, EmptySet, B>(
            table, [](const EmptySet &E, const B &S) { return E.convex_hull(Set(S)); });
        // the test, unless nothing decides whether the class is empty
        if constexpr (!std::is_same_v<B, LevelSet>) {
            aux_add_predicate<BinaryOp::contains, EmptySet, B>(
                table, [](const EmptySet &E, const B &S, Tol tol) { return E.contains(S, tol); });
        }
    };
    (add(std::type_identity<Bs>{}), ...);
}

/// Registers the same pairs of the whole space.
template <class... Bs>
constexpr void aux_add_fullspace_pairs(Table &table) {
    const auto add = [&table]<class B>(std::type_identity<B>) {
        aux_add_set<BinaryOp::plus, Fullspace, B>(
            table, [](const Fullspace &F, const B &S) { return F.plus(S); });
        aux_add_set<BinaryOp::intersect, Fullspace, B>(
            table, [](const Fullspace &F, const B &S) { return F.intersect(Set(S)); });
        aux_add_set<BinaryOp::convex_hull, Fullspace, B>(
            table, [](const Fullspace &F, const B &S) { return F.convex_hull(S); });
        aux_add_predicate<BinaryOp::contains, Fullspace, B>(
            table, [](const Fullspace &F, const B &S, Tol tol) { return F.contains(S, tol); });
    };
    (add(std::type_identity<Bs>{}), ...);
}

/// Registers that a set of each class of As holds the empty set.
template <class... As>
constexpr void aux_add_empty_inside(Table &table) {
    (aux_add_predicate<BinaryOp::contains, As, EmptySet>(
         table, [](const As &, const EmptySet &, Tol) { return true; }),
     ...);
}

/// Whether the facets of S1 hold S2. They are computed, so a tolerance not given is the one of the
/// repository.
template <class A>
bool aux_facets_contain(const A &S1, const ContSet &S2, Tol tol) {
    const Polytope P(S1);
    return P.contains(S2, "exact", resolve_tol(tol, P.A().dtype()));
}

/// Whether the convex set S1, which is bounded, holds the polytopic set S2: its vertices decide.
template <class A>
bool aux_holds_vertices(const A &S1, const ContSet &S2, Tol tol) {
    return S2.representsa("emptySet") ||
           (S2.is_bounded() && S1.contains(S2.vertices(), "exact", tol).all());
}


// The pairs ---------------------------------------------------------------------------------------

/// Every pair that is implemented: one line each.
constexpr Table aux_build() {
    Table t;
    aux_add_set<BinaryOp::plus, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2) { return Z1.plus(Z2); });
    aux_add_set<BinaryOp::plus, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I) { return Z.plus(I); });
    aux_add_set<BinaryOp::plus, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2) { return I1.plus(I2); });
    aux_add_set<BinaryOp::intersect, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2) { return I1.intersect(I2); });
    aux_add_set<BinaryOp::cart_prod, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2) { return I1.cart_prod(I2); });
    aux_add_set<BinaryOp::convex_hull, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2) { return I1.convex_hull(I2); });
    aux_add_set<BinaryOp::unite, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2) { return I1.unite(I2); });
    aux_add_predicate<BinaryOp::is_intersecting, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2, Tol tol) {
            return I1.is_intersecting(I2, tol);
        });
    // a level set and a set: by the interval enclosure of the set (LevelSet::is_intersecting)
    aux_add_predicate<BinaryOp::is_intersecting, LevelSet, Interval>(
        t, [](const LevelSet &L, const Interval &I, Tol tol) { return L.is_intersecting(I, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, LevelSet, Zonotope>(
        t, [](const LevelSet &L, const Zonotope &Z, Tol tol) { return L.is_intersecting(Z, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, LevelSet, PolyZonotope>(
        t, [](const LevelSet &L, const PolyZonotope &P, Tol tol) {
            return L.is_intersecting(P, tol);
        });
    aux_add_predicate<BinaryOp::contains, LevelSet, Interval>(
        t, [](const LevelSet &L, const Interval &I, Tol tol) { return L.contains(I, tol); });
    aux_add_predicate<BinaryOp::contains, LevelSet, Zonotope>(
        t, [](const LevelSet &L, const Zonotope &Z, Tol tol) {
            priv_check_data(Z); // its interval would hide an infinity
            return L.contains(Z.interval(), tol);
        });
    aux_add_predicate<BinaryOp::contains, LevelSet, PolyZonotope>(
        t, [](const LevelSet &L, const PolyZonotope &P, Tol tol) {
            priv_check_data(P); // its interval would hide an infinity
            return L.contains(P.interval(), tol);
        });
    // a polynomial zonotope, constrained or not, holds a set if that is proven
    aux_add_predicate<BinaryOp::contains, PolyZonotope, Interval>(
        t, [](const PolyZonotope &A, const Interval &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, PolyZonotope, Zonotope>(
        t, [](const PolyZonotope &A, const Zonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, PolyZonotope, ZonoBundle>(
        t, [](const PolyZonotope &A, const ZonoBundle &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, PolyZonotope, ConZonotope>(
        t, [](const PolyZonotope &A, const ConZonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, PolyZonotope, PolyZonotope>(
        t, [](const PolyZonotope &A, const PolyZonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, PolyZonotope, ConPolyZono>(
        t, [](const PolyZonotope &A, const ConPolyZono &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    // the constrained set holds a set under the same proof, its constraints as further rows
    aux_add_predicate<BinaryOp::contains, ConPolyZono, Interval>(
        t, [](const ConPolyZono &A, const Interval &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, ConPolyZono, Zonotope>(
        t, [](const ConPolyZono &A, const Zonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, ConPolyZono, ZonoBundle>(
        t, [](const ConPolyZono &A, const ZonoBundle &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, ConPolyZono, ConZonotope>(
        t, [](const ConPolyZono &A, const ConZonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, ConPolyZono, PolyZonotope>(
        t, [](const ConPolyZono &A, const PolyZonotope &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    aux_add_predicate<BinaryOp::contains, ConPolyZono, ConPolyZono>(
        t, [](const ConPolyZono &A, const ConPolyZono &B, Tol tol) {
            return A.contains_certified(B, "approx", tol).first;
        });
    // a box lies in a box exactly when its two corners do; the empty box lies in every box
    aux_add_predicate<BinaryOp::contains, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2, Tol tol) {
            const Tol given = tol || current_tolerance() ? tol : Tol(0.0);
            return I2.is_empty() ||
                   (I1.contains(I2.inf(), given).all() && I1.contains(I2.sup(), given).all());
        });
    // the zonotope pairs: intersection, convex hull, union, containment and Cartesian product
    aux_add_set<BinaryOp::intersect, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2) { return Z1.intersect(Z2); });
    aux_add_set<BinaryOp::intersect, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I) { return Z.intersect(I); });
    aux_add_set<BinaryOp::convex_hull, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2) { return Z1.convex_hull(Z2); });
    aux_add_set<BinaryOp::convex_hull, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I) { return Z.convex_hull(I); });
    aux_add_set<BinaryOp::unite, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2) { return Z1.unite(Z2); });
    aux_add_set<BinaryOp::unite, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I) { return Z.unite(I); });
    // a zonotope contains sets of its own and of the next class
    aux_add_predicate<BinaryOp::contains, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2, Tol tol) {
            return Z1.contains(Z2, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, Zonotope, Interval>(
        t,
        [](const Zonotope &Z, const Interval &I, Tol tol) { return Z.contains(I, "exact", tol); });
    // the product is not commutative: the zonotope comes first
    aux_add_set<BinaryOp::cart_prod, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2) { return Z1.cart_prod(Z2); });
    aux_add_set<BinaryOp::cart_prod, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I) { return Z.cart_prod(I); });
    // intersection tests of a zonotope with a set of its own or the next class
    aux_add_predicate<BinaryOp::is_intersecting, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2, Tol tol) {
            return Z1.is_intersecting(Z2, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I, Tol tol) {
            return Z.is_intersecting(I, "exact", tol);
        });
    // the empty set has the lowest precedence, so it is on the left; the sum is empty
    aux_add_set<BinaryOp::plus, EmptySet, EmptySet>(
        t, [](const EmptySet &E, const EmptySet &S) { return E.plus(S); });
    aux_add_set<BinaryOp::plus, EmptySet, Interval>(
        t, [](const EmptySet &E, const Interval &I) { return E.plus(I); });
    aux_add_set<BinaryOp::plus, EmptySet, Zonotope>(
        t, [](const EmptySet &E, const Zonotope &Z) { return E.plus(Z); });
    // the intersection is empty, the hull is the other set
    aux_add_set<BinaryOp::intersect, EmptySet, EmptySet>(
        t, [](const EmptySet &E, const EmptySet &S) { return E.intersect(S); });
    aux_add_set<BinaryOp::intersect, EmptySet, Interval>(
        t, [](const EmptySet &E, const Interval &I) { return E.intersect(I); });
    aux_add_set<BinaryOp::intersect, EmptySet, Zonotope>(
        t, [](const EmptySet &E, const Zonotope &Z) { return E.intersect(Z); });
    aux_add_set<BinaryOp::convex_hull, EmptySet, EmptySet>(
        t, [](const EmptySet &E, const EmptySet &S) { return E.convex_hull(Set(S)); });
    aux_add_set<BinaryOp::convex_hull, EmptySet, Interval>(
        t, [](const EmptySet &E, const Interval &I) { return E.convex_hull(Set(I)); });
    aux_add_set<BinaryOp::convex_hull, EmptySet, Zonotope>(
        t, [](const EmptySet &E, const Zonotope &Z) { return E.convex_hull(Set(Z)); });
    // nothing but an empty set is contained in it, and nothing meets it
    aux_add_predicate<BinaryOp::contains, EmptySet, EmptySet>(
        t, [](const EmptySet &E, const EmptySet &S, Tol tol) { return E.contains(S, tol); });
    aux_add_predicate<BinaryOp::contains, EmptySet, Interval>(
        t, [](const EmptySet &E, const Interval &I, Tol tol) { return E.contains(I, tol); });
    aux_add_predicate<BinaryOp::contains, EmptySet, Zonotope>(
        t, [](const EmptySet &E, const Zonotope &Z, Tol tol) { return E.contains(Z, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, EmptySet, EmptySet>(
        t, [](const EmptySet &E, const EmptySet &S, Tol tol) { return E.is_intersecting(S, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, EmptySet, Interval>(
        t, [](const EmptySet &E, const Interval &I, Tol tol) { return E.is_intersecting(I, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, EmptySet, Zonotope>(
        t, [](const EmptySet &E, const Zonotope &Z, Tol tol) { return E.is_intersecting(Z, tol); });
    // the pairs of the empty set with the whole space, the empty set first
    aux_add_set<BinaryOp::plus, EmptySet, Fullspace>(
        t, [](const EmptySet &E, const Fullspace &F) { return E.plus(F); });
    aux_add_set<BinaryOp::intersect, EmptySet, Fullspace>(
        t, [](const EmptySet &E, const Fullspace &F) { return E.intersect(F); });
    aux_add_set<BinaryOp::convex_hull, EmptySet, Fullspace>(
        t, [](const EmptySet &E, const Fullspace &F) { return E.convex_hull(Set(F)); });
    aux_add_predicate<BinaryOp::contains, EmptySet, Fullspace>(
        t, [](const EmptySet &E, const Fullspace &F, Tol tol) { return E.contains(F, tol); });
    aux_add_predicate<BinaryOp::contains, Fullspace, EmptySet>(
        t, [](const Fullspace &F, const EmptySet &E, Tol tol) { return F.contains(E, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, EmptySet, Fullspace>(
        t,
        [](const EmptySet &E, const Fullspace &F, Tol tol) { return E.is_intersecting(F, tol); });
    // the whole space is of the lowest precedence of these classes: it comes first
    aux_add_set<BinaryOp::plus, Fullspace, Fullspace>(
        t, [](const Fullspace &F1, const Fullspace &F2) { return F1.plus(F2); });
    aux_add_set<BinaryOp::plus, Fullspace, Zonotope>(
        t, [](const Fullspace &F, const Zonotope &Z) { return F.plus(Z); });
    aux_add_set<BinaryOp::plus, Fullspace, Interval>(
        t, [](const Fullspace &F, const Interval &I) { return F.plus(I); });
    // the intersection is the other operand; the hull and the sum are the whole space
    aux_add_set<BinaryOp::intersect, Fullspace, Fullspace>(
        t, [](const Fullspace &F1, const Fullspace &F2) { return F1.intersect(F2); });
    aux_add_set<BinaryOp::intersect, Fullspace, Zonotope>(
        t, [](const Fullspace &F, const Zonotope &Z) { return F.intersect(Z); });
    aux_add_set<BinaryOp::intersect, Fullspace, Interval>(
        t, [](const Fullspace &F, const Interval &I) { return F.intersect(I); });
    aux_add_set<BinaryOp::convex_hull, Fullspace, Fullspace>(
        t, [](const Fullspace &F1, const Fullspace &F2) { return F1.convex_hull(F2); });
    aux_add_set<BinaryOp::convex_hull, Fullspace, Zonotope>(
        t, [](const Fullspace &F, const Zonotope &Z) { return F.convex_hull(Z); });
    aux_add_set<BinaryOp::convex_hull, Fullspace, Interval>(
        t, [](const Fullspace &F, const Interval &I) { return F.convex_hull(I); });
    // the whole space contains every set; it meets every set that is not empty
    aux_add_predicate<BinaryOp::contains, Fullspace, Fullspace>(
        t, [](const Fullspace &F1, const Fullspace &F2, Tol tol) { return F1.contains(F2, tol); });
    aux_add_predicate<BinaryOp::contains, Fullspace, Zonotope>(
        t, [](const Fullspace &F, const Zonotope &Z, Tol tol) { return F.contains(Z, tol); });
    aux_add_predicate<BinaryOp::contains, Fullspace, Interval>(
        t, [](const Fullspace &F, const Interval &I, Tol tol) { return F.contains(I, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, Fullspace, Fullspace>(
        t, [](const Fullspace &F1, const Fullspace &F2, Tol tol) {
            return F1.is_intersecting(F2, tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, Fullspace, Zonotope>(
        t,
        [](const Fullspace &F, const Zonotope &Z, Tol tol) { return F.is_intersecting(Z, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, Fullspace, Interval>(
        t,
        [](const Fullspace &F, const Interval &I, Tol tol) { return F.is_intersecting(I, tol); });
    // the polytope has the lowest precedence of its pairs here, so it comes first
    aux_add_set<BinaryOp::intersect, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B) { return A.intersect(B); });
    aux_add_set<BinaryOp::intersect, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I) { return A.intersect(I); });
    aux_add_set<BinaryOp::convex_hull, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B) { return A.convex_hull(B); });
    aux_add_set<BinaryOp::convex_hull, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I) { return A.convex_hull(I); });
    aux_add_set<BinaryOp::cart_prod, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B) { return A.cart_prod(B); });
    aux_add_set<BinaryOp::cart_prod, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I) { return A.cart_prod(I); });
    // a polytope contains a polytope, an interval or a zonotope by its rows' support functions
    aux_add_predicate<BinaryOp::contains, Polytope, Polytope>(
        t,
        [](const Polytope &A, const Polytope &B, Tol tol) { return A.contains(B, "exact", tol); });
    aux_add_predicate<BinaryOp::contains, Polytope, Interval>(
        t,
        [](const Polytope &A, const Interval &I, Tol tol) { return A.contains(I, "exact", tol); });
    aux_add_predicate<BinaryOp::contains, Polytope, Zonotope>(
        t,
        [](const Polytope &A, const Zonotope &Z, Tol tol) { return A.contains(Z, "exact", tol); });
    // a polytope contains every set with a support function: its rows decide, exactly
    aux_add_predicate<BinaryOp::contains, Polytope, ConZonotope>(
        t, [](const Polytope &A, const ConZonotope &Z, Tol tol) {
            return A.contains(Z, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, Polytope, ZonoBundle>(
        t, [](const Polytope &A, const ZonoBundle &B, Tol tol) {
            return A.contains(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, Polytope, Ellipsoid>(
        t,
        [](const Polytope &A, const Ellipsoid &E, Tol tol) { return A.contains(E, "exact", tol); });
    aux_add_predicate<BinaryOp::contains, Polytope, Capsule>(
        t,
        [](const Polytope &A, const Capsule &C, Tol tol) { return A.contains(C, "exact", tol); });
    // a polytope meets a zonotope, a constrained zonotope or a bundle exactly, by a linear program
    aux_add_predicate<BinaryOp::is_intersecting, Polytope, ConZonotope>(
        t, [](const Polytope &A, const ConZonotope &Z, Tol tol) {
            return A.is_intersecting(Z, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, Polytope, ZonoBundle>(
        t, [](const Polytope &A, const ZonoBundle &B, Tol tol) {
            return A.is_intersecting(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, Polytope, Zonotope>(
        t, [](const Polytope &A, const Zonotope &Z, Tol tol) {
            return A.is_intersecting(Z, "exact", tol);
        });
    // the sum, union hull, intersection test and equality of polytopes and intervals
    aux_add_set<BinaryOp::plus, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B) { return A.plus(B); });
    aux_add_set<BinaryOp::plus, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I) { return A.plus(I); });
    aux_add_set<BinaryOp::unite, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B) { return A.unite(B); });
    aux_add_set<BinaryOp::unite, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I) { return A.unite(I); });
    aux_add_predicate<BinaryOp::is_intersecting, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B, Tol tol) {
            return A.is_intersecting(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, Polytope, Interval>(
        t, [](const Polytope &A, const Interval &I, Tol tol) {
            return A.is_intersecting(I, "exact", tol);
        });
    aux_add_predicate<BinaryOp::isequal, Polytope, Polytope>(
        t, [](const Polytope &A, const Polytope &B, Tol tol) { return A.isequal(B, tol); });
    // the ellipsoid has the lowest precedence of its pairs, so it is first; solvers: not_supported
    aux_add_set<BinaryOp::intersect, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B) { return A.intersect(B); });
    aux_add_set<BinaryOp::cart_prod, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B) { return A.cart_prod(B); });
    aux_add_predicate<BinaryOp::contains, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B, Tol tol) {
            return A.contains(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, Ellipsoid, Zonotope>(
        t,
        [](const Ellipsoid &A, const Zonotope &Z, Tol tol) { return A.contains(Z, "exact", tol); });
    aux_add_predicate<BinaryOp::contains, Ellipsoid, Interval>(
        t,
        [](const Ellipsoid &A, const Interval &I, Tol tol) { return A.contains(I, "exact", tol); });
    // the constrained zonotope has the lowest precedence of its pairs, so it is first; all exact
    aux_add_set<BinaryOp::intersect, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B) { return A.intersect(B); });
    aux_add_set<BinaryOp::intersect, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z) { return A.intersect(Z); });
    aux_add_set<BinaryOp::intersect, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I) { return A.intersect(I); });
    aux_add_set<BinaryOp::convex_hull, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B) { return A.convex_hull(B); });
    aux_add_set<BinaryOp::convex_hull, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z) { return A.convex_hull(Z); });
    aux_add_set<BinaryOp::convex_hull, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I) { return A.convex_hull(I); });
    aux_add_set<BinaryOp::cart_prod, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B) { return A.cart_prod(B); });
    aux_add_set<BinaryOp::cart_prod, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z) { return A.cart_prod(Z); });
    aux_add_set<BinaryOp::cart_prod, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I) { return A.cart_prod(I); });
    // a constrained zonotope contains a zonotope or an interval by the corners of that set
    aux_add_predicate<BinaryOp::contains, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z, Tol tol) {
            return A.contains(Z, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I, Tol tol) {
            return A.contains(I, "exact", tol);
        });


    // Bundles and Constrained Zonotopes -----------------------------------------------------------

    // the bundle has lower precedence than zonotope and interval, so it is first; member by member
    aux_add_set<BinaryOp::intersect, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B) { return A.intersect(B); });
    aux_add_set<BinaryOp::intersect, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z) { return A.intersect(Z); });
    aux_add_set<BinaryOp::intersect, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I) { return A.intersect(I); });
    aux_add_set<BinaryOp::cart_prod, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B) { return A.cart_prod(B); });
    aux_add_set<BinaryOp::cart_prod, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z) { return A.cart_prod(Z); });
    aux_add_set<BinaryOp::cart_prod, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I) { return A.cart_prod(I); });
    // containment and intersection tests of the bundle are exact
    aux_add_predicate<BinaryOp::contains, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B, Tol tol) {
            return A.contains(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z, Tol tol) {
            return A.contains(Z, "exact", tol);
        });
    aux_add_predicate<BinaryOp::contains, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I, Tol tol) {
            return A.contains(I, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B, Tol tol) {
            return A.is_intersecting(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z, Tol tol) {
            return A.is_intersecting(Z, "exact", tol);
        });
    // a bundle intersects an interval as it intersects a zonotope
    aux_add_predicate<BinaryOp::is_intersecting, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I, Tol tol) {
            return A.is_intersecting(I, "exact", tol);
        });
    // two bundles are equal member by member, else by containment both ways
    aux_add_predicate<BinaryOp::isequal, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B, Tol tol) { return A.isequal(B, tol); });
    // the sum and the union with a constrained zonotope, a zonotope or an interval
    aux_add_set<BinaryOp::plus, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B) { return A.plus(B); });
    aux_add_set<BinaryOp::plus, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z) { return A.plus(Z); });
    aux_add_set<BinaryOp::plus, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I) { return A.plus(I); });
    // a bundle adds a zonotope or an interval to every member, a bundle pair by pair
    aux_add_set<BinaryOp::plus, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B) { return A.plus(B); });
    aux_add_set<BinaryOp::plus, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z) { return A.plus(Z); });
    aux_add_set<BinaryOp::plus, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I) { return A.plus(I); });
    aux_add_set<BinaryOp::unite, ZonoBundle, ZonoBundle>(
        t, [](const ZonoBundle &A, const ZonoBundle &B) { return A.unite(B); });
    aux_add_set<BinaryOp::unite, ZonoBundle, Zonotope>(
        t, [](const ZonoBundle &A, const Zonotope &Z) { return A.unite(Z); });
    aux_add_set<BinaryOp::unite, ZonoBundle, Interval>(
        t, [](const ZonoBundle &A, const Interval &I) { return A.unite(I); });
    aux_add_set<BinaryOp::unite, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B) { return A.unite(B); });
    aux_add_set<BinaryOp::unite, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z) { return A.unite(Z); });
    aux_add_set<BinaryOp::unite, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I) { return A.unite(I); });
    // the exact test of the intersection with a set of its own or the next classes
    aux_add_predicate<BinaryOp::is_intersecting, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B, Tol tol) {
            return A.is_intersecting(B, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z, Tol tol) {
            return A.is_intersecting(Z, "exact", tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I, Tol tol) {
            return A.is_intersecting(I, "exact", tol);
        });
    // the same data, or the same set
    aux_add_predicate<BinaryOp::isequal, ConZonotope, ConZonotope>(
        t, [](const ConZonotope &A, const ConZonotope &B, Tol tol) { return A.isequal(B, tol); });
    aux_add_predicate<BinaryOp::isequal, ConZonotope, Zonotope>(
        t, [](const ConZonotope &A, const Zonotope &Z, Tol tol) { return A.isequal(Z, tol); });
    aux_add_predicate<BinaryOp::isequal, ConZonotope, Interval>(
        t, [](const ConZonotope &A, const Interval &I, Tol tol) { return A.isequal(I, tol); });
    // the polynomial zonotope: sums, the product, and the test against a polytope
    aux_add_set<BinaryOp::plus, PolyZonotope, PolyZonotope>(
        t, [](const PolyZonotope &A, const PolyZonotope &B) { return A.plus(B); });
    aux_add_set<BinaryOp::plus, PolyZonotope, Zonotope>(
        t, [](const PolyZonotope &A, const Zonotope &Z) { return A.plus(Z); });
    aux_add_set<BinaryOp::plus, PolyZonotope, Interval>(
        t, [](const PolyZonotope &A, const Interval &I) { return A.plus(I); });
    aux_add_set<BinaryOp::cart_prod, PolyZonotope, Zonotope>(
        t, [](const PolyZonotope &A, const Zonotope &Z) { return A.cart_prod(Z); });
    // the approx test against a polytope is the only test of a polynomial zonotope
    aux_add_predicate<BinaryOp::is_intersecting, PolyZonotope, Polytope>(
        t, [](const PolyZonotope &A, const Polytope &P, Tol tol) {
            return A.is_intersecting(P, tol);
        });
    // the capsule: hull, containment, intersection with itself, empty set, whole space
    aux_add_set<BinaryOp::convex_hull, Capsule, Capsule>(
        t, [](const Capsule &A, const Capsule &B) { return A.convex_hull(B); });
    aux_add_set<BinaryOp::convex_hull, EmptySet, Capsule>(
        t, [](const EmptySet &E, const Capsule &C) { return E.convex_hull(Set(C)); });
    aux_add_set<BinaryOp::convex_hull, Fullspace, Capsule>(
        t, [](const Fullspace &F, const Capsule &C) { return F.convex_hull(C); });
    aux_add_predicate<BinaryOp::contains, Capsule, Capsule>(
        t, [](const Capsule &A, const Capsule &B, Tol tol) { return A.contains(B, tol); });
    aux_add_predicate<BinaryOp::contains, Capsule, Zonotope>(
        t, [](const Capsule &C, const Zonotope &Z, Tol tol) { return C.contains(Z, tol); });
    aux_add_predicate<BinaryOp::contains, Capsule, Interval>(
        t, [](const Capsule &C, const Interval &I, Tol tol) { return C.contains(I, tol); });
    // every capsule holds the empty set, and none holds the whole space
    aux_add_predicate<BinaryOp::contains, Capsule, EmptySet>(
        t, [](const Capsule &, const EmptySet &, Tol) { return true; });
    aux_add_predicate<BinaryOp::contains, Capsule, Fullspace>(
        t, [](const Capsule &, const Fullspace &, Tol) { return false; });
    aux_add_predicate<BinaryOp::contains, EmptySet, Capsule>(
        t, [](const EmptySet &E, const Capsule &C, Tol tol) { return E.contains(C, tol); });
    aux_add_predicate<BinaryOp::contains, Fullspace, Capsule>(
        t, [](const Fullspace &F, const Capsule &C, Tol tol) { return F.contains(C, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, Capsule, Capsule>(
        t, [](const Capsule &A, const Capsule &B, Tol tol) { return A.is_intersecting(B, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, EmptySet, Capsule>(
        t, [](const EmptySet &E, const Capsule &C, Tol tol) { return E.is_intersecting(C, tol); });
    aux_add_predicate<BinaryOp::is_intersecting, Fullspace, Capsule>(
        t, [](const Fullspace &F, const Capsule &C, Tol tol) { return F.is_intersecting(C, tol); });
    // equality: the pair of the class of lower precedence, which the other converts to
    aux_add_predicate<BinaryOp::isequal, LevelSet, LevelSet>(
        t, [](const LevelSet &A, const LevelSet &B, Tol tol) { return A.isequal(B, tol); });
    aux_add_predicate<BinaryOp::isequal, Capsule, Capsule>(
        t, [](const Capsule &A, const Capsule &B, Tol tol) { return A.isequal(B, tol); });
    // the sum of a capsule with a capsule, an interval or a zonotope
    aux_add_set<BinaryOp::plus, Capsule, Capsule>(
        t, [](const Capsule &A, const Capsule &B) { return A.plus(B); });
    aux_add_set<BinaryOp::plus, Capsule, Zonotope>(
        t, [](const Capsule &C, const Zonotope &Z) { return C.plus(Z); });
    aux_add_set<BinaryOp::plus, Capsule, Interval>(
        t, [](const Capsule &C, const Interval &I) { return C.plus(I); });
    // the ellipsoid: sum, union and hull, intersection test and equality with an ellipsoid
    aux_add_set<BinaryOp::plus, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B) { return A.plus(B); });
    aux_add_set<BinaryOp::unite, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B) { return A.unite(B); });
    aux_add_set<BinaryOp::convex_hull, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B) { return A.convex_hull(B); });
    aux_add_predicate<BinaryOp::is_intersecting, Ellipsoid, Ellipsoid>(
        t,
        [](const Ellipsoid &A, const Ellipsoid &B, Tol tol) { return A.is_intersecting(B, tol); });
    // only the approximate test exists for these pairs: false is certain, true says nothing
    aux_add_predicates<BinaryOp::is_intersecting, Ellipsoid, Zonotope, Interval, ConZonotope,
                       ZonoBundle, PolyZonotope>(t, [](const Ellipsoid &E, const auto &S, Tol tol) {
        return E.is_intersecting(S, "approx", tol);
    });
    aux_add_predicate<BinaryOp::is_intersecting, ConPolyZono, Ellipsoid>(
        t, [](const ConPolyZono &P, const Ellipsoid &E, Tol tol) {
            return E.is_intersecting(P, "approx", tol);
        });
    aux_add_predicate<BinaryOp::isequal, Ellipsoid, Ellipsoid>(
        t, [](const Ellipsoid &A, const Ellipsoid &B, Tol tol) { return A.isequal(B, tol); });
    aux_add_predicate<BinaryOp::isequal, Interval, Interval>(
        t, [](const Interval &I1, const Interval &I2, Tol tol) { return I1.isequal(I2, tol); });
    aux_add_predicate<BinaryOp::isequal, Zonotope, Zonotope>(
        t, [](const Zonotope &Z1, const Zonotope &Z2, Tol tol) { return Z1.isequal(Z2, tol); });
    aux_add_predicate<BinaryOp::isequal, Zonotope, Interval>(
        t, [](const Zonotope &Z, const Interval &I, Tol tol) { return Z.isequal(I, tol); });


    // Polygons ------------------------------------------------------------------------------------

    // the polygon pairs: sum, intersection, union and the meeting test
    aux_add_set<BinaryOp::plus, Polygon, Polygon>(
        t, [](const Polygon &A, const Polygon &B) { return A.plus(B); });
    aux_add_set<BinaryOp::intersect, Polygon, Polygon>(
        t, [](const Polygon &A, const Polygon &B) { return A.intersect(B); });
    aux_add_set<BinaryOp::unite, Polygon, Polygon>(
        t, [](const Polygon &A, const Polygon &B) { return A.unite(B); });
    aux_add_predicate<BinaryOp::is_intersecting, Polygon, Polygon>(
        t, [](const Polygon &A, const Polygon &B, Tol tol) { return A.is_intersecting(B, tol); });
    // empty set, whole space, level set and polygon test against the other set
    aux_add_predicates<BinaryOp::is_intersecting, EmptySet, Polygon, LevelSet, ConPolyZono,
                       Ellipsoid, PolyZonotope, Polytope, ConZonotope, ZonoBundle>(
        t, [](const EmptySet &E, const auto &S, Tol tol) { return E.is_intersecting(S, tol); });
    aux_add_predicates<BinaryOp::is_intersecting, Fullspace, Polygon, LevelSet, ConPolyZono,
                       Ellipsoid, PolyZonotope, Polytope, ConZonotope, ZonoBundle>(
        t, [](const Fullspace &F, const auto &S, Tol tol) { return F.is_intersecting(S, tol); });
    aux_add_predicates<BinaryOp::is_intersecting, LevelSet, ConPolyZono, Ellipsoid, Capsule,
                       PolyZonotope, Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(
        t, [](const LevelSet &L, const auto &S, Tol tol) { return L.is_intersecting(S, tol); });
    aux_add_predicates<BinaryOp::is_intersecting, Polygon, Ellipsoid, Capsule, PolyZonotope,
                       Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(
        t, [](const Polygon &P, const auto &S, Tol tol) {
            return P.is_intersecting(Polygon(S), tol);
        });
    // the sets with a conversion in CORA's test
    aux_add_predicate<BinaryOp::is_intersecting, PolyZonotope, Interval>(
        t, [](const PolyZonotope &A, const Interval &I, Tol tol) {
            return A.is_intersecting(Polytope(I), tol);
        });
    aux_add_predicate<BinaryOp::is_intersecting, ConZonotope, ZonoBundle>(
        t, [](const ConZonotope &A, const ZonoBundle &B, Tol tol) {
            return A.is_intersecting(ConZonotope(B), "exact", tol);
        });


    // Pairs by Conversion -------------------------------------------------------------------------

    // CORA gives the intersection with a constrained zonotope in that class, which adds the rows
    aux_add_set<BinaryOp::intersect, Polytope, ConZonotope>(
        t, [](const Polytope &P, const ConZonotope &Z) { return Z.intersect(P); });
    // else the second operand becomes a set of the first class; a product takes either order
    aux_add_converted<BinaryOp::intersect, Polytope, ZonoBundle, Zonotope>(t);
    aux_add_converted<BinaryOp::plus, Polytope, ConZonotope, ZonoBundle, Zonotope>(t);
    aux_add_converted<BinaryOp::convex_hull, Polytope, ConZonotope, ZonoBundle, Zonotope>(t);
    aux_add_converted<BinaryOp::cart_prod, Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(
        t);
    // to a polynomial zonotope
    aux_add_converted<BinaryOp::plus, PolyZonotope, Polytope, ConZonotope, ZonoBundle>(t);
    aux_add_converted<BinaryOp::cart_prod, PolyZonotope, PolyZonotope, Polytope, ConZonotope,
                      ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::convex_hull, PolyZonotope, PolyZonotope, Polytope, ConZonotope,
                      ZonoBundle, Zonotope, Interval>(t);
    // to a constrained polynomial zonotope
    aux_add_converted<BinaryOp::plus, ConPolyZono, ConPolyZono, Ellipsoid, Capsule, PolyZonotope,
                      Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::intersect, ConPolyZono, ConPolyZono, Ellipsoid, Capsule,
                      PolyZonotope, Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::cart_prod, ConPolyZono, ConPolyZono, Ellipsoid, Capsule,
                      PolyZonotope, Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::convex_hull, ConPolyZono, ConPolyZono, Ellipsoid, Capsule,
                      PolyZonotope, Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    // to a spectrahedral shadow
    aux_add_converted<BinaryOp::plus, SpectraShadow, SpectraShadow, Ellipsoid, Capsule, Polytope,
                      ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::intersect, SpectraShadow, SpectraShadow, Ellipsoid, Capsule,
                      Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::cart_prod, SpectraShadow, SpectraShadow, Ellipsoid, Capsule,
                      Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::convex_hull, SpectraShadow, SpectraShadow, Ellipsoid, Capsule,
                      Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    // to a constrained zonotope, a bundle or a zonotope
    aux_add_converted<BinaryOp::plus, ConZonotope, ZonoBundle>(t);
    aux_add_converted<BinaryOp::intersect, ConZonotope, ZonoBundle>(t);
    aux_add_converted<BinaryOp::cart_prod, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::convex_hull, ConZonotope, ZonoBundle>(t);
    aux_add_converted<BinaryOp::cart_prod, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::convex_hull, ZonoBundle, ZonoBundle, Zonotope, Interval>(t);
    aux_add_converted<BinaryOp::cart_prod, Zonotope, Interval>(t);
    // the sum with an ellipsoid is one that holds it: the ellipsoid around the box of the set
    aux_add_set<BinaryOp::plus, Ellipsoid, Interval>(
        t, [](const Ellipsoid &E, const Interval &I) { return E.plus(Ellipsoid(I)); });
    aux_add_set<BinaryOp::plus, Ellipsoid, Zonotope>(
        t, [](const Ellipsoid &E, const Zonotope &Z) { return E.plus(Ellipsoid(Z.interval())); });


    // Containment by Facets or Vertices -----------------------------------------------------------

    // the halfspaces of a box are its sides; the facets of the others are computed
    aux_add_predicates<BinaryOp::contains, Interval, Ellipsoid, Capsule, Polytope, ConZonotope,
                       ZonoBundle, Zonotope>(t, [](const Interval &I, const auto &S, Tol tol) {
        return I.is_empty() ? S.representsa("emptySet") : Polytope(I).contains(S, "exact", tol);
    });
    aux_add_predicates<BinaryOp::contains, Zonotope, Ellipsoid, Capsule, Polytope, ConZonotope,
                       ZonoBundle>(
        t, [](const Zonotope &Z, const auto &S, Tol tol) { return aux_facets_contain(Z, S, tol); });
    aux_add_predicates<BinaryOp::contains, ConZonotope, Ellipsoid, Capsule, Polytope, ConZonotope,
                       ZonoBundle>(t, [](const ConZonotope &Z, const auto &S, Tol tol) {
        return aux_facets_contain(Z, S, tol);
    });
    aux_add_predicates<BinaryOp::contains, ZonoBundle, Ellipsoid, Capsule, Polytope, ConZonotope>(
        t,
        [](const ZonoBundle &B, const auto &S, Tol tol) { return aux_facets_contain(B, S, tol); });
    // a spectrahedral shadow is convex: the vertices decide
    aux_add_predicates<BinaryOp::contains, SpectraShadow, Interval, Polytope, ConZonotope,
                       ZonoBundle, Zonotope>(t, [](const SpectraShadow &P, const auto &S, Tol tol) {
        return P.contains(S, "exact", tol);
    });
    // an ellipsoid and a capsule are convex: the vertices decide
    aux_add_predicates<BinaryOp::contains, Ellipsoid, Polytope, ConZonotope, ZonoBundle>(
        t,
        [](const Ellipsoid &E, const auto &S, Tol tol) { return aux_holds_vertices(E, S, tol); });
    aux_add_predicates<BinaryOp::contains, Capsule, Polytope, ConZonotope, ZonoBundle, Polygon>(
        t, [](const Capsule &C, const auto &S, Tol tol) { return aux_holds_vertices(C, S, tol); });
    // a capsule is the hull of the balls at its ends
    aux_add_predicate<BinaryOp::contains, Ellipsoid, Capsule>(
        t, [](const Ellipsoid &E, const Capsule &C, Tol tol) {
            const Tensor Q = C.center().eye_like(C.dim()).multiply(C.r().square());
            return E.contains(Ellipsoid(C.center() + C.generator(), Q), "exact", tol) &&
                   E.contains(Ellipsoid(C.center() - C.generator(), Q), "exact", tol);
        });


    // The Empty Set and the Whole Space -----------------------------------------------------------

    // nothing is added to the empty set, nothing lies in it, and the hull is the other set
    aux_add_empty_pairs<Polygon, LevelSet, ConPolyZono, SpectraShadow, Ellipsoid, Capsule,
                        PolyZonotope, Polytope, ConZonotope, ZonoBundle>(t);
    aux_add_fullspace_pairs<Polygon, LevelSet, ConPolyZono, SpectraShadow, Ellipsoid, Capsule,
                            PolyZonotope, Polytope, ConZonotope, ZonoBundle>(t);
    // every set holds the empty set
    aux_add_empty_inside<Polygon, LevelSet, ConPolyZono, SpectraShadow, Ellipsoid, PolyZonotope,
                         Polytope, ConZonotope, ZonoBundle, Zonotope, Interval>(t);
    return t;
}

constexpr Table kTable = aux_build();


// Registered Pairs --------------------------------------------------------------------------------

/// The pairs registered at run time, by operation and class names, and the lock that guards them.
struct Dynamic {
    std::mutex mutex;
    std::map<std::tuple<int, std::string, std::string>, SetFunction> set;
    std::map<std::tuple<int, std::string, std::string>, PredicateFunction> predicate;
};

Dynamic &aux_dynamic() {
    static Dynamic dynamic;
    return dynamic;
}

/// The function registered at run time for op(S1, S2), swapped for a commutative op; none if
/// there is none. `swapped` says whether the operands are to be swapped.
template <class F>
F aux_find(const std::map<std::tuple<int, std::string, std::string>, F> &table, BinaryOp op,
           const ContSet &S1, const ContSet &S2, bool &swapped) {
    const int o = static_cast<int>(op);
    auto it = table.find({o, S1.class_name(), S2.class_name()});
    swapped = false;
    if (it != table.end()) {
        return it->second;
    }
    if (is_commutative(op)) {
        it = table.find({o, S2.class_name(), S1.class_name()});
        if (it != table.end()) {
            swapped = true;
            return it->second;
        }
    }
    return {};
}

/// The function of the built-in table for op(a, b), the lower precedence first, swapped for a
/// commutative op; none if there is none. The bool says whether the operands are to be swapped.
template <class F>
std::pair<F, bool> aux_table_entry(const F (&table)[kOps][kClasses][kClasses], BinaryOp op,
                                   ClassId a, ClassId b) {
    const int o = static_cast<int>(op), i = static_cast<int>(a), j = static_cast<int>(b);
    if (const F f = table[o][i][j]) {
        return {f, false};
    }
    if (is_commutative(op)) {
        if (const F f = table[o][j][i]) {
            return {f, true};
        }
    }
    return {F{}, false};
}

/// The function registered at run time (`member` of Dynamic) for op(S1, S2), found under the lock
/// and copied out of it; the bool says whether the operands are to be swapped.
template <class Map>
std::pair<typename Map::mapped_type, bool> aux_dynamic_entry(Map Dynamic::*member, BinaryOp op,
                                                             const ContSet &S1, const ContSet &S2) {
    Dynamic &dynamic = aux_dynamic();
    std::lock_guard<std::mutex> lock(dynamic.mutex);
    bool swapped = false;
    typename Map::mapped_type g = aux_find(dynamic.*member, op, S1, S2, swapped);
    return {g, swapped};
}

/// The text of a missing pair: both classes and what to do.
std::string aux_noops(BinaryOp op, const ContSet &S1, const ContSet &S2) {
    return std::string(binary_op_name(op)) + " is not implemented for " + S1.class_name() +
           " and " + S2.class_name() + "; binary_pairs() lists the pairs that are, and " +
           "register_binary adds one";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of dispatch are wrong.
void aux_check_inputs(BinaryOp op, const ContSet &S1, const ContSet &S2) {
    detail::check_operands(op, S1, S2);
}

/// Raises if the inputs of dispatch are wrong.
void aux_check_inputs(BinaryOp op, const ContSet &S1, const ContSet &S2,
                      const std::optional<double> &tol) {
    detail::check_operands(op, S1, S2, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Names and Pairs ---------------------------------------------------------------------------------

/// The name of an operation, as in Python and in the messages.
const char *binary_op_name(BinaryOp op) noexcept {
    // 1. the names, in the order of the operations
    constexpr const char *names[] = {"plus",      "intersect", "unite",           "convex_hull",
                                     "cart_prod", "contains",  "is_intersecting", "isequal"};
    // 2. the name of the operation
    return names[static_cast<int>(op)];
}

/// The operation of a name; an error for an unknown one.
BinaryOp binary_op(const std::string &name) {
    // 1. the operation with that name
    for (int op = 0; op < kOps; ++op) {
        if (name == binary_op_name(static_cast<BinaryOp>(op))) {
            return static_cast<BinaryOp>(op);
        }
    }
    // 2. no such operation
    CORA_FAIL(Error::wrong_value,
              "unknown binary operation '" + name +
                  "'; use plus, intersect, unite, convex_hull, cart_prod, contains, "
                  "is_intersecting or isequal");
}

/// Every implemented pair: the built-in table, then the registered ones.
std::vector<BinaryPair> binary_pairs() {
    // 1. the pairs
    std::vector<BinaryPair> pairs;
    // 2. the built-in table: every pair with a function
    for (int op = 0; op < kOps; ++op) {
        for (int a = 0; a < kClasses; ++a) {
            for (int b = 0; b < kClasses; ++b) {
                if (kTable.set[op][a][b] || kTable.predicate[op][a][b]) {
                    pairs.push_back({static_cast<BinaryOp>(op), class_name(static_cast<ClassId>(a)),
                                     class_name(static_cast<ClassId>(b))});
                }
            }
        }
    }
    // 3. the pairs registered at run time
    Dynamic &dynamic = aux_dynamic();
    // 4. read under the lock
    std::lock_guard<std::mutex> lock(dynamic.mutex);
    // 5. the set functions
    for (const auto &[key, f] : dynamic.set) {
        pairs.push_back(
            {static_cast<BinaryOp>(std::get<0>(key)), std::get<1>(key), std::get<2>(key), true});
    }
    // 6. the predicates
    for (const auto &[key, f] : dynamic.predicate) {
        pairs.push_back(
            {static_cast<BinaryOp>(std::get<0>(key)), std::get<1>(key), std::get<2>(key), true});
    }
    // 7. the pairs
    return pairs;
}


// Registration ------------------------------------------------------------------------------------

/// A pair of sets registered at run time (Python), by class names.
void register_binary(BinaryOp op, const std::string &left, const std::string &right,
                     SetFunction f) {
    // 1. the table of the pairs registered at run time
    Dynamic &dynamic = aux_dynamic();
    // 2. changed under the lock
    std::lock_guard<std::mutex> lock(dynamic.mutex);
    // 3. the pair
    dynamic.set[{static_cast<int>(op), left, right}] = std::move(f);
}

/// A pair of a predicate registered at run time.
void register_binary(BinaryOp op, const std::string &left, const std::string &right,
                     PredicateFunction f) {
    // 1. the table of the pairs registered at run time
    Dynamic &dynamic = aux_dynamic();
    // 2. changed under the lock
    std::lock_guard<std::mutex> lock(dynamic.mutex);
    // 3. the pair
    dynamic.predicate[{static_cast<int>(op), left, right}] = std::move(f);
}


// Dispatch ----------------------------------------------------------------------------------------

namespace detail {

Set lookup(BinaryOp op, const ContSet &S1, const ContSet &S2) {
    // 1. the table, by class ids: O(1), the lower precedence first
    const auto [f, swapped] = aux_table_entry(kTable.set, op, S1.class_id(), S2.class_id());
    // 2. a pair of the table
    if (f) {
        return swapped ? f(S2, S1) : f(S1, S2);
    }
    // 3. not in the table: a pair registered at run time, or none
    const auto [g, dynamic_swapped] = aux_dynamic_entry(&Dynamic::set, op, S1, S2);
    // 4. a pair registered at run time
    if (g) {
        return dynamic_swapped ? g(S2, S1) : g(S1, S2);
    }
    // 5. no pair
    CORA_FAIL(Error::noops, aux_noops(op, S1, S2));
}

bool lookup(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. the table, by class ids: O(1), the lower precedence first
    const auto [f, swapped] = aux_table_entry(kTable.predicate, op, S1.class_id(), S2.class_id());
    // 2. a pair of the table
    if (f) {
        return swapped ? f(S2, S1, tol) : f(S1, S2, tol);
    }
    // 3. not in the table: a pair registered at run time, or none
    const auto [g, dynamic_swapped] = aux_dynamic_entry(&Dynamic::predicate, op, S1, S2);
    // 4. a pair registered at run time
    if (g) {
        return dynamic_swapped ? g(S2, S1, tol) : g(S1, S2, tol);
    }
    // 5. no pair
    CORA_FAIL(Error::noops, aux_noops(op, S1, S2));
}

void check_operands(BinaryOp op, const ContSet &S1, const ContSet &S2) {
    // 1. the product is the one operation of sets of different dimensions
    if (op == BinaryOp::cart_prod || S1.dim() == S2.dim()) {
        return;
    }
    // 2. the Minkowski sum of tensors of two shapes broadcasts; the class refuses what does not
    if (op == BinaryOp::plus && S1.tensor_elements() && S2.tensor_elements()) {
        return;
    }
    // 3. the dimensions differ
    CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " + S1.class_name() +
                                             " of " + std::to_string(S1.dim()) + " and " +
                                             S2.class_name() + " of " + std::to_string(S2.dim()));
}

void check_operands(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol) {
    // 1. the operands
    check_operands(op, S1, S2);
    // 2. an unset tol is resolved by the class
    if (!tol || *tol >= 0) {
        return;
    }
    // 3. a negative tol
    CORA_FAIL(Error::wrong_value, "tol must be nonnegative, got " + std::to_string(*tol));
}

Set dispatch(BinaryOp op, const ContSet &S1, const ContSet &S2, std::source_location where) {
    // check inputs
    InputChecks checks(where);
    if (checks.on()) {
        aux_check_inputs(op, S1, S2);
    }

    // 1. the class's own operation is then the outermost, as for a direct call: it checks too
    checks.hand_over();
    // 2. the operation of the pair
    return lookup(op, S1, S2);
}

bool dispatch(BinaryOp op, const ContSet &S1, const ContSet &S2, Tol tol,
              std::source_location where) {
    // check inputs
    InputChecks checks(where);
    if (checks.on()) {
        aux_check_inputs(op, S1, S2, tol);
    }

    // 1. the class's own operation is then the outermost, as for a direct call: it checks too
    checks.hand_over();
    // 2. the operation of the pair
    return lookup(op, S1, S2, tol);
}

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
