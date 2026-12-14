// set_operations - the operations a step applies to its set, and the dispatch on the set's class
//
// An algorithm propagates the set in the class it is given: its step is a template over the set
// class S, constrained to the operations it applies, each a struct below (`ops::HasLinearMap`: S
// maps to an S under a matrix). `SetOperations<...>` lists those of one step; `all<S>` is the
// constraint, and `lacking<S>()` names the first operation the class S does not have. Where the
// class of the initial set is known only at run time (a Set, Python), dispatch_set looks at it once
// and calls the function with the set in its class, one of the classes the algorithm is
// instantiated for; any other class is refused with Error::not_supported naming the operation it
// lacks, and the caller converts the set explicitly (Zonotope(X0)) for an over-approximation.
//
// Syntax:
//           template <class S> requires DiscreteStandardOperations::all<S> ...
//           const char *op = DiscreteStandardOperations::lacking<sets::Interval>();
//           auto R = dispatch_set<Ops, sets::Zonotope, sets::PolyZonotope>(X0, what, f);
//
// Inputs:
//           Ops - the SetOperations<...> of the step
//           X0 - the initial set, of any class
//           what - what propagates the set, as the message names it ("its steps")
//           f - called once with the set in its class
//
// Outputs:
//           R - what f returns
//
// See also: steps.h, algorithm.h, set.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's algorithms call the methods of whatever class they get, and fail inside.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <concepts>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace cora::dynamics::alg {
// The operations ----------------------------------------------------------------------------------

namespace ops {

/// The center of the set, the point a step linearizes at.
struct HasCenter {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "center";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s) {
        { s.center() } -> std::convertible_to<Tensor>;
    };
};

/// The interval enclosure of the set.
struct HasIntervalEnclosure {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "interval";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s) {
        { s.interval() } -> std::convertible_to<sets::Interval>;
    };
};

/// The zonotope enclosure of the set, which a linearization error is computed on.
struct HasZonotopeEnclosure {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "zonotope";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = std::constructible_from<sets::Zonotope, const S &>;
};

/// The image of the set under a matrix, in its class.
struct HasLinearMap {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "linear_map";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s, const Tensor &M) {
        { s.linear_map(M) } -> std::same_as<S>;
    };
};

/// The image of the set under an interval matrix, in its class.
struct HasIntervalMatrixMap {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "linear_map with an interval matrix";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s, const sets::Interval &M) {
        { s.linear_map(M) } -> std::same_as<S>;
    };
};

/// The Minkowski sum of the set with a zonotope and with a point, in its class.
struct HasPlusZonotope {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "plus with a zonotope";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s, const sets::Zonotope &Z, const Tensor &v) {
        { s.plus(Z) } -> std::same_as<S>;
        { s.plus(v) } -> std::same_as<S>;
    };
};

/// The Minkowski sum of two sets of the class.
struct HasPlusSame {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "plus";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s) {
        { s.plus(s) } -> std::same_as<S>;
    };
};

/// The enclosure of the set and its image under a map (the segments between matching points); a
/// zonotope's is its linear_combination.
struct HasEnclose {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "enclose";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s) {
        { s.enclose(s) } -> std::same_as<S>;
    };
};

/// The order reduction of the set, in its class.
struct HasReduce {
    /// The name of the operation in the messages.
    static constexpr const char *operation = "reduce";
    /// Whether the class S has it.
    template <class S>
    static constexpr bool of = requires(const S &s, int order) {
        { s.reduce(order) } -> std::same_as<S>;
    };
};

} // namespace ops


// The operations of a step ------------------------------------------------------------------------

/// The operations Ops of one step: all<S> is its constraint, lacking<S>() the first operation the
/// class S does not have (nullptr if it has them all).
template <class... Ops>
struct SetOperations {
    /// Whether the class S has every operation.
    template <class S>
    static constexpr bool all = (Ops::template of<S> && ...);

    /// The name of the first operation the class S lacks; nullptr if none.
    template <class S>
    static constexpr const char *lacking() {
        const char *missing = nullptr;
        // the first in the order of the list: the fold stops there
        (void)((Ops::template of<S> || (missing = Ops::operation, false)) && ...);
        return missing;
    }

    /// The names of all operations, as a message lists them.
    static std::string names() {
        std::string out;
        ((out += (out.empty() ? "" : ", ") + std::string(Ops::operation)), ...);
        return out;
    }
};


// The dispatch ------------------------------------------------------------------------------------

namespace detail {

/// The set classes of the library, in which the lacking operation of a Set is looked up.
template <class... Classes>
struct ClassList {};

/// Every class of the library.
using LibraryClasses =
    ClassList<sets::Interval, sets::Zonotope, sets::ZonoBundle, sets::ConZonotope, sets::Polytope,
              sets::PolyZonotope, sets::ConPolyZono, sets::Capsule, sets::Ellipsoid, sets::LevelSet,
              sets::Polygon, sets::Fullspace, sets::EmptySet>;

/// The class name with its article: "a Zonotope", "an Interval".
inline std::string with_article(const std::string &name) {
    const bool vowel = !name.empty() && std::string("AEIOU").find(name[0]) != std::string::npos;
    return (vowel ? "an " : "a ") + name;
}

/// Why a set of the class of X cannot be propagated by the step of Ops: the operation the class
/// lacks, or else that the step is not instantiated for it.
template <class Ops, class... Classes>
std::string refusal(const sets::Set &X, ClassList<Classes...> /*library*/) {
    const char *missing = nullptr;
    bool known = false;
    // the class of X among those of the library, and the first operation it lacks
    const auto look = [&]<class C>() {
        if (X.is<C>()) {
            known = true;
            missing = Ops::template lacking<C>();
        }
    };
    (look.template operator()<Classes>(), ...);
    if (!known) {
        return with_article(X.class_name()) + " has not the operations (" + Ops::names() + ")";
    }
    if (missing != nullptr) {
        return with_article(X.class_name()) + " has no " + missing;
    }
    return with_article(X.class_name()) + " has the operations, but the steps are not instantiated "
                                          "for it";
}

} // namespace detail

/// Calls f once with the set X in its class, one of Classes (those the step of Ops is
/// instantiated for); any other class raises Error::not_supported with the operation it lacks.
/// `what` names what propagates the set ("its steps").
template <class Ops, class... Classes, class F>
auto dispatch_set(const sets::Set &X, const std::string &what, F &&f) {
    static_assert((Ops::template all<Classes> && ...),
                  "every class of the dispatch has the operations of the step");
    // 1. the class of the set, looked at once
    using Result = decltype(f(std::declval<const sets::Zonotope &>()));
    std::optional<std::conditional_t<std::is_void_v<Result>, int, Result>> out;
    bool done = false;
    const auto call = [&]<class C>() {
        if (!done && X.is<C>()) {
            done = true;
            if constexpr (std::is_void_v<Result>) {
                f(X.as<C>());
            } else {
                out.emplace(f(X.as<C>()));
            }
        }
    };
    (call.template operator()<Classes>(), ...);
    // 2. a class the step does not propagate: refused with the operation it lacks
    if (!done) {
        std::string classes;
        ((classes += (classes.empty() ? "" : " or ") +
                     detail::with_article(sets::class_name(Classes::kClassId))),
         ...);
        CORA_FAIL(Error::not_supported,
                  what + " propagate " + classes + "; " +
                      detail::refusal<Ops>(X, detail::LibraryClasses{}) +
                      ". Convert the initial set explicitly (Zonotope(X0) over-approximates it)");
    }
    if constexpr (!std::is_void_v<Result>) {
        return std::move(*out);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
