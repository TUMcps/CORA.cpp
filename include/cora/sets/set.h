// set - cora::sets::Set, a set whose class is known only at run time
//
// The result of an operation whose class depends on its input (a conversion, a projection, a
// binary operation between two classes) is a Set: an immutable value that holds any set class
// and offers what ContSet offers through ->. is<T>() asks for the class, as<T>() gives it
// (Error::wrong_value for another class). A set class converts to a Set implicitly.
//
// Syntax:
//           Set S(Z);
//           Set S(shared);
//           Set S = Z.project({0, 1});
//           bool zonotope = S.is<Zonotope>();
//           const Zonotope &held = S.as<Zonotope>();
//           Set T = S + Set(I);
//           Interval B = S->interval();
//
// Inputs:
//           Z - a set of any class, copied into the Set
//           shared - a set that is owned elsewhere, held by a std::shared_ptr that the Set shares
//           I - a set of any class
//
// Outputs:
//           S - the set, of the class of Z
//           zonotope - whether the held set is a Zonotope
//           held - the held set as its class
//           T - the sum of S and I
//           B - the interval hull of S
//
// See also: sets/cont_set/cont_set.h, sets/registry.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB is dynamically typed and needs no wrapper for a set of unknown class.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"

#include <concepts>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace cora::sets {

/// A set whose class is known only at run time: an immutable value that holds any set class.
class Set {
  public:
    /// Holds a copy of any set (moved in where possible).
    template <class S, class = std::enable_if_t<std::is_base_of_v<ContSet, std::decay_t<S>> &&
                                                !std::is_same_v<std::decay_t<S>, Set>>>
    Set(S &&set) : set_(std::make_shared<const std::decay_t<S>>(std::forward<S>(set))) {}

    /// Shares a set that is owned elsewhere (a Python object keeps itself alive through `set`).
    explicit Set(std::shared_ptr<const ContSet> set) : set_(std::move(set)) {}

    /// The set as the abstract class.
    const ContSet &get() const noexcept { return *set_; }

    /// The set as the abstract class, implicitly.
    operator const ContSet &() const noexcept { return *set_; }

    /// Calls a member of the abstract class on the set.
    const ContSet *operator->() const noexcept { return set_.get(); }

    /// The set as the abstract class.
    const ContSet &operator*() const noexcept { return *set_; }

    /// The class of the set, as an id.
    ClassId class_id() const noexcept { return set_->class_id(); }

    /// The name of the class of the set.
    std::string class_name() const { return set_->class_name(); }

    /// Whether the set is of class S; classes defined outside the library all have ClassId::custom,
    /// so for them the class is told by the type of the object.
    template <class S>
    bool is() const noexcept {
        if constexpr (S::kClassId == ClassId::custom) {
            return dynamic_cast<const S *>(set_.get()) != nullptr;
        } else {
            return set_->class_id() == S::kClassId;
        }
    }

    /// The set as its class S; an error if it is of another class.
    template <class S>
    const S &as() const {
        if (!is<S>()) {
            CORA_FAIL(Error::wrong_value, "the set is a " + class_name() + ", not a " +
                                              cora::sets::class_name(S::kClassId) +
                                              "; ask with is<...>() first");
        }
        return static_cast<const S &>(*set_);
    }

  private:
    std::shared_ptr<const ContSet> set_;
};


// Operators of the classes ---------------------------------------------------------------------

/// A set class: derived from ContSet, but not the abstract class itself.
template <class S>
concept SetClass = std::derived_from<S, ContSet> && !std::same_as<S, ContSet>;

/// The sum of a set class S and an operand T (a set or a point) that its plus accepts: s.plus(t).
template <class S, class T>
    requires(SetClass<S> && (SetClass<T> || std::same_as<T, Tensor>) &&
             requires(const S &s, const T &t) { s.plus(t); })
auto operator+(const S &s, const T &t) {
    return s.plus(t);
}

/// The sum v + s: the set s translated by the point v.
template <class S>
    requires(SetClass<S> && requires(const S &s, const Tensor &v) { s.plus(v); })
auto operator+(const Tensor &v, const S &s) {
    return s.plus(v);
}

/// The set s shifted by the point v: s translated by -v.
template <class S>
    requires(SetClass<S> && requires(const S &s, const Tensor &v) { s.plus(v); })
auto operator-(const S &s, const Tensor &v) {
    return s.plus(v * -1.0);
}

/// The image M * s of a set under a matrix M (a Tensor or an Interval), in the class of s.
template <class S, class M>
    requires(SetClass<S> && (std::same_as<M, Tensor> || std::same_as<M, Interval>) &&
             requires(const S &s, const M &m) { s.linear_map(m); })
auto operator*(const M &m, const S &s) {
    return s.linear_map(m);
}

/// The set scaled by the number f from the left (ContSet::times), in its own class.
template <class S>
    requires SetClass<S>
S operator*(double f, const S &s) {
    return static_cast<const ContSet &>(s).times(f).template as<S>();
}

/// The set scaled by the number f from the right (ContSet::times), in its own class.
template <class S>
    requires SetClass<S>
S operator*(const S &s, double f) {
    return f * s;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
