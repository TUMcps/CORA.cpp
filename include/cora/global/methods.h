// methods - the methods of one operation, chosen by name: the library's and one's own
//
// An operation with a method argument, Zonotope.volume("alamo"), keeps its methods in one table.
// The library adds its own when the table is made, one line each, the default first; the operation
// calls the one of the given name, so a method is written once and its name stands in one place:
// the call, the error for an unknown name, choices() and help() all read the table. An own method
// is added with add (Python: cora.register) and called the same way. A name of the library is never
// replaced. The result of an own method passes the check of the table (its dimension, its size);
// that it encloses what it should is not checked, and it never counts as proven.
//
// Syntax:
//           Methods<Tensor(const Zonotope &, int)> table(owner, doc, builtins, check);
//           result = table.call(name, Z, order);
//           table.require(name);
//           table.add(name, f, doc, replace);
//
// Inputs:
//           owner - the operation, {typeid(Zonotope), "Zonotope", "volume"}
//           doc - what the page help("register") says about it
//           builtins - the methods of the library: name, description, function
//           check - what the result of an own method is checked for; optional
//           name - the name of a method
//           f - an own method, with the arguments of the table or the first of them
//           replace - whether an own method of the name is replaced; optional, default: false
//
// Outputs:
//           result - what the method returns
//
// See also: cora/global/registry.h, cora/global/help.h

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/registry.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora {
namespace detail {
// The arguments a method takes -------------------------------------------------------------------

/// Calls f with the first N of the arguments, N the most that f takes.
template <class R, std::size_t N, class F, class Tuple>
R call_with_first(const F &f, const Tuple &args) {
    return [&]<std::size_t... I>(std::index_sequence<I...>) -> R {
        if constexpr (std::is_invocable_v<const F &, std::tuple_element_t<I, Tuple>...>) {
            return f(std::get<I>(args)...);
        } else {
            static_assert(N > 0, "the method does not take the arguments of the operation");
            return call_with_first<R, N - 1>(f, args);
        }
    }(std::make_index_sequence<N>{});
}

} // namespace detail


// The table --------------------------------------------------------------------------------------

template <class Signature>
class Methods;

/// The methods of one operation; R(Args...) are its result and its arguments without the name.
template <class R, class... Args>
class Methods<R(Args...)> {
  public:
    /// A method.
    using Function = std::function<R(Args...)>;
    /// The check of the result of an own method, called with its name, the result, the arguments.
    using Check = std::function<void(const std::string &, const R &, const Args &...)>;

    /// A method of the library.
    struct BuiltIn {
        /// The name it is chosen by, one line on what it does and when to choose it, the method.
        template <class F>
        BuiltIn(std::string name, std::string description, const F &f)
            : name(std::move(name)), description(std::move(description)), run(function_of(f)) {}

        /// The name it is chosen by.
        std::string name;
        /// One line: what it does, and when to choose it.
        std::string description;
        /// The method.
        Function run;
    };

    /// The method as the table holds it: f takes all arguments of the operation, or the first ones.
    template <class F>
    static Function function_of(const F &f) {
        if constexpr (std::is_constructible_v<Function, F>) {
            return Function(f);
        } else {
            return [f](Args... args) -> R {
                return detail::call_with_first<R, sizeof...(Args)>(f, std::tuple<Args...>(args...));
            };
        }
    }

    /// The table of the operation `owner` with the methods of the library, the default first.
    Methods(Owner owner, RegistryDoc doc, const std::vector<BuiltIn> &builtins, Check check = {})
        : owner_(std::move(owner)), check_(std::move(check)),
          // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
          registry_(*new Registry<Function>("method", "method", std::move(doc))) {
        for (const BuiltIn &b : builtins) {
            registry_.add_built_in(owner_, b.name, b.run, {b.description, {}, "", "C++", "", ""});
        }
    }

    /// The operation.
    const Owner &owner() const { return owner_; }

    /// The argument that chooses the method, "method".
    const std::string &argument() const { return registry_.argument(); }

    /// Adds an own method, which takes all arguments or the first ones; a taken name raises
    /// Error::wrong_value unless `replace` is set, a name of the library always.
    template <class F>
    void add(const std::string &name, const F &method, const MethodDoc &doc = {},
             bool replace = false) {
        const Function f = function_of(method);
        if (!f) {
            CORA_FAIL(Error::wrong_value, "the method '" + name + "' is an empty function");
        }
        registry_.add(owner_, name, checked(name, f), doc, replace);
    }

    /// Raises Error::wrong_value with all names if there is no method of the name.
    void require(const std::string &name) const { (void)registry_.find(owner_, name); }

    /// Whether the method of the name is the library's; false for an unknown one.
    bool built_in(const std::string &name) const {
        const std::vector<Choice> all = registry_.list(owner_);
        return std::any_of(all.begin(), all.end(),
                           [&](const Choice &c) { return c.name == name && c.built_in; });
    }

    /// Calls the method of the name; an unknown one raises Error::wrong_value with all names.
    R call(const std::string &name, Args... args) const {
        return registry_.find(owner_, name)(std::forward<Args>(args)...);
    }

    /// Calls an own method that is not registered, with the check of its result; `name` stands for
    /// it in the errors.
    R call_own(const std::string &name, const Function &f, Args... args) const {
        return checked(name, f)(std::forward<Args>(args)...);
    }

  private:
    /// The method with the check of its result.
    Function checked(const std::string &name, const Function &f) const {
        if (!check_) {
            return f;
        }
        return [name, f, check = check_](Args... args) {
            R result = f(args...);
            check(name, result, args...);
            return result;
        };
    }

    /// The operation.
    Owner owner_;
    /// The check of an own result; empty for none.
    Check check_;
    /// The names and the functions.
    Registry<Function> &registry_;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
