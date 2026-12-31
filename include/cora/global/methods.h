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
//           table.share(owner, argument, first);
//           Methods<R(Args...)>::Given given(table, name, f);
//           priv_require_result(ok, name, what);
//
// Inputs:
//           owner - the operation, {typeid(Zonotope), "Zonotope", "volume"}
//           doc - what the page help("register") says about it
//           builtins - the methods of the library: name, description, function
//           check - what the result of an own method is checked for; optional
//           name - the name of a method
//           f - an own method, with the arguments of the table or the first of them
//           replace - whether an own method of the name is replaced; optional, default: false
//           argument - the argument by which the other owner chooses; optional
//           first - the default of the other owner; optional
//           ok - whether the result of the own method `name` passed one check
//           what - what it returned, if not: "a zonotope of dimension 3 for one of dimension 2"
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
#include <iterator>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora {
// Calling a method --------------------------------------------------------------------------------

namespace detail {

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


// The check of an own result ----------------------------------------------------------------------

/// Raises Error::wrong_value for an own method whose result failed a check: what it returned.
inline void priv_require_result(bool ok, const std::string &name, const std::string &what) {
    if (!ok) {
        CORA_FAIL(Error::wrong_value, "the method '" + name + "' returned " + what);
    }
}


// The table ---------------------------------------------------------------------------------------

/// The name that stands for a method given in place of a name.
inline constexpr const char *kGiven = "<given>";


/// The methods of one operation by name, made for the signature of a method.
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
        BuiltIn(std::string key, std::string line, const F &f)
            : name(std::move(key)), description(std::move(line)), run(function_of(f)) {}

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
    Methods(Owner owner, RegistryDoc doc, const std::vector<BuiltIn> &builtins, Check check = {},
            const std::string &argument = "method")
        : owners_{std::move(owner)}, check_(std::move(check)),
          // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
          registry_(*new Registry<Function>(argument, "method", std::move(doc))) {
        places_.emplace_back(&registry_, owners_.front());
        for (const BuiltIn &b : builtins) {
            builtins_.emplace_back(b.name, b.run);
            registry_.add_built_in(owners_.front(), b.name, b.run,
                                   {b.description, {}, "", "C++", "", ""});
        }
    }

    /// Makes the table also the one of `owner`, another operation that chooses among the same
    /// methods by `argument`, with `first` as its default; an own method is then one of each.
    /// Call it before an own method is added.
    Methods &share(Owner owner, const std::string &argument = "method",
                   const std::string &first = "") {
        Registry<Function> *registry = &registry_;
        for (const auto &[other, place] : places_) {
            if (other->argument() == argument) {
                registry = other;
            }
        }
        if (registry->argument() != argument) {
            // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
            registry = new Registry<Function>(argument, "method", registry_.doc());
        }
        std::vector<Choice> choices = registry_.list(owners_.front());
        // the default of this operation comes first, the others keep their order
        const auto at = std::find_if(choices.begin(), choices.end(),
                                     [&](const Choice &c) { return c.name == first; });
        if (at != choices.end()) {
            std::rotate(choices.begin(), at, std::next(at));
        }
        for (const Choice &c : choices) {
            registry->add_built_in(owner, c.name, registry_.find(owners_.front(), c.name),
                                   {c.description, {}, "", "C++", "", ""});
        }
        places_.emplace_back(registry, owner);
        owners_.push_back(std::move(owner));
        return *this;
    }

    /// The operations with the arguments that choose among these methods, "Class.operation:arg".
    std::vector<std::string> keys() const {
        std::vector<std::string> out;
        out.reserve(places_.size());
        for (const auto &[registry, owner] : places_) {
            out.push_back(owner.name() + ":" + registry->argument());
        }
        return out;
    }

    /// While it lives, the name kGiven stands for `f` in this table, on this thread: how a method
    /// given in place of a name reaches the operation.
    class Given {
      public:
        Given(const Methods &table, const std::string &name, const Function &f)
            : before_(given_slot()), run_(table.checked(name, f)) {
            given_slot() = {&table, &run_};
        }
        ~Given() { given_slot() = before_; }
        Given(const Given &) = delete;
        Given &operator=(const Given &) = delete;

      private:
        std::pair<const void *, const void *> before_;
        Function run_;
    };

    /// The operation.
    const Owner &owner() const { return owners_.front(); }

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
        const Function own = checked(name, f);
        for (const auto &[registry, owner] : places_) {
            registry->add(owner, name, own, doc, replace);
        }
    }

    /// Raises Error::wrong_value with all names if there is no method of the name.
    void require(const std::string &name) const {
        if (built_in(name) == nullptr && given(name) == nullptr) {
            (void)registry_.find(owner(), name);
        }
    }

    /// Whether there is a method of the name.
    bool has(const std::string &name) const {
        return built_in(name) != nullptr || given(name) != nullptr ||
               registry_.try_find(owner(), name).has_value();
    }

    /// Whether the method of the name is one of the library.
    bool has_built_in(const std::string &name) const { return built_in(name) != nullptr; }

    /// Calls the method of the name; an unknown one raises Error::wrong_value with all names.
    R call(const std::string &name, Args... args) const {
        // a method of the library is never replaced: found without the lock and without a copy
        if (const Function *f = built_in(name)) {
            return (*f)(std::forward<Args>(args)...);
        }
        if (const Function *f = given(name)) {
            return (*f)(std::forward<Args>(args)...);
        }
        return registry_.find(owner(), name)(std::forward<Args>(args)...);
    }

    /// Calls an own method that is not registered, with the check of its result; `name` stands for
    /// it in the errors.
    R call_own(const std::string &name, const Function &f, Args... args) const {
        return checked(name, f)(std::forward<Args>(args)...);
    }

  private:
    /// The method of the library of the name; null if it is none.
    const Function *built_in(const std::string &name) const {
        for (const auto &[known, run] : builtins_) {
            if (known == name) {
                return &run;
            }
        }
        return nullptr;
    }

    /// The given function if `name` stands for it in this table, else null.
    const Function *given(const std::string &name) const {
        return name == kGiven && given_slot().first == this
                   ? static_cast<const Function *>(given_slot().second)
                   : nullptr;
    }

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

    /// The operations.
    std::vector<Owner> owners_;
    /// The check of an own result; empty for none.
    Check check_;
    /// The names and the functions.
    Registry<Function> &registry_;
    /// The methods of the library, fixed once the table is made.
    std::vector<std::pair<std::string, Function>> builtins_;
    /// Where an own method is added: the registry of the argument, and the operation.
    std::vector<std::pair<Registry<Function> *, Owner>> places_;
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
