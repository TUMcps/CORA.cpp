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
//           f - an own method, with the arguments of the table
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

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cora {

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
        /// The name it is chosen by.
        std::string name;
        /// One line: what it does, and when to choose it.
        std::string description;
        /// The method.
        Function run;
    };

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

    /// Adds an own method; a taken name raises Error::wrong_value unless `replace` is set, a name
    /// of the library always.
    void add(const std::string &name, const Function &f, const MethodDoc &doc = {},
             bool replace = false) {
        if (!f) {
            CORA_FAIL(Error::wrong_value, "the method '" + name + "' is an empty function");
        }
        registry_.add(owner_, name, checked(name, f), doc, replace);
    }

    /// Raises Error::wrong_value with all names if there is no method of the name.
    void require(const std::string &name) const { (void)registry_.find(owner_, name); }

    /// Calls the method of the name; an unknown one raises Error::wrong_value with all names.
    R call(const std::string &name, Args... args) const {
        return registry_.find(owner_, name)(std::forward<Args>(args)...);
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
