// registry - the methods of one kind by owner and name, with the rules every registry shares
//
// A registry holds the methods that can be chosen by name for one argument of the library (the
// algorithm `alg` of LinearSys.reach, the backend of `backend`), each under its owner: the
// operation of a class, or a function of the library. The rules are written once, in
// registry.cpp: a name is made of letters, digits, '_', '-' and '.' and does not start with a
// digit; a taken name is an error unless `replace` is set, and a built-in name is never replaced;
// an unknown name raises Error::wrong_value with the names registered at that time and the closest
// one; a method registered for a class is found for its subclasses (declare_base). One short lock
// guards a registry and is never held while a method runs. A registry is never destroyed, so that
// a method written in Python is not freed after the interpreter has ended. Each registry lists
// itself (registries()), so that choices() finds the arguments of every function without a list.
//
// Syntax:
//           Registry<M> &registry = *new Registry<M>("alg", "alg");
//           previous = registry.add(owner, name, method, doc);
//           previous = registry.add(owner, name, method, doc, replace);
//           registry.add_built_in(owner, name, method, doc);
//           method = registry.find(owner, name);
//           found = registry.try_find(owner, name);
//           list = registry.list(owner);
//           declare_base(typeid(Derived), typeid(Base));
//           all = registries();
//
// Inputs:
//           owner - what the method belongs to: a class and its operation, or a function
//           name - the name of the method
//           method - what the registry stores: a factory, an algorithm, a function
//           doc - the description, the options and the place of registration of the method
//           replace - whether a taken name is replaced; optional, default: false
//
// Outputs:
//           previous - the method that `replace` replaced, none if the name was free
//           method - the method of the name, for the owner or one of its base classes
//           found - the same, none for an unknown name
//           list - the entries of the owner and of its base classes, in the order of registration
//           all - every registry, in the order they were made
//
// See also: global/help.h (choices, help), dynamics/dynamics/algorithms/register_algorithm.h,
//           global/tensor/backend_registry.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/options.h"

#include <memory>
#include <optional>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

namespace cora {
// What a registry holds ---------------------------------------------------------------------------

/// What a method belongs to: the operation of a class (LinearSys.reach), or a function of the
/// library (backend). Two owners are the same if their class and their operation are.
struct Owner {
    /// The class, told apart by its type and not by its name; void for a function of no class.
    std::type_index type = typeid(void);
    /// The name of the class in the texts, "LinearSys"; empty for a function.
    std::string class_name;
    /// The operation, "reach", or the function, "backend".
    std::string operation;

    /// The name in every text: "LinearSys.reach", or the name of the function.
    std::string name() const;

    /// Whether both are the operation of the same class.
    bool operator==(const Owner &other) const;
};

/// What a method says about itself when it is registered.
struct MethodDoc {
    /// One line: what the method does; empty if it says nothing.
    std::string description;
    /// Its options: names, types, defaults, limits and descriptions.
    std::vector<OptionInfo> options;
    /// Where it was registered, "my_file.py:12", as the user sees the file; empty if unknown.
    std::string source;
    /// The language it is written in, "C++" or "Python".
    std::string language = "C++";
    /// How a C++ call writes it, "alg::Standard"; empty if it has no C++ form.
    std::string call;
    /// What its author promises of its result: "outer", "inner", "exact"; empty for nothing.
    std::string guarantee;
};

/// One entry of a table of choices: a registered method, or a member of a class in the help.
struct Choice {
    /// The name, as a call writes it.
    std::string name;
    /// One line: what it does; empty if it says nothing.
    std::string description;
    /// Its options, for a registered method.
    std::vector<OptionInfo> options;
    /// Where it was registered ("built-in", "my_file.py:12"); for a member of a class, the class
    /// it is inherited from, empty for its own.
    std::string source;
    /// Whether it is the default of its argument.
    bool is_default = false;
    /// Whether the library registered it.
    bool built_in = false;
    /// The function it is chosen for, "LinearSys.reach"; for a member, its class.
    std::string function;
    /// The argument it is chosen by, "alg"; for a member, its group, "methods".
    std::string argument;
    /// The language it is written in, "C++" or "Python".
    std::string language = "C++";
    /// How a C++ call writes it, "alg::Standard"; empty if it has no C++ form.
    std::string call;
    /// What its author promises of its result: "outer", "inner", "exact"; empty for nothing.
    std::string guarantee;
};


/// What a registry says about itself on the page help("register").
struct RegistryDoc {
    /// What can be registered, "an algorithm of an operation that takes `alg`".
    std::string what;
    /// How Python registers one, with a short example, one line per line of code.
    std::string python;
    /// How C++ registers one, with a short example.
    std::string cpp;
};


// The rules of every registry ---------------------------------------------------------------------

/// The part of a registry that does not depend on what it stores: the names, the owners, the rules
/// and the lock (registry.cpp). The method is stored as a pointer without its type.
class RegistryBase {
  public:
    /// A registry of the argument `argument` ("alg"), whose messages call a method a `noun`
    /// ("alg", "backend"), described by `doc`; it lists itself in registries().
    RegistryBase(std::string argument, std::string noun, RegistryDoc doc = {});

    /// A registry is never destroyed; this only keeps the compiler content.
    virtual ~RegistryBase() = default;

    /// Not copied: the list of registries points to it.
    RegistryBase(const RegistryBase &) = delete;
    /// Not assigned either.
    RegistryBase &operator=(const RegistryBase &) = delete;

    /// The argument the methods are chosen by, "alg".
    const std::string &argument() const { return argument_; }

    /// What the messages call one method, "alg" or "backend".
    const std::string &noun() const { return noun_; }

    /// What the registry says about itself.
    const RegistryDoc &doc() const { return doc_; }

    /// The owners that have a method, in the order of their first registration.
    std::vector<Owner> owners() const;

    /// The entries of `owner` and of its base classes, in the order of registration.
    std::vector<Choice> list(const Owner &owner) const;

    /// The names of the entries of `owner` and of its base classes.
    std::vector<std::string> names(const Owner &owner) const;

    /// The message of an unknown name: the owner, the name, the closest one and all of them.
    std::string unknown(const Owner &owner, const std::string &name) const;

  protected:
    /// Adds a method; the checks of add. Returns the method replaced, null if the name was free.
    std::shared_ptr<const void> add_entry(const Owner &owner, const std::string &name,
                                          std::shared_ptr<const void> method, const MethodDoc &doc,
                                          bool replace, bool built_in);

    /// The method of a name for the owner or one of its base classes; null if there is none.
    std::shared_ptr<const void> find_entry(const Owner &owner, const std::string &name) const;

  private:
    /// The entries and the lock (registry.cpp).
    struct Table;

    /// The argument of the methods.
    std::string argument_;
    /// What a method is called in the messages.
    std::string noun_;
    /// What the registry says about itself.
    RegistryDoc doc_;
    /// The entries, never destroyed.
    Table *table_;
};

/// Every registry, sorted by its argument and its first operation.
std::vector<const RegistryBase *> registries();

/// The table and the function that is given in place of a name, of the calling thread: in the
/// library, so that a module with hidden symbols sees the same one.
std::pair<const void *, const void *> &given_slot();

/// Says that the class `derived` derives from `base`: the methods of an owner of `base` are found
/// for the same operation of `derived`.
void declare_base(std::type_index derived, std::type_index base);


// The registry ------------------------------------------------------------------------------------

/// The methods of one kind (an algorithm factory, a backend factory, a function), by owner and
/// name. Make it with new and never destroy it (see the description of the file).
template <class Method>
class Registry : public RegistryBase {
  public:
    using RegistryBase::RegistryBase;

    /// Adds `method` under `name` for `owner`; a taken name raises Error::wrong_value unless
    /// `replace` is set, a built-in name always. Returns the method replaced, if any.
    std::optional<Method> add(const Owner &owner, const std::string &name, Method method,
                              const MethodDoc &doc = {}, bool replace = false) {
        return aux_unpack(add_entry(owner, name, aux_pack(std::move(method)), doc, replace, false));
    }

    /// Adds a method of the library, which can never be replaced; the first of an owner is the
    /// default of its argument.
    void add_built_in(const Owner &owner, const std::string &name, Method method,
                      const MethodDoc &doc = {}) {
        add_entry(owner, name, aux_pack(std::move(method)), doc, false, true);
    }

    /// The method of `name` for `owner` or one of its base classes; an unknown name raises
    /// Error::wrong_value with the registered names.
    Method find(const Owner &owner, const std::string &name) const {
        std::optional<Method> found = try_find(owner, name);
        if (!found) {
            CORA_FAIL(Error::wrong_value, unknown(owner, name));
        }
        return std::move(*found);
    }

    /// The method of `name` for `owner` or one of its base classes; none for an unknown name.
    std::optional<Method> try_find(const Owner &owner, const std::string &name) const {
        return aux_unpack(find_entry(owner, name));
    }

  private:
    /// The method behind a pointer without its type.
    static std::shared_ptr<const void> aux_pack(Method method) {
        return std::make_shared<const Method>(std::move(method));
    }

    /// The method a pointer without its type holds; none for null.
    static std::optional<Method> aux_unpack(const std::shared_ptr<const void> &pointer) {
        if (!pointer) {
            return std::nullopt;
        }
        return *std::static_pointer_cast<const Method>(pointer);
    }
};

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
