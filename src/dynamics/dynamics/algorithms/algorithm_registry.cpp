// algorithm_registry - the registry of the algorithms; the built-in ones register on first use
//
// The registry of the argument `alg` of every operation (register_algorithm.h). It is made on the
// first call of algorithm_registry() and then registers the built-in algorithms, one function per
// operation (built_in.h), while a flag of the thread says that what is registered is built in. A
// registration of one's own made before that call first registers the built-in ones, so that a
// built-in name can never be taken. The description of a struct is the first sentence of its
// comment (help.h), its name in a message the name of its type without namespaces.
//
// Syntax:
//           Registry<AlgorithmEntry> &registry = algorithm_registry();
//           detail::register_entry(owner, name, entry, doc, replace);
//           label = detail::type_label(typeid(alg::Standard));
//           where = detail::source_of(std::source_location::current());
//
// Inputs:
//           owner - the operation
//           name - the name of the algorithm
//           entry - its factories
//           doc - its description, options and source
//           replace - whether a taken name is replaced
//
// Outputs:
//           registry - the algorithms of every operation
//           label - "Standard"
//           where - "my_file.cpp:12"
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, built_in.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/registry.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <cstdlib>
#include <source_location>
#include <string>
#include <typeinfo>
#include <utility>

#if defined(__GNUG__) || defined(__clang__)
#include <cxxabi.h>
#endif

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether this thread registers the library's own algorithms.
thread_local bool registering_built_ins = false;

/// What the registry of the algorithms says about itself on the page help("register").
RegistryDoc aux_doc() {
    return {"an algorithm of reach, simulate, verify, identify or conform",
            "  @cora.dynamics.register_algorithm(LinearSys.reach, \"my_euler\")\n"
            "  def my_euler(sys, problem, time_step: TimeStep = 0.01): ...\n"
            "  R = sys.reach(problem, my_euler(time_step=0.1))",
            "  struct MyEuler { double time_step = 0.01; ...fields(), run(sys, problem) };\n"
            "  cora::dynamics::register_algorithm<MyEuler>(&LinearSys::reach, \"my_euler\");\n"
            "  R = sys.reach(problem, \"my_euler\", {{\"time_step\", 0.1}});"};
}

/// The registry without the built-in algorithms; made once, never destroyed.
Registry<AlgorithmEntry> &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see registry.h
    static Registry<AlgorithmEntry> &table = *new Registry<AlgorithmEntry>("alg", "alg", aux_doc());
    return table;
}

/// Registers the library's own algorithms, once per program.
bool aux_built_ins() {
    // the flag is set while the built-in ones register, and cleared also if one raises
    struct Flag {
        Flag() { registering_built_ins = true; }
        ~Flag() { registering_built_ins = false; }
        Flag(const Flag &) = delete;
        Flag &operator=(const Flag &) = delete;
    } const flag;
    // the linear systems, in continuous and discrete time
    detail::register_linear_sys_reach();
    detail::register_linear_sys_simulate();
    detail::register_linear_sys_simulate_random();
    detail::register_linear_sys_reach_backward();
    detail::register_linear_sys_verify();
    detail::register_linear_sys_identify();
    detail::register_linear_sys_dt_reach();
    detail::register_linear_sys_dt_conform();
    detail::register_linear_sys_dt_isconform();
    detail::register_linear_sys_dt_observe();
    detail::register_linear_sys_dt_identify();
    // the nonlinear systems
    detail::register_nonlinear_sys_reach();
    detail::register_nonlinear_sys_simulate();
    detail::register_nonlinear_sys_simulate_random();
    detail::register_nonlinear_sys_identify();
    detail::register_nonlinear_sys_dt_reach();
    detail::register_nonlinear_sys_dt_conform();
    detail::register_nonlinear_sys_dt_identify();
    // the parametric systems, the ARX models, the algebraic and hybrid systems
    detail::register_lin_param_sys_reach();
    detail::register_lin_prob_sys_reach();
    detail::register_nonlin_param_sys_reach();
    detail::register_nonlinear_arx_reach();
    detail::register_nonlinear_arx_conform();
    detail::register_nonlinear_arx_identify();
    detail::register_linear_arx_conform();
    detail::register_linear_arx_identify();
    detail::register_nonlin_das_sys_reach();
    detail::register_nonlin_das_sys_simulate();
    detail::register_hybrid_automaton_reach();
    detail::register_hybrid_automaton_identify();
    return true;
}

/// Where the last part of a type name starts: after its last "::" or space.
std::size_t aux_last_part(const std::string &full) {
    const std::size_t colon = full.rfind("::");
    const std::size_t space = full.rfind(' ');
    if (colon != std::string::npos) {
        return colon + 2;
    }
    return space != std::string::npos ? space + 1 : 0;
}

/// The name of a type with its namespaces, as the compiler spells it.
std::string aux_demangled(const std::type_info &type) {
#if defined(__GNUG__) || defined(__clang__)
    int status = 0;
    char *text = abi::__cxa_demangle(type.name(), nullptr, nullptr, &status);
    const std::string out = status == 0 && text != nullptr ? text : type.name();
    std::free(text); // NOLINT(cppcoreguidelines-no-malloc): the demangler allocates with malloc
    return out;
#else
    return type.name();
#endif
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The registry ------------------------------------------------------------------------------------

Registry<AlgorithmEntry> &algorithm_registry() {
    // 1. the built-in algorithms are registered on the first call, once
    static const bool loaded = aux_built_ins();
    (void)loaded;
    // 2. result
    return aux_table();
}

namespace detail {
// The registrations -------------------------------------------------------------------------------

void register_entry(const Owner &owner, const std::string &name, AlgorithmEntry entry,
                    const MethodDoc &doc, bool replace) {
    // 1. the library's own algorithms
    if (registering_built_ins) {
        aux_table().add_built_in(owner, name, std::move(entry), doc);
        return;
    }
    // 2. one's own, after the built-in ones
    algorithm_registry().add(owner, name, std::move(entry), doc, replace);
}

std::string type_label(const std::type_info &type) {
    // 1. the name as the compiler spells it
    const std::string full = aux_demangled(type);
    // 2. result: without its namespaces and without "struct " (MSVC)
    return full.substr(aux_last_part(full));
}

std::string first_sentence(const std::string &qualified) {
    // 1. the comment of the declaration, its first sentence
    return cora::first_sentence_of(qualified);
}

std::string source_of(const std::source_location &where) {
    // 1. the file without its folders, and the line
    const std::string file = where.file_name();
    const std::size_t slash = file.find_last_of("/\\");
    // 2. result
    return file.substr(slash == std::string::npos ? 0 : slash + 1) + ":" +
           std::to_string(where.line());
}

void refuse_overload(const Owner &owner, const std::string &name) {
    // 1. the algorithm exists, but not for these arguments
    CORA_FAIL(Error::wrong_value, "the alg '" + name + "' of " + owner.name() +
                                      " does not take this kind of set or these arguments");
}

} // namespace detail
} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
