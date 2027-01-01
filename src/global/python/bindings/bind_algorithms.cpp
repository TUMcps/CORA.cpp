// bind_algorithms - the built-in algorithms as Python classes: cora.dynamics.alg
//
// Every struct of the algorithm variants that Python runs (LinearReach, NonlinearReach, ...) is one
// class of the submodule alg, named as in C++: alg.Standard(time_step=0.1). Its keywords are the
// fields of the struct, read with the same conversions as the keywords of reach, so an unknown one
// is refused with the closest name; its attributes read and set them. The values are checked when
// the system runs it, by the same validate_options as in C++. A system's operation takes the
// object in place of a name (bindings.h, run_with_kwargs).
//
// See also: bindings/bindings.h, cora/dynamics/alg.py, algorithm.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/linear_sys/algorithms/adaptive.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/algorithms/inner.h"
#include "cora/dynamics/linear_sys/algorithms/linear_backward.h"
#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_isconform.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_reach.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/nonlinear_sys/algorithms/nonlinear_reach.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_reach.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A value of a field as Python shows it: the name of an enum value, else the value itself.
template <class T>
py::object aux_to_python(const T &value) {
    if constexpr (std::is_same_v<T, alg::LinearStep>) {
        return py::str(value == alg::LinearStep::cora          ? "cora"
                       : value == alg::LinearStep::closed_form ? "closed_form"
                                                               : "coralean");
    } else if constexpr (std::is_same_v<T, alg::Curvature>) {
        return py::str(value == alg::Curvature::automatic ? "auto"
                       : value == alg::Curvature::matrix  ? "matrix"
                                                          : "speed");
    } else if constexpr (std::is_same_v<T, alg::ErrorBound>) {
        return py::str(value == alg::ErrorBound::region ? "region" : "loop");
    } else {
        return py::cast(value);
    }
}

/// The text of an algorithm object: alg.Standard(time_step=0.1, taylor_terms=10, ...).
template <class A>
std::string aux_repr(const A &a, const std::string &label) {
    std::string out = "alg." + label + "(";
    bool first = true;
    std::apply(
        [&](const auto &...f) {
            ((out += (first ? "" : ", ") + std::string(f.name) + "=" +
                     std::string(py::repr(aux_to_python(a.*(f.member)))),
              first = false),
             ...);
        },
        A::fields());
    return out + ")";
}

/// Binds the struct A as the class of its type name, once (a struct of several variants).
template <class A>
void aux_bind(py::module_ &m) {
    if (py::detail::get_type_info(typeid(A)) != nullptr) {
        return;
    }
    const std::string label = dynamics::detail::type_label(typeid(A));
    py::class_<A> cls(m, label.c_str(), dynamics::detail::first_sentence(label).c_str());
    // built from keywords: the fields of the struct, any other is refused
    cls.def(py::init([label, call = "alg." + label](const py::kwargs &kwargs) {
                const cora::detail::NamedCall named(call.c_str()); // the messages name alg.<label>
                py::dict rest;
                for (const auto &item : kwargs) {
                    rest[item.first] = item.second;
                }
                A a = fill_checked(A{}, rest);
                refuse_leftovers(rest, field_names<A>());
                return a;
            }),
            "The algorithm with the options given by keyword; the others keep their defaults.");
    // one attribute per field, read and set with the conversions of the keywords
    std::apply(
        [&](const auto &...f) {
            ((cls.def_property(
                 f.name, [f](const A &a) { return aux_to_python(a.*(f.member)); },
                 [f](A &a, const py::object &value) {
                     using T = std::decay_t<decltype(a.*(f.member))>;
                     a.*(f.member) = value_of<T>(value, f.name);
                 },
                 *f.option.description() != '\0' ? f.option.description() : "An option of it")),
             ...);
        },
        A::fields());
    // the name it is registered under, and the text
    cls.def_property_readonly_static(
        "name", [](const py::object &) { return std::string(A::name); },
        "The name it is registered under, as a call by name writes it");
    cls.def("__repr__", [label](const A &a) { return aux_repr(a, label); });
}

/// The limits of an option from Python's dict: min, max, min_open, max_open, finite, example.
option::Option aux_limits(const py::dict &d, std::string &example) {
    // the bounds, each one optional
    option::Option o;
    if (d.contains("min") && !d["min"].is_none()) {
        o.min = py::cast<double>(d["min"]);
    }
    if (d.contains("max") && !d["max"].is_none()) {
        o.max = py::cast<double>(d["max"]);
    }
    o.min_open = d.contains("min_open") && py::cast<bool>(d["min_open"]);
    o.max_open = d.contains("max_open") && py::cast<bool>(d["max_open"]);
    o.finite = d.contains("finite") && py::cast<bool>(d["finite"]);
    // the example is kept by the caller, the option points to it
    example =
        d.contains("example") && !d["example"].is_none() ? py::cast<std::string>(d["example"]) : "";
    o.example = example.empty() ? nullptr : example.c_str();
    return o;
}

/// "" if `value` is one of the choices, else the message of C++ with their descriptions.
std::string aux_violation_of_choice(const std::vector<std::pair<std::string, std::string>> &choices,
                                    const std::string &value) {
    option::Option o;
    for (std::size_t k = 0; k < choices.size() && k < option::max_described; ++k) {
        o.described[k] = {choices[k].first.c_str(), choices[k].second.c_str()};
    }
    return option::violation_of_choice(o, value);
}

/// The limits of a common option as Python's dict (common_options.h); none for another name.
py::object aux_common_option(const std::string &name) {
    namespace o = alg::options;
    const std::vector<std::pair<const char *, option::Option>> common = {
        {"time_step", o::time_step},
        {"taylor_terms", o::taylor_terms},
        {"zonotope_order", o::zonotope_order},
        {"tensor_order", o::tensor_order},
        {"error_order", o::error_order},
        {"intermediate_order", o::intermediate_order},
        {"krylov_error", o::krylov_error},
        {"krylov_step", o::krylov_step},
        {"fuel", o::fuel},
        {"intermediate_terms", o::intermediate_terms},
        {"max_iterations", o::max_iterations}};
    // the entry of the name, as a dict
    for (const auto &[key, limits] : common) {
        if (name == key) {
            py::dict d;
            d["min"] = limits.min ? py::object(py::float_(*limits.min)) : py::object(py::none());
            d["max"] = limits.max ? py::object(py::float_(*limits.max)) : py::object(py::none());
            d["min_open"] = limits.is_min_open();
            d["max_open"] = limits.is_max_open();
            d["finite"] = limits.is_finite();
            d["doc"] = limits.description();
            d["kind"] = limits.kind != nullptr ? py::object(py::str(limits.kind)) : py::none();
            d["at_most_problem"] = limits.at_most_problem != nullptr
                                       ? py::object(py::str(limits.at_most_problem))
                                       : py::object(py::none());
            d["example"] = limits.example != nullptr ? py::object(py::str(limits.example))
                                                     : py::object(py::none());
            return d;
        }
    }
    return py::none();
}

/// Binds every alternative of the variant V.
template <class V, std::size_t... I>
void aux_bind_variant(py::module_ &m, std::index_sequence<I...>) {
    (aux_bind<std::variant_alternative_t<I, V>>(m), ...);
}

/// Binds every alternative of each variant.
template <class... V>
void aux_bind_variants(py::module_ &m) {
    (aux_bind_variant<V>(m, std::make_index_sequence<std::variant_size_v<V>>()), ...);
}

/// The Python function `_check_option`.
auto aux_check_option(const std::string &label, const std::string &name, double value,
                      bool integral, const py::dict &limits, const std::string &call) {
    std::string example;
    const option::Option o = aux_limits(limits, example);
    const std::string wrong =
        option::violation_of_number(o, value, integral, option::show_number(value));
    if (!wrong.empty()) {
        option::refuse(label, name, wrong, o, call);
    }
}

/// The Python function `_violation_of_problem`.
auto aux_violation_of_problem(const std::string &name, const py::dict &limits, double value,
                              bool integral, const std::string &bound_name, double bound) {
    std::string example;
    const option::Option o = aux_limits(limits, example);
    return option::violation_of_problem(name, o, value, integral, bound_name, bound);
}

/// The Python function `_check_rules`.
auto aux_check_rules(const std::string &label,
                     const std::vector<std::tuple<std::string, std::string, double>> &given) {
    std::vector<option::Given> values;
    values.reserve(given.size());
    for (const auto &[kind, name, value] : given) {
        values.push_back({kind, name, value});
    }
    option::check_rules(label, values);
}

/// The Python function `_collect_steps`: the sets of the steps that a generator yields.
ReachSet<> aux_collect_steps(const py::object &generator, const sets::Zonotope &initial_set) {
    return alg::collect(GeneratorSteps(generator, initial_set));
}

/// The Python function `_fail`.
auto aux_fail(const std::string &message, bool unknown) {
    CORA_FAIL(unknown ? Error::redundant_name_value_pair : Error::wrong_value, message);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_algorithms(py::module_ &m) {
    // Algorithms ----------------------------------------------------------------------------------

    py::module_ algorithms = m.def_submodule("alg", "The built-in algorithms, as classes.");
    aux_bind_variants<alg::LinearReach, std::variant<alg::Inner, alg::Adaptive>,
                      alg::LinearBackward, alg::LinearSimulate, alg::LinearVerify,
                      alg::DiscreteReach, alg::LinParamReach, alg::NonlinearReach,
                      std::variant<alg::InnerMinkdiff, alg::InnerScaling, alg::InnerProjection,
                                       alg::InnerParallelotope>, alg::NonlinearSimulate, alg::DaeReach,
                      alg::LinearSimulateRandom, alg::NonlinearSimulateRandom,
                      alg::LinearIsconform>(algorithms);


    // Option checks -------------------------------------------------------------------------------

    m.def("_did_you_mean", &did_you_mean, py::arg("name"), py::arg("known"),
          "\"; did you mean 'x'?\" for the closest known name, or \"\"");
    m.def("_common_option", &aux_common_option, py::arg("name"),
          "The limits of a common option (TimeStep, ...) as a dict; None for another name");
    m.def("_check_option", &aux_check_option, py::arg("label"), py::arg("name"), py::arg("value"),
          py::arg("integral"), py::arg("limits"), py::arg("call"),
          "Refuses a value outside the limits with the message of C++ (options.h)");
    m.def("_violation_of_problem", &aux_violation_of_problem, py::arg("name"), py::arg("limits"),
          py::arg("value"), py::arg("integral"), py::arg("bound_name"), py::arg("bound"),
          "\"\" if the value is at most the bound of the problem, else the message of C++");
    m.def("_violation_of_choice", &aux_violation_of_choice, py::arg("choices"), py::arg("value"),
          "\"\" if the value is one of the choices (name, description), else the message of C++");
    m.def("_check_rules", &aux_check_rules, py::arg("label"), py::arg("given"),
          "Refuses values that break a rule across the common options: given (kind, name, value)");
    m.def("_collect_steps", &aux_collect_steps, py::arg("generator"), py::arg("initial_set"),
          "The ReachSet of the steps that a generator of cora.dynamics.Step yields");
    m.def("_fail", &aux_fail, py::arg("message"), py::arg("unknown") = false,
          "Raises CORA's error: wrong_value, or redundant_name_value_pair for an unknown name");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
