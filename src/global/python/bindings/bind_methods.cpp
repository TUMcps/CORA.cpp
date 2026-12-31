// bind_methods - the tables of methods that take one written in Python
//
// See also: bindings/bind_methods.h, cora/_register.py

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bind_methods.h"

#include "cora/dynamics/neur_net_contr_sys/methods.h"
#include "cora/global/error.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/ellipsoid/methods.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/taylm/methods.h"
#include "cora/sets/zono_bundle/methods.h"
#include "cora/sets/zonotope/methods.h"
#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Python function `_register_method`: stores a function in the table of "Class.operation:arg".
void aux_register_method(const std::string &table, const std::string &name, const py::function &f,
                         std::size_t count, const std::string &description,
                         const std::string &source, const std::string &guarantee, bool replace) {
    const auto found = method_stores().find(table);
    if (found == method_stores().end()) {
        CORA_FAIL(Error::wrong_value, table + " takes no own method");
    }
    if (!guarantee.empty() && guarantee != "outer" && guarantee != "inner" &&
        guarantee != "exact") {
        CORA_FAIL(Error::wrong_value,
                  "the guarantee must be 'outer', 'inner' or 'exact', got '" + guarantee + "'");
    }
    found->second(name, f, count, {description, {}, source, "Python", "", guarantee}, replace);
}

/// The Python function `_method_tables`: the keys of the tables.
std::vector<std::string> aux_method_tables() {
    std::vector<std::string> keys;
    for (const auto &[key, store] : method_stores()) {
        keys.push_back(key);
    }
    return keys;
}

} // namespace


// ===========================================  MAIN  =========================================== //

namespace cora::python {

std::map<std::string, StoreMethod> &method_stores() {
    // 1. filled by bind_table when the module is loaded
    static std::map<std::string, StoreMethod> stores;
    return stores;
}

std::size_t python_count(const py::function &f) {
    // 1. as cora.register counts them
    return py::cast<std::size_t>(py::module_::import("cora._register").attr("_count")(f));
}

std::string python_name(const py::function &f) {
    // 1. its own name, or the text Python prints for it
    return py::str(py::getattr(f, "__name__", py::repr(f)));
}

} // namespace cora::python

void bind_methods(py::module_ &m) {
    using sets::methods::ReduceOptions;
    py::class_<ReduceOptions>(m, "_ReduceOptions", "The further arguments of Zonotope.reduce")
        .def_readonly("order", &ReduceOptions::order, "The order as given")
        .def_readonly("filter_length1", &ReduceOptions::filter_length1, "The first filter")
        .def_readonly("filter_length2", &ReduceOptions::filter_length2, "The second filter")
        .def_readonly("option", &ReduceOptions::option, "The method of clustering");
    bind_table(sets::methods::zonotope_reduce());
    bind_table(dynamics::methods::neur_net_contr_sys_verify_split());
    bind_table(sets::methods::con_zonotope_intersect_strip());
    bind_table(sets::methods::zonotope_intersect_strip());
    bind_table(sets::methods::ellipsoid_plus());
    bind_table(sets::methods::ellipsoid_zonotope());
    bind_table(sets::methods::ellipsoid_enclose_points());
    bind_table(sets::methods::polytope_ellipsoid());
    bind_table(sets::methods::zonotope_polytope());
    bind_table(sets::methods::zonotope_enclose_points());
    bind_table(sets::methods::zonotope_ellipsoid());
    bind_table(sets::methods::zonotope_intersect());
    bind_table(sets::methods::zonotope_unite());
    bind_table(sets::methods::zonotope_mink_diff());
    bind_table(sets::methods::con_zonotope_mink_diff());
    bind_table(sets::methods::con_zonotope_zonotope());
    bind_table(sets::methods::polytope_contains());
    bind_table(sets::methods::con_zonotope_contains());
    bind_table(sets::methods::zono_bundle_contains());
    bind_table(sets::methods::zonotope_contains());
    bind_table(sets::methods::taylm_interval());
    bind_table(sets::methods::poly_zonotope_support_function());
    bind_table(sets::methods::con_poly_zono_interval());
    bind_table(sets::methods::con_poly_zono_support_function());
    bind_table(sets::methods::con_poly_zono_contraction());
    bind_table(sets::methods::polytope_reduce());
    bind_table(sets::methods::zonotope_reduce_under_approx());
    m.def("_register_method", &aux_register_method, py::arg("table"), py::arg("name"),
          py::arg("function"), py::arg("count"), py::arg("description"), py::arg("source"),
          py::arg("guarantee"), py::arg("replace"), "Stores a method of Python in its table");
    m.def("_method_tables", &aux_method_tables, "The tables that take a method of Python");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
