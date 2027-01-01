// bind_zono_bundle - the Python binding of zono bundle
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/methods.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bind_methods.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotopes of a Python list: Zonotope objects.
std::vector<Zonotope> zonotopes_of(const py::handle &list) {
    std::vector<Zonotope> out;
    for (const py::handle &o : py::reinterpret_borrow<py::sequence>(list)) {
        if (!py::isinstance<Zonotope>(o)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "the first input argument has to be a list of Zonotope objects.");
        }
        out.push_back(py::cast<Zonotope>(o));
    }
    return out;
}

/// A ZonoBundle from Python arguments.
auto aux_from_zonotopes(const py::object &zonotopes) {
    // a zonotope or an interval is a bundle of one member
    if (py::isinstance<Zonotope>(zonotopes)) {
        return ZonoBundle::from(py::cast<Zonotope>(zonotopes));
    }
    if (py::isinstance<Interval>(zonotopes)) {
        return ZonoBundle::from(py::cast<Interval>(zonotopes));
    }
    return ZonoBundle(zonotopes_of(zonotopes));
}

/// ZonoBundle `zonotopes` for Python.
auto aux_zonotopes(const ZonoBundle &bundle) {
    py::list out;
    // the member zonotopes as a list
    for (const Zonotope &Z : bundle.zonotopes()) {
        out.append(Z);
    }
    return out;
}

/// ZonoBundle `cart_prod` for Python.
auto aux_cart_prod(const ZonoBundle &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.cart_prod(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.cart_prod(py::cast<Interval>(S));
    }
    if (py::isinstance<ZonoBundle>(S)) {
        return Z.cart_prod(py::cast<ZonoBundle>(S));
    }
    return Z.cart_prod(point_of(S, "the point"));
}

/// ZonoBundle `contains` for Python.
py::object aux_contains(const ZonoBundle &Z, const py::object &S, const std::string &method,
                        Tol tol) {
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(Z.contains(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(Z.contains(py::cast<Interval>(S), method, tol));
    }
    if (py::isinstance<ZonoBundle>(S)) {
        return py::bool_(Z.contains(py::cast<ZonoBundle>(S), method, tol));
    }
    // the points
    return values(Z.contains(point_of(S, "the points"), method, tol));
}

py::object aux_contains_by(const ZonoBundle &Z, const py::object &S, const py::function &method,
                           Tol tol) {
    const auto given = given_method(sets::methods::zono_bundle_contains(), method);
    return aux_contains(Z, S, kGiven, tol);
}

/// ZonoBundle `enclose` for Python.
auto aux_enclose(const ZonoBundle &Z, const ContSet &S2) {
    return object_of(static_cast<const ContSet &>(Z).enclose(S2));
}

/// ZonoBundle `enclose` for Python.
auto aux_enclose_map(const ZonoBundle &Z, const py::object &M, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.enclose(tensor_of(M, "the matrix"), py::cast<Zonotope>(S));
    }
    return Z.enclose(tensor_of(M, "the matrix"), py::cast<ZonoBundle>(S));
}

/// ZonoBundle `enclose_tight` for Python.
auto aux_enclose_tight(const ZonoBundle &Z, const ZonoBundle &S, const py::list &W) {
    return Z.enclose_tight(S, matrix_list_of(W));
}

/// ZonoBundle `generate_random` for Python.
auto aux_generate_random(cora::Rng &rng, std::optional<int64_t> dimension,
                         std::optional<int64_t> nr_zonotopes) {
    return ZonoBundle::generate_random(rng, dimension, nr_zonotopes);
}

/// ZonoBundle `intersect` for Python.
auto aux_intersect(const ZonoBundle &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.intersect(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.intersect(py::cast<Interval>(S));
    }
    return Z.intersect(py::cast<ZonoBundle>(S));
}

/// ZonoBundle `is_intersecting` for Python.
py::object aux_is_intersecting(const ZonoBundle &Z, const py::object &S, const std::string &method,
                               Tol tol) {
    if (py::isinstance<Zonotope>(S)) {
        return py::bool_(Z.is_intersecting(py::cast<Zonotope>(S), method, tol));
    }
    if (py::isinstance<Interval>(S)) {
        return py::bool_(Z.is_intersecting(py::cast<Interval>(S), method, tol));
    }
    if (py::isinstance<ZonoBundle>(S)) {
        return py::bool_(Z.is_intersecting(py::cast<ZonoBundle>(S), method, tol));
    }
    return values(Z.is_intersecting(point_of(S, "the points"), method, tol));
}

/// ZonoBundle `linear_map` for Python.
auto aux_linear_map(const ZonoBundle &Z, const py::object &M) {
    if (py::isinstance<Interval>(M)) {
        return Z.linear_map(py::cast<Interval>(M));
    }
    return Z.linear_map(tensor_of(M, "the matrix"));
}

/// ZonoBundle `plus` for Python.
auto aux_plus(const ZonoBundle &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.plus(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.plus(py::cast<Interval>(S));
    }
    if (py::isinstance<ZonoBundle>(S)) {
        return Z.plus(py::cast<ZonoBundle>(S));
    }
    return Z.plus(point_of(S, "the point"));
}

/// ZonoBundle `reduce` for Python.
auto aux_reduce(const ZonoBundle &Z, double order, const std::string &method) {
    return Z.reduce(order, method);
}

/// ZonoBundle `unite` for Python.
auto aux_unite(const ZonoBundle &Z, const py::object &S) {
    if (py::isinstance<Zonotope>(S)) {
        return Z.unite(py::cast<Zonotope>(S));
    }
    if (py::isinstance<Interval>(S)) {
        return Z.unite(py::cast<Interval>(S));
    }
    return Z.unite(py::cast<ZonoBundle>(S));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_zono_bundle(py::module_ &m) {
    py::class_<ZonoBundle, ContSet> cls(m, "ZonoBundle", docs::ZonoBundle);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init<const ConZonotope &>(), py::arg("cz"), docs::ZonoBundle_ZonoBundle_ConZonotope)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::ZonoBundle_ZonoBundle_Polytope)
        .def(py::init(&aux_from_zonotopes), py::arg("zonotopes"),
             docs::ZonoBundle_ZonoBundle_vectorZonotope);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("zonotopes", &aux_zonotopes, docs::ZonoBundle_zonotopes)
        .def_property_readonly("parallel_sets", &ZonoBundle::parallel_sets,
                               docs::ZonoBundle_parallel_sets);


    // Conversions ---------------------------------------------------------------------------------

    cls.def("con_poly_zono", &ZonoBundle::con_poly_zono, docs::ZonoBundle_con_poly_zono)
        .def("con_zonotope", &ZonoBundle::con_zonotope, docs::ZonoBundle_con_zonotope)
        .def("poly_zonotope", &ZonoBundle::poly_zonotope, docs::ZonoBundle_poly_zonotope)
        .def("polytope", &ZonoBundle::polytope, docs::ZonoBundle_polytope)
        .def("spectra_shadow", &ZonoBundle::spectra_shadow, docs::ZonoBundle_spectra_shadow)
        .def("zonotope", &ZonoBundle::zonotope, docs::ZonoBundle_zonotope);


    // Operations ----------------------------------------------------------------------------------

    cls.def("cart_prod", &aux_cart_prod, py::arg("S"), docs::ZonoBundle_cart_prod_ZonoBundle)
        .def("contains", &aux_contains, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::ZonoBundle_contains_Tensor_string_Tol)
        .def("contains", &aux_contains_by, py::arg("S"), py::arg("method"),
             py::arg("tol") = py::none(), docs::ZonoBundle_contains_Tensor_string_Tol)
        .def("convex_hull", &ZonoBundle::convex_hull, py::arg("S"), docs::ZonoBundle_convex_hull)
        .def_static("empty", &ZonoBundle::empty, py::arg("n"), docs::ZonoBundle_empty)
        .def("enclose_tight", &aux_enclose_tight, py::arg("S"), py::arg("W"),
             docs::ZonoBundle_enclose_tight)
        .def("enclose", &aux_enclose, py::arg("S2"), docs::ZonoBundle_enclose_ZonoBundle)
        .def("enclose", &aux_enclose_map, py::arg("M"), py::arg("S"),
             docs::ZonoBundle_enclose_Tensor_ZonoBundle)
        .def_static("generate_random", &aux_generate_random, py::arg("rng"),
                    py::arg("dimension") = py::none(), py::arg("nr_zonotopes") = py::none(),
                    docs::ZonoBundle_generate_random)
        .def("intersect", &aux_intersect, py::arg("S"), docs::ZonoBundle_intersect_ZonoBundle)
        .def("is_intersecting", &aux_is_intersecting, py::arg("S"), py::arg("method") = "exact",
             py::arg("tol") = py::none(), docs::ZonoBundle_is_intersecting_ZonoBundle_string_Tol)
        .def("isequal", &ZonoBundle::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::ZonoBundle_isequal)
        .def("linear_map", &aux_linear_map, py::arg("M"), docs::ZonoBundle_linear_map_Tensor)
        .def_static("origin", &ZonoBundle::origin, py::arg("n"), docs::ZonoBundle_origin)
        .def("plus", &aux_plus, py::arg("S"), docs::ZonoBundle_plus_Tensor)
        .def(
            "quad_map",
            [](const ZonoBundle &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::ZonoBundle_quad_map)
        .def("reduce", &aux_reduce, py::arg("order") = 1, py::arg("method") = "girard",
             docs::ZonoBundle_reduce)
        .def("reduce_combined", &ZonoBundle::reduce_combined, py::arg("method") = "methC",
             py::arg("filter_length1") = py::none(), py::arg("filter_length2") = py::none(),
             docs::ZonoBundle_reduce_combined)
        .def("shrink", &ZonoBundle::shrink, docs::ZonoBundle_shrink)
        .def("replace", &ZonoBundle::replace, py::arg("index"), py::arg("Z"),
             docs::ZonoBundle_replace)
        .def("representsa", &ZonoBundle::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ZonoBundle_representsa)
        .def("split", py::overload_cast<>(&ZonoBundle::split, py::const_),
             docs::ZonoBundle_split_none)
        .def("split", py::overload_cast<int64_t>(&ZonoBundle::split, py::const_), py::arg("N"),
             docs::ZonoBundle_split_int64t)
        .def("unite", &aux_unite, py::arg("S"), docs::ZonoBundle_unite_ZonoBundle)
        .def(
            "volume", [](const ZonoBundle &Z, const std::string &, int) { return Z.volume(); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::ZonoBundle_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
