// bind_zono_bundle - the Python binding of zono bundle
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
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
                      "ZonoBundle: the first input argument has to be a list of Zonotope objects.");
        }
        out.push_back(py::cast<Zonotope>(o));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_zono_bundle(py::module_ &m) {
    py::class_<ZonoBundle, ContSet>(m, "ZonoBundle", docs::ZonoBundle)
        .def(py::init<const ConZonotope &>(), py::arg("cz"), docs::ZonoBundle_ZonoBundle_2)
        .def(py::init<const Polytope &>(), py::arg("P"), docs::ZonoBundle_ZonoBundle_3)
        .def(py::init([](const py::object &zonotopes) {
                 // a zonotope or an interval is a bundle of one member
                 if (py::isinstance<Zonotope>(zonotopes)) {
                     return ZonoBundle::from(py::cast<Zonotope>(zonotopes));
                 }
                 if (py::isinstance<Interval>(zonotopes)) {
                     return ZonoBundle::from(py::cast<Interval>(zonotopes));
                 }
                 return ZonoBundle(zonotopes_of(zonotopes));
             }),
             py::arg("zonotopes"), docs::ZonoBundle_ZonoBundle)
        .def_property_readonly(
            "zonotopes",
            [](const ZonoBundle &bundle) {
                py::list out;
                // the member zonotopes as a list
                for (const Zonotope &Z : bundle.zonotopes()) {
                    out.append(Z);
                }
                return out;
            },
            docs::ZonoBundle_zonotopes)
        .def_property_readonly("parallel_sets", &ZonoBundle::parallel_sets,
                               docs::ZonoBundle_parallel_sets)
        .def_static("empty", &ZonoBundle::empty, py::arg("n"), docs::ZonoBundle_empty)
        // the maps, sums and conversions of a bundle
        .def_static("origin", &ZonoBundle::origin, py::arg("n"), docs::ZonoBundle_origin)
        .def_static(
            "generate_random",
            [](cora::Rng &rng, std::optional<int64_t> dimension,
               std::optional<int64_t> nr_zonotopes) {
                return ZonoBundle::generate_random(rng, dimension, nr_zonotopes);
            },
            py::arg("rng"), py::arg("dimension") = py::none(), py::arg("nr_zonotopes") = py::none(),
            docs::ZonoBundle_generate_random)
        .def("con_zonotope", &ZonoBundle::con_zonotope, docs::ZonoBundle_con_zonotope)
        // the other forms of the same set
        .def("zonotope", &ZonoBundle::zonotope, docs::ZonoBundle_zonotope)
        .def("polytope", &ZonoBundle::polytope, docs::ZonoBundle_polytope)
        // maps and sums
        .def(
            "linear_map",
            [](const ZonoBundle &Z, const py::object &M) {
                return Z.linear_map(tensor_of(M, "the matrix"));
            },
            py::arg("M"), docs::ZonoBundle_linear_map)
        // the sum with a point or a set
        .def(
            "plus",
            [](const ZonoBundle &Z, const py::object &S) {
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
            },
            py::arg("S"), docs::ZonoBundle_plus)
        .def(
            "quad_map",
            [](const ZonoBundle &Z, const py::list &Q) { return Z.quad_map(matrix_list_of(Q)); },
            py::arg("Q"), docs::ZonoBundle_quad_map)
        // fewer generators in every member
        .def(
            "reduce",
            [](const ZonoBundle &Z, int order, const std::string &method) {
                return Z.reduce(order, method);
            },
            py::arg("order") = 1, py::arg("method") = "girard", docs::ZonoBundle_reduce)
        // replacing a member, the type of the set, and the pieces of a split
        .def("replace", &ZonoBundle::replace, py::arg("index"), py::arg("Z"),
             docs::ZonoBundle_replace)
        .def("representsa", &ZonoBundle::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::ZonoBundle_representsa)
        .def("split", py::overload_cast<>(&ZonoBundle::split, py::const_), docs::ZonoBundle_split_2)
        .def("split", py::overload_cast<int64_t>(&ZonoBundle::split, py::const_), py::arg("N"),
             docs::ZonoBundle_split)
        // the union and random points
        .def(
            "unite",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) {
                    return Z.unite(py::cast<Zonotope>(S));
                }
                if (py::isinstance<Interval>(S)) {
                    return Z.unite(py::cast<Interval>(S));
                }
                return Z.unite(py::cast<ZonoBundle>(S));
            },
            py::arg("S"), docs::ZonoBundle_unite)
        // random points of either type
        .def(
            "rand_point",
            [](const ZonoBundle &Z, int64_t num_samples, const std::string &type,
               std::optional<std::reference_wrapper<cora::Rng>> rng) {
                return matrix(rng ? Z.rand_point(num_samples, type, rng->get())
                                  : Z.rand_point(num_samples, type));
            },
            py::arg("num_samples") = 1, py::arg("type") = "standard", py::arg("rng") = py::none(),
            docs::ZonoBundle_rand_point)
        .def(
            "contains",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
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
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::ZonoBundle_contains)
        .def(
            "is_intersecting",
            [](const ZonoBundle &Z, const py::object &S, const std::string &method,
               Tol tol) -> py::object {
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
            },
            py::arg("S"), py::arg("method") = "exact", py::arg("tol") = py::none(),
            docs::ZonoBundle_is_intersecting)
        .def("isequal", &ZonoBundle::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::ZonoBundle_isequal)
        // intersection with a zonotope or an interval
        .def(
            "intersect",
            [](const ZonoBundle &Z, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) {
                    return Z.intersect(py::cast<Zonotope>(S));
                }
                if (py::isinstance<Interval>(S)) {
                    return Z.intersect(py::cast<Interval>(S));
                }
                return Z.intersect(py::cast<ZonoBundle>(S));
            },
            py::arg("S"), docs::ZonoBundle_intersect)
        .def(
            "cart_prod",
            [](const ZonoBundle &Z, const py::object &S) {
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
            },
            py::arg("S"), docs::ZonoBundle_cart_prod)
        // enclose with a set
        .def(
            "enclose",
            [](const ZonoBundle &Z, const ContSet &S2) {
                return object_of(static_cast<const ContSet &>(Z).enclose(S2));
            },
            py::arg("S2"), docs::ZonoBundle_enclose)
        .def(
            "enclose",
            [](const ZonoBundle &Z, const py::object &M, const py::object &S) {
                if (py::isinstance<Zonotope>(S)) {
                    return Z.enclose(tensor_of(M, "the matrix"), py::cast<Zonotope>(S));
                }
                return Z.enclose(tensor_of(M, "the matrix"), py::cast<ZonoBundle>(S));
            },
            py::arg("M"), py::arg("S"), docs::ZonoBundle_enclose_3);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
