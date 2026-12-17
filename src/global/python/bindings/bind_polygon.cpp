// bind_polygon - the Python binding of polygon
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "global/python/bindings/bindings.h"

#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A Polygon from Python arguments.
auto aux_from_outline(const py::object &V) {
    // a set by its outline, a list of convex pieces, or a boundary (p, 2)
    if (py::isinstance<ContSet>(V)) {
        return Polygon(set_of(V));
    }
    if (py::isinstance<py::list>(V) || py::isinstance<py::tuple>(V)) {
        const py::sequence items = py::reinterpret_borrow<py::sequence>(V);
        if (py::len(items) == 0 || py::isinstance<Polytope>(items[0])) {
            std::vector<Polytope> pieces;
            for (const py::handle &P : items) {
                pieces.push_back(py::cast<Polytope>(P));
            }
            return Polygon(pieces);
        }
    }
    return Polygon(matrix_of(V, "the boundary"));
}

/// Polygon `pieces` for Python.
auto aux_pieces(const Polygon &pgon) {
    py::list out;
    // the convex pieces as vertex polytopes
    for (const Polytope &P : pgon.pieces()) {
        out.append(P);
    }
    return out;
}

/// Polygon `contains` for Python.
auto aux_contains(const Polygon &pgon, const py::object &p, Tol tol) {
    return values(pgon.contains(point_of(p, "the points"), tol));
}

/// Polygon `plus` for Python.
auto aux_plus(const Polygon &pgon, const py::object &S) {
    if (py::isinstance<Polygon>(S)) {
        return pgon.plus(py::cast<Polygon>(S));
    }
    return pgon.plus(point_of(S, "the point"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_polygon(py::module_ &m) {
    py::class_<Polygon, ContSet> cls(m, "Polygon", docs::Polygon);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_outline), py::arg("V"), docs::Polygon_Polygon_vectorPolytope)
        .def(py::init<const Ellipsoid &, int64_t>(), py::arg("E"), py::arg("N") = 1000,
             docs::Polygon_Polygon_Ellipsoid_int64t);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("pieces", &aux_pieces, docs::Polygon_pieces)
        .def_property_readonly("num_pieces", &Polygon::num_pieces, docs::Polygon_num_pieces);


    // Operations ----------------------------------------------------------------------------------

    cls.def("contains", &aux_contains, py::arg("p"), py::arg("tol") = py::none(),
            docs::Polygon_contains)
        .def("convex_hull", &Polygon::convex_hull, docs::Polygon_convex_hull)
        .def("polytope", &Polygon::polytope, docs::Polygon_polytope)
        .def_static("empty", &Polygon::empty, py::arg("n") = 2, docs::Polygon_empty)
        .def("intersect", &Polygon::intersect, py::arg("S"), docs::Polygon_intersect)
        .def("is_convex", &Polygon::is_convex, docs::Polygon_is_convex)
        .def("is_intersecting", &Polygon::is_intersecting, py::arg("S"),
             py::arg("tol") = py::none(), docs::Polygon_is_intersecting)
        .def("isequal", &Polygon::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polygon_isequal)
        .def("linear_combination", &Polygon::linear_combination, py::arg("S"),
             docs::Polygon_linear_combination)
        .def("plus", &aux_plus, py::arg("S"), docs::Polygon_plus_Polygon)
        .def("representsa", &Polygon::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Polygon_representsa)
        .def("set_difference", &Polygon::set_difference, py::arg("S"), docs::Polygon_set_difference)
        .def("split_into_convex_sets", &Polygon::split_into_convex_sets,
             docs::Polygon_split_into_convex_sets)
        .def("triangulation", &Polygon::triangulation, docs::Polygon_triangulation)
        .def("unite", &Polygon::unite, py::arg("S"), docs::Polygon_unite)
        .def("volume", &Polygon::volume, docs::Polygon_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
