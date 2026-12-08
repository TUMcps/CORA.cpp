// bind_polygon - the Python binding of polygon
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tolerance.h"
#include "global/python/bindings/bindings.h"

#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_polygon(py::module_ &m) {
    py::class_<Polygon, ContSet>(m, "Polygon", docs::Polygon)
        .def(py::init([](const py::object &V) {
                 // a set by its outline, a list of convex pieces, or a boundary (p, 2)
                 if (py::isinstance<ContSet>(V)) {
                     return Polygon::from(set_of(V));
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
             }),
             py::arg("V"), docs::Polygon_Polygon)
        .def_static("empty", &Polygon::empty, py::arg("n") = 2, docs::Polygon_empty)
        .def_property_readonly(
            "pieces",
            [](const Polygon &pgon) {
                py::list out;
                // the convex pieces as vertex polytopes
                for (const Polytope &P : pgon.pieces()) {
                    out.append(P);
                }
                return out;
            },
            docs::Polygon_pieces)
        .def_property_readonly("num_pieces", &Polygon::num_pieces, docs::Polygon_num_pieces)
        // the hull, the pieces and the area
        .def("convex_hull", &Polygon::convex_hull, docs::Polygon_convex_hull)
        .def("polytope", &Polygon::polytope, docs::Polygon_polytope)
        .def("split_into_convex_sets", &Polygon::split_into_convex_sets,
             docs::Polygon_split_into_convex_sets)
        .def("triangulation", &Polygon::triangulation, docs::Polygon_triangulation)
        .def("volume", &Polygon::volume, docs::Polygon_volume)
        .def("is_convex", &Polygon::is_convex, docs::Polygon_is_convex)
        // the predicates
        .def(
            "contains",
            [](const Polygon &pgon, const py::object &p, Tol tol) {
                return values(pgon.contains(point_of(p, "the points"), tol));
            },
            py::arg("p"), py::arg("tol") = py::none(), docs::Polygon_contains)
        .def("is_intersecting", &Polygon::is_intersecting, py::arg("S"),
             py::arg("tol") = py::none(), docs::Polygon_is_intersecting)
        .def("isequal", &Polygon::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polygon_isequal)
        .def("representsa", &Polygon::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Polygon_representsa)
        // the Boolean operations and sums
        .def("unite", &Polygon::unite, py::arg("S"), docs::Polygon_unite)
        .def("intersect", &Polygon::intersect, py::arg("S"), docs::Polygon_intersect)
        .def("set_difference", &Polygon::set_difference, py::arg("S"), docs::Polygon_set_difference)
        .def("linear_combination", &Polygon::linear_combination, py::arg("S"),
             docs::Polygon_linear_combination)
        // the sum with a polygon or a point
        .def(
            "plus",
            [](const Polygon &pgon, const py::object &S) {
                if (py::isinstance<Polygon>(S)) {
                    return pgon.plus(py::cast<Polygon>(S));
                }
                return pgon.plus(point_of(S, "the point"));
            },
            py::arg("S"), docs::Polygon_plus);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
