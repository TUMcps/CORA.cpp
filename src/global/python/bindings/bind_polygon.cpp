// bind_polygon - the Python binding of polygon
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_polygon(py::module_ &m) {
    py::class_<Polygon, ContSet>(m, "Polygon", "A region of the plane: the union of convex pieces.")
        .def(py::init([](const py::object &V) {
                 // a set by its outline, a list of convex pieces, or a boundary (p, 2)
                 if (py::isinstance<ContSet>(V)) return Polygon::from(set_of(V));
                 if (py::isinstance<py::list>(V) || py::isinstance<py::tuple>(V)) {
                     const py::sequence items = py::reinterpret_borrow<py::sequence>(V);
                     if (py::len(items) == 0 || py::isinstance<Polytope>(items[0])) {
                         std::vector<Polytope> pieces;
                         for (const py::handle &P : items) pieces.push_back(py::cast<Polytope>(P));
                         return Polygon(pieces);
                     }
                 }
                 return Polygon(matrix_of(V, "the boundary"));
             }),
             py::arg("V"),
             "Polygon(V): the region inside the boundary (p, 2), NaN rows between regions; "
             "Polygon([P1, P2]): the union of convex polytopes; Polygon(S): a 2-D set")
        .def_static("empty", &Polygon::empty, py::arg("n") = 2, "The empty polygon (n = 2)")
        .def_property_readonly(
            "pieces",
            [](const Polygon &pgon) {
                py::list out;
                // the convex pieces as vertex polytopes
                for (const Polytope &P : pgon.pieces()) out.append(P);
                return out;
            },
            "The convex pieces, vertex polytopes (k, 2)")
        .def_property_readonly("num_pieces", &Polygon::num_pieces, "The number of pieces")
        // the hull, the pieces and the area
        .def("convex_hull", &Polygon::convex_hull, "The convex hull of the pieces, a polytope")
        .def("polytope", &Polygon::polytope, "The convex hull of the pieces, a polytope")
        .def("split_into_convex_sets", &Polygon::split_into_convex_sets,
             "The convex pieces, a list of polytopes")
        .def("triangulation", &Polygon::triangulation,
             "Triangles that cover the polygon without overlap")
        .def("volume", &Polygon::volume, "The area of the region")
        .def("is_convex", &Polygon::is_convex, "Whether one piece holds all (sufficient only)")
        // the predicates
        .def(
            "contains",
            [](const Polygon &pgon, const py::object &p, Tol tol) {
                return pgon.contains(point_of(p, "the points"), tol);
            },
            py::arg("p"), py::arg("tol") = py::none(), "Whether all points (..., 2) lie inside")
        .def("is_intersecting", &Polygon::is_intersecting, py::arg("S"),
             py::arg("tol") = py::none(), "Whether the polygons share a point")
        .def("isequal", &Polygon::isequal, py::arg("S"), py::arg("tol") = py::none(),
             "Whether the pieces cover each other (sufficient for the same region)")
        .def("representsa", &Polygon::representsa, py::arg("type"), py::arg("tol") = py::none(),
             "Whether the polygon is of the type: 'emptySet' or 'polygon'")
        // the Boolean operations and sums
        .def("unite", &Polygon::unite, py::arg("S"), "The union: the pieces of both")
        .def("intersect", &Polygon::intersect, py::arg("S"), "The intersection, by clipping")
        .def("set_difference", &Polygon::set_difference, py::arg("S"),
             "The points of this polygon outside S, by clipping")
        .def("linear_combination", &Polygon::linear_combination, py::arg("S"),
             "The convex hulls of every pair of pieces")
        // the sum with a polygon or a point
        .def(
            "plus",
            [](const Polygon &pgon, const py::object &S) {
                if (py::isinstance<Polygon>(S)) return pgon.plus(py::cast<Polygon>(S));
                return pgon.plus(point_of(S, "the point"));
            },
            py::arg("S"), "The Minkowski sum with a polygon or a point (2)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
