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

#include <string>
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

/// Polygon `enclose_points` for Python.
auto aux_enclose_points(const py::object &points) {
    return Polygon::enclose_points(matrix_of(points, "the points"));
}

/// Polygon `quad_map` for Python.
auto aux_quad_map(const Polygon &pgon, const py::list &Q) {
    return pgon.quad_map(matrix_list_of(Q));
}

/// Polygon `quad_map` for Python.
auto aux_quad_map_mixed(const Polygon &pgon, const Polygon &S, const py::list &Q) {
    return pgon.quad_map(S, matrix_list_of(Q));
}

/// Polygon `hausdorff_distance` for Python: to a polygon or to points.
auto aux_hausdorff_distance(const Polygon &pgon, const py::object &S) {
    if (py::isinstance<Polygon>(S)) {
        return pgon.hausdorff_distance(py::cast<Polygon>(S));
    }
    return pgon.hausdorff_distance(matrix_of(S, "the points"));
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
        .def_static("enclose_points", &aux_enclose_points, py::arg("points"),
                    docs::Polygon_enclose_points)
        .def_static("empty", &Polygon::empty, py::arg("n") = 2, docs::Polygon_empty)
        .def("expand_boundaries", &Polygon::expand_boundaries, py::arg("d"),
             docs::Polygon_expand_boundaries)
        .def_static("generate_random", &Polygon::generate_random, py::arg("rng"),
                    py::arg("nr_points") = 100, docs::Polygon_generate_random)
        .def("get_regions", &Polygon::get_regions, docs::Polygon_get_regions)
        .def("get_holes", &Polygon::get_holes, docs::Polygon_get_holes)
        .def("hausdorff_distance", &aux_hausdorff_distance, py::arg("S"),
             docs::Polygon_hausdorff_distance_Polygon)
        .def("intersect", &Polygon::intersect, py::arg("S"), docs::Polygon_intersect)
        .def("is_convex", &Polygon::is_convex, docs::Polygon_is_convex)
        .def("is_intersecting", &Polygon::is_intersecting, py::arg("S"),
             py::arg("tol") = py::none(), docs::Polygon_is_intersecting)
        .def("isequal", &Polygon::isequal, py::arg("S"), py::arg("tol") = py::none(),
             docs::Polygon_isequal)
        .def("linear_combination", &Polygon::linear_combination, py::arg("S"),
             docs::Polygon_linear_combination)
        .def("plus", &aux_plus, py::arg("S"), docs::Polygon_plus_Polygon)
        .def("quad_map", &aux_quad_map, py::arg("Q"), docs::Polygon_quad_map_vectorTensor)
        .def("quad_map", &aux_quad_map_mixed, py::arg("S"), py::arg("Q"),
             docs::Polygon_quad_map_Polygon_vectorTensor)
        .def("remove_collinear_points", &Polygon::remove_collinear_points, py::arg("tol") = 0.0,
             docs::Polygon_remove_collinear_points)
        .def("representsa", &Polygon::representsa, py::arg("type"), py::arg("tol") = py::none(),
             docs::Polygon_representsa)
        .def("set_difference", &Polygon::set_difference, py::arg("S"), docs::Polygon_set_difference)
        .def("split_into_convex_sets", &Polygon::split_into_convex_sets,
             docs::Polygon_split_into_convex_sets)
        .def("triangulation", &Polygon::triangulation, docs::Polygon_triangulation)
        .def("unite", &Polygon::unite, py::arg("S"), docs::Polygon_unite)
        .def(
            "volume", [](const Polygon &P, const std::string &, int) { return P.volume(); },
            py::arg("method") = "exact", py::arg("order") = 5, docs::Polygon_volume);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
