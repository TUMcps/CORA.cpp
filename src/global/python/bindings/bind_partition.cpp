// bind_partition - the Python binding of the grid partition
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Partition(first, segments) for Python: an interval or bounds (n, 2) cut evenly, or dividers.
Partition aux_from_args(const py::object &first, const py::object &segments) {
    if (py::isinstance<Partition>(first) && segments.is_none()) {
        return py::cast<Partition>(first);
    }
    if (segments.is_none()) {
        return Partition(py::cast<std::vector<std::vector<double>>>(first));
    }
    const auto counts = py::cast<std::vector<int64_t>>(segments);
    if (py::isinstance<Interval>(first)) {
        return {py::cast<Interval>(first), counts};
    }
    return {tensor_of(first, "the bounds"), counts};
}

/// Partition `cell_center` for Python.
auto aux_cell_center(const Partition &C, const std::vector<int64_t> &cells) {
    py::list centers;
    for (const Tensor &c : C.cell_center(cells)) {
        centers.append(values(c));
    }
    return centers;
}

/// Partition `intersecting_cells` for Python: of a set, else of a point.
auto aux_intersecting_cells(const Partition &C, const py::object &S) {
    if (py::isinstance<ContSet>(S)) {
        return C.intersecting_cells(py::cast<const ContSet &>(S));
    }
    return C.intersecting_cells(point_of(S, "the point"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_partition(py::module_ &m) {
    // Results -------------------------------------------------------------------------------------

    py::class_<IntersectingCells>(m, "IntersectingCells", docs::IntersectingCells)
        .def_readonly("cells", &IntersectingCells::cells, docs::IntersectingCells_cells)
        .def_readonly("segments", &IntersectingCells::segments, docs::IntersectingCells_segments)
        .def_readonly("error", &IntersectingCells::error, docs::IntersectingCells_error);
    py::class_<CellShares>(m, "CellShares", docs::CellShares)
        .def_readonly("cells", &CellShares::cells, docs::CellShares_cells)
        .def_readonly("shares", &CellShares::shares, docs::CellShares_shares);


    // Partition -----------------------------------------------------------------------------------

    py::class_<Partition> cls(m, "Partition", docs::Partition);
    cls.def(py::init(&aux_from_args), py::arg("first"), py::arg("segments") = py::none(),
            docs::Partition_Partition_Interval_vectorint64t)
        .def_property_readonly("dim", &Partition::dim, docs::Partition_dim)
        .def_property_readonly("dividers", &Partition::dividers, docs::Partition_dividers)
        .def_property_readonly("nr_of_segments", &Partition::nr_of_segments,
                               docs::Partition_nr_of_segments)
        .def("intervals", &Partition::intervals, docs::Partition_intervals)
        .def("cell_center", &aux_cell_center, py::arg("cells"), docs::Partition_cell_center)
        .def("cell_indices", &Partition::cell_indices, py::arg("segments"),
             docs::Partition_cell_indices)
        .def("cell_intervals", &Partition::cell_intervals, py::arg("cells") = py::none(),
             docs::Partition_cell_intervals)
        .def("cell_polytopes", &Partition::cell_polytopes, py::arg("cells") = py::none(),
             docs::Partition_cell_polytopes)
        .def("cell_segments", &Partition::cell_segments, py::arg("cells"),
             docs::Partition_cell_segments)
        .def("cell_zonotopes", &Partition::cell_zonotopes, py::arg("cells") = py::none(),
             docs::Partition_cell_zonotopes)
        .def("exact_intersecting_cells", &Partition::exact_intersecting_cells, py::arg("S"),
             docs::Partition_exact_intersecting_cells)
        .def("intersecting_cells", &aux_intersecting_cells, py::arg("S"),
             docs::Partition_intersecting_cells_ContSet)
        .def("nr_of_cells", &Partition::nr_of_cells, docs::Partition_nr_of_cells)
        .def("display", &Partition::display, docs::Partition_display);
    def_display(cls);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
