// bind_rng - the Python binding of rng
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

#include <cstddef>
#include <cstdint>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Rng `uniform` for Python.
auto aux_rng_uniform(cora::Rng &rng, py::ssize_t count, double low, double high) {
    py::array_t<double> out(count);
    rng.uniform(out.mutable_data(), std::size_t(count), low, high);
    return out;
}

/// Rng `normal` for Python.
auto aux_rng_normal(cora::Rng &rng, py::ssize_t count, double scale) {
    py::array_t<double> out(count);
    rng.normal(out.mutable_data(), std::size_t(count), scale);
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_rng(py::module_ &m) {
    // Rng -----------------------------------------------------------------------------------------

    py::class_<cora::Rng>(m, "Rng", docs::Rng)
        .def(py::init<uint64_t>(), py::arg("seed") = 0)
        .def("uniform", &aux_rng_uniform, py::arg("count"), py::arg("low") = 0.0,
             py::arg("high") = 1.0, docs::Rng_uniform_sizet_double_double)
        .def("normal", &aux_rng_normal, py::arg("count"), py::arg("scale") = 1.0,
             docs::Rng_normal_sizet_double);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
