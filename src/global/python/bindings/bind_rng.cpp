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

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_rng(py::module_ &m) {
    py::class_<cora::Rng>(m, "Rng", "Random numbers; a seed makes a draw repeatable.")
        .def(py::init<uint64_t>(), py::arg("seed") = 0)
        .def(
            "uniform",
            [](cora::Rng &rng, py::ssize_t count, double low, double high) {
                py::array_t<double> out(count);
                rng.uniform(out.mutable_data(), std::size_t(count), low, high);
                return out;
            },
            py::arg("count"), py::arg("low") = 0.0, py::arg("high") = 1.0,
            "count numbers of U[low, high), the stream of the C++ Rng::uniform")
        // the normal draws of the same stream
        .def(
            "normal",
            [](cora::Rng &rng, py::ssize_t count, double scale) {
                py::array_t<double> out(count);
                rng.normal(out.mutable_data(), std::size_t(count), scale);
                return out;
            },
            py::arg("count"), py::arg("scale") = 1.0,
            "count numbers of scale N(0, 1), the stream of the C++ Rng::normal");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
