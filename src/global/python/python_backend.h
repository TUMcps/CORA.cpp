// python_backend - what the conversions need of the backends that are written in Python
//
// A backend registered with cora.register_backend holds a Python class; its tensors hold the arrays
// of that class's library (jax.Array, ...). convert.h asks here whether an array is such an array
// (python_array_tensor) and gets the array of such a tensor back (python_array_of). Without a
// backend written in Python (the usual case) both cost one load of a flag, so NumPy and torch
// arrays take the paths they took before.
//
// Syntax:
//           std::optional<Tensor> t = python_array_tensor(o);
//           std::optional<py::object> a = python_array_of(t);
//           bool b = python_torch_registered();
//
// See also: bindings/bind_backend.cpp, convert.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <atomic>
#include <optional>
#include <pybind11/pybind11.h>

namespace cora::python {

namespace py = pybind11;

/// Whether a backend written in Python is registered; set once, never cleared.
inline std::atomic<bool> python_backends_flag{false};

/// Whether a backend written in Python is registered.
inline bool python_backends_registered() {
    return python_backends_flag.load(std::memory_order_relaxed);
}

/// The tensor of an array of a registered Python backend (the array itself, no copy), none for any
/// other object. The caller holds the GIL.
std::optional<Tensor> python_array_tensor(const py::handle &o);

/// Whether "torch" is a backend written in Python (the package's, where it has no compiled torch).
bool python_torch_registered();

/// The Python array of a tensor of a Python backend, none for a tensor of another backend.
std::optional<py::object> python_array_of(const Tensor &t);

} // namespace cora::python

// ---------------------------------------  END OF CODE  ---------------------------------------- //
