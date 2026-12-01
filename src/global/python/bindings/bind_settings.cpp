// bind_settings - the Python binding of settings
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

void bind_settings(py::module_ &m) {
    // the scopes of the settings
    using Checks = PyScope<ChecksScope, bool>;
    using Backend = PyScope<BackendScope, std::string>;
    bind_scope<ChecksScope, bool>(m, "_ChecksScope", "The checks on or off in a with block");
    bind_scope<BackendScope, std::string>(m, "_BackendScope", "A backend in a with block");
    m.def(
        "checks", [](bool enabled) { return new Checks{enabled, std::nullopt}; },
        py::arg("enabled"), "with cora.checks(False): turns the input checks off in the block");
    m.def("set_checks_enabled", &set_checks_enabled, py::arg("enabled"),
          "The process default of the input checks (CORACPP_CHECKS=0 in the environment: off)");
    m.def("checks_enabled", &checks_enabled, "Whether this thread checks inputs");
    using Tolerance = PyScope<ToleranceScope, double>;
    bind_scope<ToleranceScope, double>(m, "_ToleranceScope", "A tolerance in a with block");
    m.def(
        "tolerance", [](double tol) { return new Tolerance{tol, std::nullopt}; }, py::arg("tol"),
        "with cora.tolerance(1e-10): the tol of every operation in the block that is given none");
    m.def("set_default_tolerance", &set_default_tolerance, py::arg("tol"),
          "The tolerance of threads without a cora.tolerance block (None: default_tol(dtype))");
    m.def("current_tolerance", &current_tolerance,
          "The tolerance set by a block or set_default_tolerance on this thread, else None");
    // the default tolerance of a dtype
    m.def(
        "_default_tol",
        [](const std::string &dtype) {
            return default_tol(dtype == "float32" ? DType::float32 : DType::float64);
        },
        py::arg("dtype"), "The tolerance of a dtype ('float64' or 'float32') without any override");
    m.def("set_num_threads", &set_num_threads, py::arg("n"),
          "The width of every thread pool (OpenMP, Eigen, torch); n < 1: the default (the least of "
          "the CPU quota, the affinity mask and the physical cores; CORACPP_NUM_THREADS and "
          "OMP_NUM_THREADS override it)");
    m.def("num_threads", &max_threads, "The width of the thread pools");
    m.def(
        "backend",
        [](const std::string &spec) {
#ifndef CORACPP_PYTHON_TORCH
            if (spec.rfind("torch", 0) == 0)
                CORA_FAIL(Error::install, "cora: this build of the Python package has no torch; "
                                          "use cora.backend('eigen')");
#endif
            // a new backend scope
            return new Backend{spec, std::nullopt};
        },
        py::arg("spec"),
        "with cora.backend('torch'): new arrays on 'eigen', 'torch', 'torch:cuda' in the block");
    m.def("set_default_backend", &set_default_backend, py::arg("spec"),
          "The backend of threads without a cora.backend block");
    m.def("current_backend", [] { return backend().name(); }, "The name of this thread's backend");
    using Strict = PyScope<GradientsScope, bool>;
    bind_scope<GradientsScope, bool>(m, "_GradientsScope", "Strict gradients in a with block");
    m.def(
        "strict_gradients", [](bool strict) { return new Strict{strict, std::nullopt}; },
        py::arg("strict") = true,
        "with cora.strict_gradients(): a not differentiable operation given tensors that need "
        "gradients is an error in the block, not a warning");
    m.def(
        "tensor_ops",
        [] {
            static const char *kinds[] = {"core", "derived", "fused"};
            static const char *grads[] = {"differentiable", "piecewise", "not_differentiable"};
            static const char *agree[] = {"exact", "ulp", "sum", "norm"};
            // the tensor operations with their kind and agreement
            py::list out;
            for (const OpInfo &op : tensor_ops())
                out.append(py::dict(py::arg("name") = op.name,
                                    py::arg("kind") = kinds[static_cast<int>(op.kind)],
                                    py::arg("gradient") = grads[static_cast<int>(op.gradient)],
                                    py::arg("agreement") = agree[static_cast<int>(op.agreement)],
                                    py::arg("k") = op.k, py::arg("summary") = op.summary));
            return out;
        },
        "The Tensor operations (ops.def): name, kind, gradient tag, agreement with lean, summary");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
