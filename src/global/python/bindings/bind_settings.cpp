// bind_settings - the Python binding of settings
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/version.h"
#include "global/python/bindings/bindings.h"
#ifndef CORACPP_PYTHON_TORCH // NOLINT(backend): torch in Python where no torch is compiled in
#include "global/python/python_backend.h"
#endif

#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using Backend = PyScope<BackendScope, std::string>;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Python function `_default_tol`.
auto aux_default_tol(const std::string &dtype) {
    return default_tol(dtype == "float32" ? DType::float32 : DType::float64);
}

/// The Python function `backend`.
auto aux_backend(const std::string &backend) {
#ifndef CORACPP_PYTHON_TORCH
    // without compiled torch, torch is the backend written in Python, if torch is installed
    if (backend.substr(0, backend.find_first_of(":,")) == "torch" && !python_torch_registered()) {
        CORA_FAIL(Error::install, "this build of the Python package has no compiled torch, and "
                                  "torch is not installed (pip install torch); or use "
                                  "cora.backend('eigen')");
    }
#endif
    // a new backend scope
    return new Backend{backend, std::nullopt};
}

/// The Python function `tensor_ops`.
auto aux_tensor_ops() {
    static const char *kinds[] = {"core", "derived", "fused"};
    static const char *grads[] = {"differentiable", "piecewise", "not_differentiable"};
    static const char *agree[] = {"exact", "ulp", "sum", "norm"};
    // the tensor operations with their kind and agreement
    py::list out;
    for (const OpInfo &op : tensor_ops()) {
        out.append(py::dict(py::arg("name") = op.name,
                            py::arg("kind") = kinds[static_cast<int>(op.kind)],
                            py::arg("gradient") = grads[static_cast<int>(op.gradient)],
                            py::arg("agreement") = agree[static_cast<int>(op.agreement)],
                            py::arg("k") = op.k, py::arg("summary") = op.summary));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_settings(py::module_ &m) {
    // Checks --------------------------------------------------------------------------------------

    using Checks = PyScope<ChecksScope, bool>;
    bind_scope<ChecksScope, bool>(m, "_ChecksScope", "The checks on or off in a with block");
    bind_scope<BackendScope, std::string>(m, "_BackendScope", "A backend in a with block");
    m.def(
        "checks", [](bool enabled) { return new Checks{enabled, std::nullopt}; },
        py::arg("enabled"), "with cora.checks(False): turns the input checks off in the block");
    m.def("set_checks_enabled", &set_checks_enabled, py::arg("enabled"), docs::set_checks_enabled);
    m.def("checks_enabled", &checks_enabled, docs::checks_enabled);


    // Linear program check ------------------------------------------------------------------------

    using Check = PyScope<LinProgCheckScope, std::string>;
    bind_scope<LinProgCheckScope, std::string>(
        m, "_LinProgCheckScope", "The exact check of linear programs in a with block");
    m.def(
        "linprog_check", [](const std::string &check) { return new Check{check, std::nullopt}; },
        py::arg("check"),
        "with cora.linprog_check('on'): whether the answers of the linear programs in the block "
        "are "
        "checked exactly ('auto', 'on' or 'off'; 'auto' checks on the lean backend)");
    m.def("set_default_linprog_check", &set_default_linprog_check, py::arg("check"),
          docs::set_default_linprog_check);
    m.def("current_linprog_check", &current_linprog_check, docs::current_linprog_check);
    m.def("linprog_checked", &linprog_checked, docs::linprog_checked);


    // Tolerance -----------------------------------------------------------------------------------

    using Tolerance = PyScope<ToleranceScope, double>;
    bind_scope<ToleranceScope, double>(m, "_ToleranceScope", "A tolerance in a with block");
    m.def(
        "tolerance", [](double tol) { return new Tolerance{tol, std::nullopt}; }, py::arg("tol"),
        "with cora.tolerance(1e-10): the tol of every operation in the block that is given none");
    m.def("set_default_tolerance", &set_default_tolerance, py::arg("tol"),
          docs::set_default_tolerance);
    m.def("current_tolerance", &current_tolerance, docs::current_tolerance);
    m.def("_default_tol", &aux_default_tol, py::arg("dtype"),
          "The tolerance of a dtype ('float64' or 'float32') without any override");


    // Threads and backend -------------------------------------------------------------------------

    m.def("set_num_threads", &set_num_threads, py::arg("n"), docs::set_num_threads);
    m.def("version", &version, docs::version);
    m.def("num_threads", &max_threads, "The width of the thread pools");
    m.def("backend", &aux_backend, py::arg("backend"), docs::backend_string);
    m.def("set_default_backend", &set_default_backend, py::arg("backend"),
          docs::set_default_backend);
    m.def("current_backend", [] { return backend().name(); }, "The name of this thread's backend");
    m.def(
        "current_device", [] { return backend().default_device(); },
        "The default device of this thread's backend: 'cpu' or e.g. 'cuda:0'");


    // Gradients -----------------------------------------------------------------------------------

    using Strict = PyScope<GradientsScope, bool>;
    bind_scope<GradientsScope, bool>(m, "_GradientsScope", "Strict gradients in a with block");
    m.def(
        "strict_gradients", [](bool strict) { return new Strict{strict, std::nullopt}; },
        py::arg("strict") = true,
        "with cora.strict_gradients(): a not differentiable operation given tensors that need "
        "gradients is an error in the block, not a warning");
    m.def("tensor_ops", &aux_tensor_ops, docs::tensor_ops);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
