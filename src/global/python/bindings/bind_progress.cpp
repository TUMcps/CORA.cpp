// bind_progress - the Python binding of the progress line: cora.Progress
//
// The counter is the library's (cora/global/progress.h): Python's `cora.progress(...)` loop
// (cora/_progress.py) counts on it, and so does a thread that calls `Progress.step`. The calls give
// up the GIL, so that a thread that draws through Python's sys.stdout never waits for one that
// counts.
//
// Syntax:
//           p = cora.Progress(n, "regions")
//           p.step()
//           p.finish()
//
// See also: bindings/bindings.h, cora/global/progress.h

// Authors:       Claude Sonnet 5.5
// Written:       13-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no progress bar.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/progress.h"
#include "global/python/bindings/bindings.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

using namespace cora;
using namespace cora::python;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A counter of the given length, made without the GIL.
std::unique_ptr<Progress> aux_progress(std::optional<std::size_t> total, const std::string &unit,
                                       bool keep, std::optional<bool> verbose,
                                       const std::string &name, const std::string &fallback) {
    const py::gil_scoped_release release;
    return std::make_unique<Progress>(total, unit, ProgressOptions{keep, verbose, name, fallback});
}

/// Replaces the clock of the progress lines by a Python function, and their timing.
void aux_set_clock(const py::object &clock, std::optional<double> first,
                   std::optional<double> redraw, std::optional<double> plain) {
    // the function lives as long as the clock, and is freed with the GIL
    std::function<double()> read;
    if (!clock.is_none()) {
        const std::shared_ptr<py::object> held(new py::object(clock), [](py::object *o) {
            const py::gil_scoped_acquire gil;
            delete o;
        });
        read = [held]() {
            const py::gil_scoped_acquire gil;
            return (*held)().cast<double>();
        };
    }
    std::optional<cora::detail::ProgressTiming> timing;
    if (first || redraw || plain) {
        timing = cora::detail::ProgressTiming{first.value_or(1.0), redraw.value_or(0.1),
                                              plain.value_or(10.0)};
    }
    const py::gil_scoped_release release;
    cora::detail::set_progress_clock(std::move(read), timing);
}

/// `with Progress(...) as p`: the counter itself.
Progress &aux_enter(Progress &p) { return p; }

/// The end of the `with` block: the line ends at the count reached.
void aux_exit(Progress &p, const py::args & /*exception*/) {
    const py::gil_scoped_release release;
    p.finish();
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora.Progress.
void bind_progress(py::module_ &m) {
    // The counter ---------------------------------------------------------------------------------

    py::class_<Progress>(m, "Progress", docs::Progress)
        .def(py::init(&aux_progress), py::arg("total"), py::arg("unit") = "",
             py::arg("keep") = false, py::arg("verbose") = py::none(), py::arg("name") = "",
             py::arg("fallback") = "")
        .def("step", &Progress::step, py::arg("n") = 1, py::call_guard<py::gil_scoped_release>(),
             docs::Progress_step)
        .def("finish", &Progress::finish, py::call_guard<py::gil_scoped_release>(),
             docs::Progress_finish)
        .def_property_readonly("count", &Progress::count, docs::Progress_count)
        .def_property_readonly("total", &Progress::total, docs::Progress_total)
        .def_property_readonly("unit", &Progress::unit, docs::Progress_unit)
        .def("__enter__", &aux_enter, py::return_value_policy::reference)
        .def("__exit__", &aux_exit, "Ends the line at the count reached");


    // The clock for tests -------------------------------------------------------------------------

    m.def("_set_progress_clock", &aux_set_clock, py::arg("clock") = py::none(),
          py::arg("first") = py::none(), py::arg("redraw") = py::none(),
          py::arg("plain") = py::none());
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
