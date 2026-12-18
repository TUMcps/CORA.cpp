// bind_dynamics - the Python binding of the base classes of the systems
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "global/python/bindings/bindings.h"

#include <optional>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// ContDynamics `dynamics` for Python: the field at the points x (and the inputs u).
auto aux_dynamics(const ContDynamics &sys, const py::object &x, const py::object &u) {
    const std::optional<Tensor> input =
        u.is_none() ? std::nullopt : std::optional<Tensor>(point_of(u, "the input"));
    return values(sys.dynamics(point_of(x, "the states"), input));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_dynamics(py::module_ &m) {
    py::class_<Dynamics> dynamics(m, "Dynamics", docs::Dynamics);
    {
        py::class_<ContDynamics, Dynamics> cls(m, "ContDynamics", docs::ContDynamics);
        cls.def("dynamics", &aux_dynamics, py::arg("x"), py::arg("u") = py::none(),
                docs::ContDynamics_dynamics);
    }
    {
        py::class_<DiscDynamics, Dynamics> cls(m, "DiscDynamics", docs::DiscDynamics);
        cls.def_property_readonly("time_step", &DiscDynamics::time_step,
                                  docs::DiscDynamics_time_step);
    }


    // Basic ---------------------------------------------------------------------------------------

    dynamics.def_property("name", &Dynamics::name, &Dynamics::set_name, docs::Dynamics_name)
        .def_property_readonly("dim", &Dynamics::dim, docs::Dynamics_dim)
        .def_property_readonly("input_dim", &Dynamics::input_dim, docs::Dynamics_input_dim)
        .def_property_readonly("output_dim", &Dynamics::output_dim, docs::Dynamics_output_dim);
    def_display(dynamics);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
