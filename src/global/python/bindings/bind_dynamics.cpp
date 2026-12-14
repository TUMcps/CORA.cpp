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

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_dynamics(py::module_ &m) {
    py::class_<Dynamics> dynamics(m, "Dynamics", docs::Dynamics);
    py::class_<ContDynamics, Dynamics> cont(m, "ContDynamics", docs::ContDynamics);
    py::class_<DiscDynamics, Dynamics> disc(m, "DiscDynamics", docs::DiscDynamics);


    // Basic ---------------------------------------------------------------------------------------

    dynamics.def_property("name", &Dynamics::name, &Dynamics::set_name, docs::Dynamics_name)
        .def_property_readonly("dim", &Dynamics::dim, docs::Dynamics_dim)
        .def_property_readonly("input_dim", &Dynamics::input_dim, docs::Dynamics_input_dim)
        .def_property_readonly("output_dim", &Dynamics::output_dim, docs::Dynamics_output_dim);
    def_display(dynamics);
    disc.def_property_readonly("time_step", &DiscDynamics::time_step, docs::DiscDynamics_time_step);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
