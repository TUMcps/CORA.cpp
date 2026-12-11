// bind_lin_param_sys - the Python binding of lin param sys
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/lin_param_reach.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <optional>
#include <string>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A LinParamSys from Python arguments.
auto aux_from_matrix_zonotope(const Zonotope &A, const py::object &B, const py::object &c,
                              const std::string &type) {
    const auto opt = [](const py::object &o, const char *what, bool is_matrix) {
        if (o.is_none()) {
            return std::optional<Tensor>();
        }
        return std::optional<Tensor>(is_matrix ? matrix_of(o, what) : point_of(o, what));
    };
    // constant or varying parameters, as CORA's 'constParam' and 'varParam'
    if (type != "constant" && type != "varying") {
        CORA_FAIL(Error::wrong_value,
                  "LinParamSys: type is 'constant' or 'varying', got '" + type + "'");
    }
    return LinParamSys(A, opt(B, "B", true), opt(c, "c", false),
                       type == "constant" ? ParamType::constant : ParamType::varying);
}

/// LinParamSys `type` for Python.
auto aux_type(const LinParamSys &sys) {
    return std::string(sys.type() == ParamType::constant ? "constant" : "varying");
}

/// LinParamSys `reach` for Python.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const LinParamSys &sys = py::cast<const LinParamSys &>(self);
    return run_with_kwargs<ReachProblem<>, alg::LinParamReach>(
        self, "reach", args, kwargs, {}, [&](const ReachProblem<> &p, const alg::LinParamReach &a) {
            // reach with the problem and the algorithm as keywords
            return py::cast(sys.reach(p, a));
        });
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_lin_param_sys(py::module_ &m) {
    py::class_<LinParamSys> cls(m, "LinParamSys", docs::LinParamSys);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_matrix_zonotope), py::arg("A"), py::arg("B") = py::none(),
            py::arg("c") = py::none(), py::arg("type") = "constant", docs::LinParamSys_LinParamSys);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly("A", &LinParamSys::A, docs::LinParamSys_A)
        .def_property_readonly("type", &aux_type, docs::LinParamSys_type)
        .def_property_readonly("dim", &LinParamSys::dim, docs::LinParamSys_dim);


    // Reachability --------------------------------------------------------------------------------

    cls.def("reach", &aux_reach, docs::LinParamSys_reach);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
