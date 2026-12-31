// bind_linprog - the Python binding of linprog and of a solver of one's own
//
// See also: bindings/bindings.h, bindings.cpp, bind_milinprog

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "global/python/bindings/bindings.h"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A program from arrays: the matrices (m, n), the vectors of their rows and n entries.
LinProg aux_program(const py::object &f, const py::object &Aineq, const py::object &bineq,
                    const py::object &Aeq, const py::object &beq, const py::object &lb,
                    const py::object &ub) {
    LinProg lp;
    lp.f = numbers_of(f, "f");
    lp.n = int(lp.f.size());
    lp.Aineq = numbers_of(Aineq, "Aineq");
    lp.bineq = numbers_of(bineq, "bineq");
    lp.Aeq = numbers_of(Aeq, "Aeq");
    lp.beq = numbers_of(beq, "beq");
    lp.lb = numbers_of(lb, "lb");
    lp.ub = numbers_of(ub, "ub");
    // sizes that do not fit would read other rows
    const std::size_t n = lp.f.size();
    if (lp.Aineq.size() != n * lp.bineq.size() || lp.Aeq.size() != n * lp.beq.size() ||
        (!lp.lb.empty() && lp.lb.size() != n) || (!lp.ub.empty() && lp.ub.size() != n)) {
        CORA_FAIL(Error::wrong_value, "Aineq and Aeq need a column per entry of f and a row per "
                                      "entry of bineq and beq, lb and ub an entry per one of f");
    }
    return lp;
}

/// The status of a name.
LinProgResult::Status aux_status(const std::string &name) {
    using Status = LinProgResult::Status;
    for (const Status s : {Status::optimal, Status::infeasible, Status::unbounded}) {
        if (to_string(s) == name) {
            return s;
        }
    }
    CORA_FAIL(Error::wrong_value,
              "status is \"optimal\", \"infeasible\" or \"unbounded\", not \"" + name + "\"");
}

/// The answer of a solver written in Python.
LinProgResult aux_result(const std::string &status, const py::object &x,
                         const py::object &dual_ineq, const py::object &dual_eq) {
    LinProgResult r;
    r.status = aux_status(status);
    r.x = numbers_of(x, "x");
    r.dual_ineq = numbers_of(dual_ineq, "dual_ineq");
    r.dual_eq = numbers_of(dual_eq, "dual_eq");
    return r;
}

/// `linprog` of arrays for Python.
LinProgResult aux_linprog(const py::object &f, const py::object &Aineq, const py::object &bineq,
                          const py::object &Aeq, const py::object &beq, const py::object &lb,
                          const py::object &ub, std::optional<bool> check) {
    return linprog(aux_program(f, Aineq, bineq, Aeq, beq, lb, ub), check);
}

/// The members of a program.
void aux_bind_program(py::module_ &m) {
    py::class_<LinProg>(m, "LinProg", docs::LinProg)
        .def(py::init(&aux_program), py::arg("f"), py::arg("Aineq") = py::none(),
             py::arg("bineq") = py::none(), py::arg("Aeq") = py::none(),
             py::arg("beq") = py::none(), py::arg("lb") = py::none(), py::arg("ub") = py::none(),
             docs::LinProg)
        .def_readonly("n", &LinProg::n, docs::LinProg_n)
        .def_readonly("f", &LinProg::f, docs::LinProg_f)
        .def_property_readonly(
            "Aineq", [](const LinProg &p) { return matrix_array(p.Aineq, p.n); },
            docs::LinProg_Aineq)
        .def_readonly("bineq", &LinProg::bineq, docs::LinProg_bineq)
        .def_property_readonly(
            "Aeq", [](const LinProg &p) { return matrix_array(p.Aeq, p.n); }, docs::LinProg_Aeq)
        .def_readonly("beq", &LinProg::beq, docs::LinProg_beq)
        .def_readonly("lb", &LinProg::lb, docs::LinProg_lb)
        .def_readonly("ub", &LinProg::ub, docs::LinProg_ub);
}

/// The members of an answer.
void aux_bind_result(py::module_ &m) {
    py::class_<LinProgResult>(m, "LinProgResult", docs::LinProgResult)
        .def(py::init(&aux_result), py::arg("status"), py::arg("x") = py::none(),
             py::arg("dual_ineq") = py::none(), py::arg("dual_eq") = py::none(),
             docs::LinProgResult)
        .def_property_readonly(
            "status", [](const LinProgResult &r) { return to_string(r.status); },
            docs::LinProgResult_status)
        .def_readonly("x", &LinProgResult::x, docs::LinProgResult_x)
        .def_readonly("fval", &LinProgResult::fval, docs::LinProgResult_fval)
        .def_readonly("dual_ineq", &LinProgResult::dual_ineq, docs::LinProgResult_dual_ineq)
        .def_readonly("dual_eq", &LinProgResult::dual_eq, docs::LinProgResult_dual_eq)
        .def_readonly("lower", &LinProgResult::lower, docs::LinProgResult_lower)
        .def_readonly("upper", &LinProgResult::upper, docs::LinProgResult_upper)
        .def_readonly("feasible", &LinProgResult::feasible, docs::LinProgResult_feasible)
        .def_readonly("empty", &LinProgResult::empty, docs::LinProgResult_empty);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_linprog(py::module_ &m) {
    aux_bind_program(m);
    aux_bind_result(m);
    m.def("linprog", &aux_linprog, py::arg("f"), py::arg("Aineq") = py::none(),
          py::arg("bineq") = py::none(), py::arg("Aeq") = py::none(), py::arg("beq") = py::none(),
          py::arg("lb") = py::none(), py::arg("ub") = py::none(), py::arg("check") = py::none(),
          docs::linprog_LinProg_optionalbool);
    using Solver = PyScope<LinProgSolverScope, LinProgSolver>;
    bind_scope<LinProgSolverScope, LinProgSolver>(m, "_LinProgSolverScope",
                                                  "A solver of linear programs in a with block");
    m.def(
        "linprog_solver",
        [](LinProgSolver solver) { return new Solver{std::move(solver), std::nullopt}; },
        py::arg("solver").none(true),
        "with cora.linprog_solver(solve): the linear programs in the block are solved by "
        "solve(lp, costs), which returns a LinProgResult (status, x, dual_ineq, dual_eq) per cost; "
        "each answer is checked exactly, and the built-in solver answers where the check does not "
        "confirm it; None: the built-in solver");
    m.def("set_linprog_solver", &set_linprog_solver, py::arg("solver").none(true),
          docs::set_linprog_solver);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
