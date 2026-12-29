// bind_milinprog - the Python binding of milinprog
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/milinprog.h"
#include "global/python/bindings/bindings.h"

#include <pybind11/numpy.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The numbers of an array row by row, none for None.
std::vector<double> aux_numbers(const py::object &o, const char *what) {
    return o.is_none() ? std::vector<double>() : point_of(o, what).data();
}

/// The rows of a matrix with n columns as an array (m, n).
py::array_t<double> aux_matrix(const std::vector<double> &A, int n) {
    return py::array_t<double>({py::ssize_t(A.size()) / n, py::ssize_t(n)}, A.data());
}

/// A program from arrays: the matrices (m, n), the vectors of their rows and n entries.
MiLinProg aux_program(const py::object &f, const std::vector<int> &intcon, const py::object &Aineq,
                      const py::object &bineq, const py::object &Aeq, const py::object &beq,
                      const py::object &lb, const py::object &ub) {
    MiLinProg p;
    p.lp.f = aux_numbers(f, "f");
    p.lp.n = int(p.lp.f.size());
    p.lp.Aineq = aux_numbers(Aineq, "Aineq");
    p.lp.bineq = aux_numbers(bineq, "bineq");
    p.lp.Aeq = aux_numbers(Aeq, "Aeq");
    p.lp.beq = aux_numbers(beq, "beq");
    p.lp.lb = aux_numbers(lb, "lb");
    p.lp.ub = aux_numbers(ub, "ub");
    p.intcon = intcon;
    return p;
}

/// `milinprog` of arrays for Python.
MiLinProgResult aux_milinprog(const py::object &f, const std::vector<int> &intcon,
                              const py::object &Aineq, const py::object &bineq,
                              const py::object &Aeq, const py::object &beq, const py::object &lb,
                              const py::object &ub, int64_t max_nodes, double max_time,
                              double gap_abs, double gap_rel, std::optional<double> row_tol,
                              const std::string &branching, bool heuristic) {
    return milinprog(aux_program(f, intcon, Aineq, bineq, Aeq, beq, lb, ub),
                     {max_nodes, max_time, gap_abs, gap_rel,
                      row_tol.value_or(MiLinProgOptions{}.row_tol), branching, heuristic});
}

/// `milinprog` of a ready program for Python, with its limits.
MiLinProgResult aux_milinprog_of(const MiLinProg &p, int64_t max_nodes, double max_time,
                                 std::optional<double> row_tol) {
    MiLinProgOptions options;
    options.max_nodes = max_nodes;
    options.max_time = max_time;
    options.row_tol = row_tol.value_or(options.row_tol);
    return milinprog(p, options);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_milinprog(py::module_ &m) {
    const MiLinProgOptions o;
    py::class_<MiLinProg>(m, "MiLinProg", docs::MiLinProg)
        .def(py::init(&aux_program), py::arg("f"), py::arg("intcon"), py::arg("Aineq") = py::none(),
             py::arg("bineq") = py::none(), py::arg("Aeq") = py::none(),
             py::arg("beq") = py::none(), py::arg("lb") = py::none(), py::arg("ub") = py::none(),
             docs::MiLinProg)
        .def_property_readonly(
            "n", [](const MiLinProg &p) { return p.lp.n; }, docs::MiLinProg_lp)
        .def_readonly("intcon", &MiLinProg::intcon, docs::MiLinProg_intcon)
        .def_property_readonly(
            "f", [](const MiLinProg &p) { return p.lp.f; }, docs::LinProg_f)
        .def_property_readonly(
            "Aineq", [](const MiLinProg &p) { return aux_matrix(p.lp.Aineq, p.lp.n); },
            docs::LinProg_Aineq)
        .def_property_readonly(
            "bineq", [](const MiLinProg &p) { return p.lp.bineq; }, docs::LinProg_bineq)
        .def_property_readonly(
            "Aeq", [](const MiLinProg &p) { return aux_matrix(p.lp.Aeq, p.lp.n); },
            docs::LinProg_Aeq)
        .def_property_readonly(
            "beq", [](const MiLinProg &p) { return p.lp.beq; }, docs::LinProg_beq)
        .def_property_readonly(
            "lb", [](const MiLinProg &p) { return p.lp.lb; }, docs::LinProg_lb)
        .def_property_readonly("ub", [](const MiLinProg &p) { return p.lp.ub; }, docs::LinProg_ub);
    py::class_<MiLinProgResult>(m, "MiLinProgResult", docs::MiLinProgResult)
        .def_property_readonly(
            "status", [](const MiLinProgResult &r) { return to_string(r.status); },
            docs::MiLinProgResult_status)
        .def_readonly("x", &MiLinProgResult::x, docs::MiLinProgResult_x)
        .def_readonly("fval", &MiLinProgResult::fval, docs::MiLinProgResult_fval)
        .def_readonly("bound", &MiLinProgResult::bound, docs::MiLinProgResult_bound)
        .def_readonly("nodes", &MiLinProgResult::nodes, docs::MiLinProgResult_nodes)
        .def_readonly("programs", &MiLinProgResult::programs, docs::MiLinProgResult_programs)
        .def_readonly("time", &MiLinProgResult::time, docs::MiLinProgResult_time);
    m.def("milinprog", &aux_milinprog_of, py::arg("problem"), py::arg("max_nodes") = o.max_nodes,
          py::arg("max_time") = o.max_time, py::arg("row_tol") = py::none(), docs::milinprog);
    m.def("milinprog", &aux_milinprog, py::arg("f"), py::arg("intcon"),
          py::arg("Aineq") = py::none(), py::arg("bineq") = py::none(), py::arg("Aeq") = py::none(),
          py::arg("beq") = py::none(), py::arg("lb") = py::none(), py::arg("ub") = py::none(),
          py::arg("max_nodes") = o.max_nodes, py::arg("max_time") = o.max_time,
          py::arg("gap_abs") = o.gap_abs, py::arg("gap_rel") = o.gap_rel,
          py::arg("row_tol") = py::none(), py::arg("branching") = o.branching,
          py::arg("heuristic") = o.heuristic, docs::milinprog);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
