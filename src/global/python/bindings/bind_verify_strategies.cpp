// bind_verify_strategies - own strategies of the network verifier, written in Python
//
// An attack and a bounding get the task as plain data (a VerifyTask: the network, the intervals,
// the unsafe polytopes, the seconds left), a heuristic gets arrays. verify checks every point an
// attack returns, so a wrong attack finds nothing; the "unsat" of a bounding is taken as it is, and
// the result names it in `trusted`.
//
// See also: bind_verify, nn/neural_network/verify.h, cora/nn/strategies.py

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses the strategies of verify by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/python/bindings/bindings.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::nn;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Function = std::shared_ptr<py::object>;

/// The task of an attack or a bounding as plain data.
struct VerifyTask {
    /// The network in float64.
    NeuralNetwork net;
    /// The search intervals (C, n).
    Tensor lo, hi;
    /// The interval of each polytope (P).
    std::vector<int64_t> poly_case;
    /// The unsafe polytopes A y <= b: (P, K, m) and (P, K).
    Tensor A, b;
    /// The time that is left.
    double seconds = 0;
};

/// The task of a problem until the deadline.
VerifyTask aux_task(const NnProblem &problem, double deadline) {
    const NnProperty &p = problem.property();
    return {problem.net(),
            problem.outer_lo,
            problem.outer_hi,
            p.poly_case,
            p.A,
            p.b,
            std::max(0.0, deadline - now_seconds())};
}

/// An attack of Python: its points, each one checked.
class ScriptAttack : public Attack {
  public:
    /// The attack of a function.
    explicit ScriptAttack(Function f) : f_(std::move(f)) {}

    /// The first of the function's points that is a counterexample.
    AttackResult run(NnProblem &problem, double deadline, int64_t /*rounds*/) override {
        AttackResult out;
        const py::gil_scoped_acquire gil;
        const py::object points = (*f_)(aux_task(problem, deadline));
        if (points.is_none()) {
            return out;
        }
        // one point, or one per row
        const int64_t n = problem.net().input_dim();
        const Tensor given = tensor_of(points, "the points of the attack");
        if (given.ndim() < 1 || given.ndim() > 2 || given.size(-1) != n) {
            CORA_FAIL(Error::wrong_value, "the attack has to return points with " +
                                              std::to_string(n) + " numbers each, or None");
        }
        const Tensor x = given.reshape({given.numel() / n, n});
        out.candidates = x.size(0);
        for (int64_t k = 0; k < x.size(0) && now_seconds() < deadline; ++k) {
            const Tensor point = x.slice(0, k, k + 1).reshape({n});
            if (auto y = problem.confirm(Tensor::like(problem.outer_lo, point.data(), {n}))) {
                out.x = problem.confirmed;
                out.y = std::move(*y);
                return out;
            }
        }
        return out;
    }

  private:
    Function f_;
};

/// A bounding of Python: its verdict.
class ScriptBounding : public Bounding {
  public:
    /// The bounding of a function under its name.
    ScriptBounding(std::string name, Function f) : name_(std::move(name)), f_(std::move(f)) {}

    /// Nothing to prepare.
    bool prepare(NnProblem & /*problem*/) override { return true; }

    /// The verdict of the function, "unsat" or "unknown".
    std::string branch_and_bound(NnProblem &problem, double deadline,
                                 std::map<std::string, double> & /*stats*/,
                                 AttackResult & /*found*/) override {
        const py::gil_scoped_acquire gil;
        const py::object verdict = (*f_)(aux_task(problem, deadline));
        const std::string text = py::str(verdict);
        if (!py::isinstance<py::str>(verdict) || (text != "unsat" && text != "unknown")) {
            CORA_FAIL(Error::wrong_value, "the bounding '" + name_ +
                                              "' has to return \"unsat\" or \"unknown\", got " +
                                              std::string(py::repr(verdict)));
        }
        return text;
    }

  private:
    std::string name_;
    Function f_;
};

/// A tensor of a heuristic's inputs, None where it is not computed.
py::object aux_input(const Tensor &t) { return t.defined() ? values(t) : py::none(); }

/// The scores of a heuristic of Python, of the shape of its inputs.
Tensor aux_score(const Function &f, const HeuristicInputs &in) {
    const py::gil_scoped_acquire gil;
    const Tensor score = tensor_of((*f)(aux_input(in.l), aux_input(in.u), aux_input(in.er),
                                        aux_input(in.sens), aux_input(in.grad)),
                                   "the scores of the heuristic");
    if (score.shape() != in.l.shape()) {
        CORA_FAIL(Error::wrong_value, "the heuristic has to return one score per entry of l");
    }
    return Tensor::like(in.l, score.data(), score.shape());
}

/// The dimensions a heuristic of Python splits, one per interval.
std::vector<int64_t> aux_dimensions(const Function &f, const Tensor &lo, const Tensor &hi) {
    const py::gil_scoped_acquire gil;
    const auto dims = py::cast<std::vector<int64_t>>((*f)(values(lo), values(hi)));
    const int64_t n = lo.size(-1);
    const bool inside =
        std::all_of(dims.begin(), dims.end(), [n](int64_t d) { return d >= 0 && d < n; });
    if (int64_t(dims.size()) != lo.size(0) || !inside) {
        CORA_FAIL(Error::wrong_value, "the heuristic has to return one dimension from 0 to " +
                                          std::to_string(n - 1) + " per interval");
    }
    return dims;
}

/// The Python function `_register_attack`.
void aux_register_attack(const std::string &name, const py::function &f) {
    const Function fn = kept_function(f);
    register_attack(name,
                    [fn](const NnVerifyOptions &) { return std::make_unique<ScriptAttack>(fn); });
}

/// The Python function `_register_bounding`.
void aux_register_bounding(const std::string &name, const py::function &f) {
    const Function fn = kept_function(f);
    register_bounding(name, [fn, name](const NnVerifyOptions &) {
        return std::make_unique<ScriptBounding>(name, fn);
    });
}

/// The Python function `_register_heuristic`.
void aux_register_heuristic(const std::string &name, const py::function &f, bool sens, bool grad) {
    const Function fn = kept_function(f);
    register_heuristic(
        name, {[fn](const HeuristicInputs &in) { return aux_score(fn, in); }, sens, grad, false});
}

/// The Python function `_register_input_split_heuristic`.
void aux_register_input_split(const std::string &name, const py::function &f) {
    const Function fn = kept_function(f);
    register_input_split_heuristic(
        name, [fn](NnProblem &, const Tensor &lo, const Tensor &hi, const Tensor & /*cases*/) {
            return aux_dimensions(fn, lo, hi);
        });
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_verify_strategies(py::module_ &m) {
    py::class_<VerifyTask>(m, "VerifyTask",
                           "What an own attack or bounding of the network verifier gets: the "
                           "instance as plain data and the seconds left")
        .def_readonly("net", &VerifyTask::net, "The network, in float64")
        .def_property_readonly(
            "lo", [](const VerifyTask &t) { return matrix(t.lo); },
            "The lower ends of the input intervals (C, n)")
        .def_property_readonly(
            "hi", [](const VerifyTask &t) { return matrix(t.hi); },
            "The upper ends of the input intervals (C, n)")
        .def_readonly("poly_case", &VerifyTask::poly_case,
                      "The input interval that each unsafe polytope belongs to (P)")
        .def_property_readonly(
            "A", [](const VerifyTask &t) { return matrix(t.A); },
            "The unsafe polytopes A[p] y <= b[p] (P, K, m)")
        .def_property_readonly(
            "b", [](const VerifyTask &t) { return matrix(t.b); },
            "Their right-hand sides (P, K); +inf in a padding row")
        .def_readonly("seconds", &VerifyTask::seconds, "The seconds left");


    // Registering ---------------------------------------------------------------------------------

    m.def("_register_attack", &aux_register_attack, py::arg("name"), py::arg("function"),
          "Stores an attack of Python");
    m.def("_register_bounding", &aux_register_bounding, py::arg("name"), py::arg("function"),
          "Stores a bounding of Python");
    m.def("_register_heuristic", &aux_register_heuristic, py::arg("name"), py::arg("function"),
          py::arg("sens"), py::arg("grad"), "Stores a neuron heuristic of Python");
    m.def("_register_input_split_heuristic", &aux_register_input_split, py::arg("name"),
          py::arg("function"), "Stores an input split heuristic of Python");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
