// spaceex_testing - what the tests of the SpaceEx converter share
//
// The models and the results of CORA stand in tests/data/spaceex; spaceex_reference.m there wrote
// the results. compare_with_cora lists every difference between a model and CORA's result:
// matrices entry by entry, nonlinear functions at three points, polytopes as sets, level sets by
// the values of their constraints, names, targets, labels and binds. same_system does so for two
// models of CORA.cpp.
//
// Syntax:
//           SpaceExModel m = test::load("test_linear1");
//           std::vector<std::string> d = test::compare_with_cora(m, test::reference("...", true));
//           bool same = test::same_system(a, b);
//
// See also: testing.h, tests/data/spaceex/spaceex_reference.m

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace test {

/// The path of a file of the test data.
inline std::string data_file(const std::string &name) {
    return std::string(CORACPP_TEST_DATA) + "/spaceex/" + name;
}

/// The model of the test data with the name, its jumps urgent as in CORA, whose results are the
/// reference.
inline cora::dynamics::SpaceExModel load(const std::string &name, bool parallel = true) {
    return cora::dynamics::spaceex2cora(data_file(name + ".xml"), parallel, "", "", "", true);
}

/// The text of a file.
inline std::string read_text(const std::string &file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// The result of CORA for the model.
inline cora::Json reference(const std::string &name, bool parallel) {
    return cora::Json::parse(
        read_text(data_file("reference/" + name + (parallel ? "_parallel" : "_flat") + ".json")));
}

/// A file in the temporary folder with the text; it is removed at the end.
class TempFile {
  public:
    explicit TempFile(const std::string &name, const std::string &text = "")
        : path_((std::filesystem::temp_directory_path() / ("cora_spaceex_" + tag() + "_" + name))
                    .string()) {
        std::ofstream(path_, std::ios::binary) << text;
    }
    TempFile(const TempFile &) = delete;
    TempFile &operator=(const TempFile &) = delete;
    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    const std::string &path() const { return path_; }

  private:
    /// A number of this process, since tests run side by side.
    static const std::string &tag() {
        static const std::string number = std::to_string(std::random_device{}());
        return number;
    }

    std::string path_;
};


// Numbers -----------------------------------------------------------------------------------------

/// The number with all its digits.
inline std::string digits(double x) {
    std::ostringstream out;
    out.precision(17);
    out << x;
    return out.str();
}

/// A matrix of the reference: its numbers row by row (Inf and NaN are texts or null there).
struct Matrix {
    int64_t rows = 0, cols = 0;
    std::vector<double> data;

    double at(int64_t i, int64_t j) const { return data[std::size_t(i * cols + j)]; }
};

inline Matrix matrix_of(const cora::Json &j) {
    Matrix m{j["rows"].integer(), j["cols"].integer(), {}};
    for (const cora::Json &x : j["data"].items) {
        m.data.push_back(x.number());
    }
    return m;
}

inline cora::Tensor tensor_of(const Matrix &m) {
    return cora::Tensor::from_data(m.data, {m.rows, m.cols});
}

/// Point k = 1, 2, 3 of the reference: n states and m inputs.
inline std::vector<double> sample_point(int64_t k, int64_t n, int64_t m) {
    std::vector<double> z;
    for (int64_t i = 1; i <= n; ++i) {
        z.push_back(0.5 + 0.1 * double((i * k) % 7));
    }
    for (int64_t j = 1; j <= m; ++j) {
        z.push_back(0.7 + 0.1 * double((j * k) % 5));
    }
    return z;
}

/// The values of the expressions at a point.
inline std::vector<double> values_at(const std::vector<cora::tensor::Expr> &f,
                                     const std::vector<double> &z) {
    std::vector<double> out;
    out.reserve(f.size());
    for (const cora::tensor::Expr &e : f) {
        out.push_back(e.eval(z));
    }
    return out;
}

inline bool same_numbers(const std::vector<double> &a, const std::vector<double> &b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
               return (std::isnan(x) && std::isnan(y)) || close(x, y, 1e-10);
           });
}


// Sets --------------------------------------------------------------------------------------------

/// The values of f <= 0 at a point, an equality as f and -f; sorted and each once,
/// since their order is free.
inline std::vector<double> constraint_values(std::vector<double> f, const std::vector<bool> &eq) {
    const std::size_t k = f.size();
    for (std::size_t i = 0; i < k; ++i) {
        if (eq[i]) {
            f.push_back(-f[i]);
        }
    }
    std::sort(f.begin(), f.end());
    f.erase(std::unique(f.begin(), f.end()), f.end());
    return f;
}

inline std::vector<double> constraint_values(const cora::sets::LevelSet &L,
                                             const std::vector<double> &z) {
    std::vector<bool> eq;
    for (const cora::sets::CompOp op : L.comp_ops()) {
        eq.push_back(op == cora::sets::CompOp::eq);
    }
    return constraint_values(values_at(L.equations(), z), eq);
}

/// Whether the polytope holds no point.
inline bool is_empty(const cora::sets::Polytope &P) { return P.representsa("emptySet"); }

/// Whether two polytopes are the same set: neither reaches beyond a row of the other.
inline bool same_polytope(const cora::sets::Polytope &P, const cora::sets::Polytope &Q) {
    if (is_empty(P) || is_empty(Q)) {
        return is_empty(P) && is_empty(Q);
    }
    const auto inside = [](const cora::sets::Polytope &S, const cora::sets::Polytope &T) {
        const cora::sets::Polytope::Constraints c = T.constraints();
        const auto below = [&](const cora::Tensor &A, const cora::Tensor &b, double sign) {
            const std::vector<double> a = A.data(), bound = b.data();
            const std::size_t n = std::size_t(T.dim());
            for (std::size_t i = 0; i < bound.size(); ++i) {
                std::vector<double> d(a.begin() + std::ptrdiff_t(i * n),
                                      a.begin() + std::ptrdiff_t((i + 1) * n));
                for (double &x : d) {
                    x *= sign;
                }
                const double top =
                    S.support_function(cora::Tensor::from_data(d, {int64_t(n)})).item();
                if (!(top <= sign * bound[i] + 1e-8 * (1.0 + std::abs(bound[i])))) {
                    return false;
                }
            }
            return true;
        };
        return below(c.A, c.b, 1.0) && below(c.Ae, c.be, 1.0) && below(c.Ae, c.be, -1.0);
    };
    return inside(P, Q) && inside(Q, P);
}

/// Whether the region is the set of the reference.
inline bool same_region(const cora::dynamics::Region &region, const cora::Json &j) {
    const std::string cls = j["class"].text;
    const int64_t n = j["dim"].integer();
    if (cls == "levelSet") {
        const auto *L = std::get_if<cora::sets::LevelSet>(&region);
        std::vector<bool> eq;
        for (const cora::Json &op : j["ops"].items) {
            eq.push_back(op.text == "==");
        }
        bool same = L != nullptr;
        for (int64_t k = 1; same && k <= 3; ++k) {
            same = same_numbers(
                constraint_values(*L, sample_point(k, n, 0)),
                constraint_values(matrix_of(j["values"][std::size_t(k - 1)]).data, eq));
        }
        return same;
    }
    const auto *P = std::get_if<cora::sets::Polytope>(&region);
    if (P == nullptr) {
        return false;
    }
    // CORA's space without dimensions holds its one point
    if (n == 0) {
        return cls != "emptySet";
    }
    if (cls == "emptySet") {
        return is_empty(*P);
    }
    if (cls == "fullspace") {
        return same_polytope(*P, cora::sets::Polytope::inf(n));
    }
    const Matrix b = matrix_of(j["b"]), be = matrix_of(j["be"]);
    return same_polytope(*P, cora::sets::Polytope(tensor_of(matrix_of(j["A"])),
                                                  cora::Tensor::from_data(b.data, {b.rows}),
                                                  tensor_of(matrix_of(j["Ae"])),
                                                  cora::Tensor::from_data(be.data, {be.rows})));
}


// Systems -----------------------------------------------------------------------------------------

/// The matrix with the values of the tensor; zeros for none.
inline bool same_matrix(const std::optional<cora::Tensor> &M, const Matrix &m) {
    if (!M || M->data().empty()) {
        return std::all_of(m.data.begin(), m.data.end(), [](double x) { return x == 0.0; });
    }
    return same_numbers(M->data(), m.data);
}

/// The outputs of a location or a continuous system at a point.
inline std::vector<double> output_values(const cora::dynamics::Location &loc,
                                         const std::vector<double> &z) {
    const auto *linear = std::get_if<cora::dynamics::LinearSys>(&loc.flow());
    if (!loc.output().empty()) {
        return values_at(loc.output(), z);
    }
    if (linear == nullptr || !linear->C()) {
        return {z.begin(), z.begin() + loc.dim()};
    }
    const std::vector<double> C = linear->C()->data();
    std::vector<double> y(std::size_t(linear->C()->shape()[0]), 0.0);
    for (std::size_t i = 0; i < y.size(); ++i) {
        for (std::size_t j = 0; j < std::size_t(loc.dim()); ++j) {
            y[i] += C[i * std::size_t(loc.dim()) + j] * z[j];
        }
    }
    return y;
}

/// The derivatives of a location on its states and inputs, a linear flow as A x + B u + c.
inline std::vector<cora::tensor::Expr> flow_of(const cora::dynamics::Location &loc) {
    if (const auto *f = std::get_if<cora::dynamics::NonlinearSys>(&loc.flow())) {
        return f->expressions();
    }
    const auto &sys = std::get<cora::dynamics::LinearSys>(loc.flow());
    if (loc.dim() == 0) {
        return {}; // a purely discrete component
    }
    return cora::dynamics::LinearReset(sys.A(), sys.B(), loc.c()).nonlinear_reset().expressions();
}

/// Collects the differences between a model and the result of CORA.
class Comparison {
  public:
    std::vector<std::string> differences;
    bool parallel = true;

    void expect(bool same, const std::string &what) {
        if (!same) {
            differences.push_back(what);
        }
    }

    /// The names of a list of the reference; CORA's dummy input is none.
    static std::vector<std::string> names(const cora::Json &j) {
        std::vector<std::string> out;
        for (const cora::Json &name : j.items) {
            if (name.text.rfind("uDummy", 0) == 0) {
                continue;
            }
            // CORA writes i, j, I and J twice, since MATLAB reads them as the imaginary unit
            const std::string &s = name.text;
            const bool unit = std::string("ijIJ").find(s[0]) != std::string::npos &&
                              s.find_first_not_of(s[0]) == std::string::npos;
            out.push_back(unit ? s.substr(1) : s);
        }
        return out;
    }

    void flow(const cora::dynamics::Flow &flow, const cora::Tensor &c, const cora::Json &j,
              const std::string &at) {
        const auto *linear = std::get_if<cora::dynamics::LinearSys>(&flow);
        const auto *f = std::get_if<cora::dynamics::NonlinearSys>(&flow);
        // a linear flow by its matrices, a nonlinear one by its values
        if (j["class"].text == "linearSys") {
            expect(linear != nullptr, at + ": the flow is not linear");
            if (linear != nullptr) {
                expect(same_matrix(linear->A(), matrix_of(j["A"])), at + ": A");
                expect(same_matrix(linear->B(), matrix_of(j["B"])), at + ": B");
                expect(same_matrix(c, matrix_of(j["c"])), at + ": c");
            }
            return;
        }
        expect(f != nullptr, at + ": the flow is not nonlinear");
        for (int64_t k = 1; f != nullptr && k <= 3; ++k) {
            expect(
                same_numbers(values_at(f->expressions(), sample_point(k, f->dim(), f->input_dim())),
                             matrix_of(j["f"][std::size_t(k - 1)]).data),
                at + ": f at point " + std::to_string(k));
        }
    }

    /// The outputs by their names, in the reference `all`.
    void outputs(const std::vector<std::string> &mine, const std::vector<std::string> &all,
                 const std::function<std::vector<double>(const std::vector<double> &)> &value,
                 int64_t n, int64_t m, const cora::Json &j, const std::string &at) {
        for (int64_t k = 1; !mine.empty() && k <= 3; ++k) {
            const std::vector<double> z = sample_point(k, n, m), y = value(z);
            for (std::size_t i = 0; i < mine.size(); ++i) {
                const auto row = std::find(all.begin(), all.end(), mine[i]) - all.begin();
                if (row == std::ptrdiff_t(all.size())) {
                    // a flat automaton of CORA loses the outputs that its components read
                    expect(!parallel, at + ": CORA has no output " + mine[i]);
                    continue;
                }
                // the value of the function g, or of C x + D u + k
                double theirs = 0.0;
                if (const cora::Json *g = j.find("g")) {
                    theirs = matrix_of((*g)[std::size_t(k - 1)]).data[std::size_t(row)];
                } else if (j.find("C") != nullptr) {
                    const Matrix C = matrix_of(j["C"]), D = matrix_of(j["D"]),
                                 K = matrix_of(j["k"]);
                    // the offset, then the terms of the states and the inputs
                    theirs = K.at(row, 0);
                    for (int64_t s = 0; s < n; ++s) {
                        theirs += C.at(row, s) * z[std::size_t(s)];
                    }
                    for (int64_t s = 0; s < m; ++s) {
                        theirs += D.at(row, s) * z[std::size_t(n + s)];
                    }
                } else {
                    expect(false, at + ": CORA has no output equation for " + mine[i]);
                    continue;
                }
                expect(close(y[i], theirs, 1e-10), at + ": output " + mine[i]);
            }
        }
    }

    /// A transition: its target, label, guard and reset.
    void transition(const cora::dynamics::Transition &t, const cora::Json &j, bool labels,
                    const std::string &at) {
        expect(t.target() + 1 == j["target"].integer(), at + ": target");
        expect(!labels || t.label() == j["label"].text, at + ": label");
        expect(same_region(t.guard(), j["guard"]), at + ": guard");
        // a linear reset by its matrices, a nonlinear one by its values
        const cora::Json &r = j["reset"];
        if (r.find("A") != nullptr) {
            const auto *reset = std::get_if<cora::dynamics::LinearReset>(&t.reset());
            expect(reset != nullptr, at + ": the reset is not linear");
            if (reset != nullptr) {
                expect(same_matrix(reset->A(), matrix_of(r["A"])), at + ": A of the reset");
                expect(same_matrix(reset->B(), matrix_of(r["B"])), at + ": B of the reset");
                expect(same_matrix(reset->c(), matrix_of(r["c"])), at + ": c of the reset");
            }
            return;
        }
        // the values of the nonlinear reset at the three points
        const auto *reset = std::get_if<cora::dynamics::NonlinearReset>(&t.reset());
        expect(reset != nullptr, at + ": the reset is not nonlinear");
        for (int64_t k = 1; reset != nullptr && k <= 3; ++k) {
            const std::vector<double> z =
                sample_point(k, reset->pre_state_dim(), reset->input_dim());
            expect(same_numbers(values_at(reset->expressions(), z),
                                matrix_of(r["f"][std::size_t(k - 1)]).data),
                   at + ": the reset at point " + std::to_string(k));
        }
    }

    /// An automaton: every location with its flow, its outputs and its transitions.
    void automaton(const cora::dynamics::HybridAutomaton &HA,
                   const cora::dynamics::SpaceExComponent &names,
                   const std::vector<std::string> &outputs_of_cora, const cora::Json &j,
                   bool labels, const std::string &name) {
        const std::vector<cora::Json> &all = j["locations"].items;
        expect(HA.locations().size() == all.size(), name + ": the number of locations");
        for (std::size_t l = 0; l < std::min(all.size(), HA.locations().size()); ++l) {
            const cora::dynamics::Location &loc = HA.locations()[l];
            const std::string at = name + ", " + loc.name();
            expect(loc.name() == all[l]["name"].text, at + ": the name");
            expect(same_region(loc.invariant(), all[l]["invariant"]), at + ": invariant");
            flow(loc.flow(), loc.c(), all[l]["flow"], at);
            outputs(
                names.outputs, outputs_of_cora,
                [&](const std::vector<double> &z) { return output_values(loc, z); }, loc.dim(),
                loc.input_dim(), all[l]["flow"], at);
            // the transitions in the order of the file
            const std::vector<cora::Json> &jumps = all[l]["transitions"].items;
            expect(jumps.size() == loc.transitions().size(), at + ": the number of transitions");
            for (std::size_t t = 0; t < std::min(jumps.size(), loc.transitions().size()); ++t) {
                transition(loc.transitions()[t], jumps[t], labels,
                           at + ", transition " + std::to_string(t));
            }
        }
    }

    /// The binds: the component and the name of its output; global inputs are compared by being
    /// global, since CORA binds every one to the first.
    void binds(const cora::dynamics::ParallelHybridAutomaton &PHA,
               const std::vector<cora::dynamics::SpaceExComponent> &mine, const cora::Json &j,
               const cora::Json &names_of_cora) {
        // a row (component, output) per input
        for (std::size_t i = 0; i < PHA.components().size(); ++i) {
            const Matrix theirs = matrix_of(j["binds"][i]);
            for (std::size_t k = 0; k < PHA.input_binds()[i].size(); ++k) {
                const cora::dynamics::InputBind &b = PHA.input_binds()[i][k];
                const std::string at = mine[i].name + ": the bind of " + mine[i].inputs[k];
                const auto source = int64_t(theirs.at(int64_t(k), 0));
                expect(source == b.component + 1, at);
                if (source > 0 && source == b.component + 1) {
                    const std::string output =
                        names_of_cora[std::size_t(source - 1)]["outputs"]
                                     [std::size_t(theirs.at(int64_t(k), 1)) - 1]
                                         .text;
                    expect(output == mine[std::size_t(b.component)].outputs[std::size_t(b.index)],
                           at);
                }
            }
        }
    }
};

/// Every difference between a model and the result of CORA, empty if there is none.
inline std::vector<std::string> compare_with_cora(const cora::dynamics::SpaceExModel &model,
                                                  const cora::Json &j) {
    Comparison c;
    c.parallel = j["mode"].text == "parallel";
    const cora::Json &sys = j["system"], &names = j["names"];
    const std::string cls = sys["class"].text;
    // the names of the variables
    c.expect(names.size() == model.components.size(), "the number of components");
    for (std::size_t i = 0; i < std::min(names.size(), model.components.size()); ++i) {
        const cora::dynamics::SpaceExComponent &mine = model.components[i];
        c.expect(mine.name == names[i]["name"].text, mine.name + ": the name");
        c.expect(mine.states == Comparison::names(names[i]["states"]), mine.name + ": the states");
        c.expect(mine.inputs == Comparison::names(names[i]["inputs"]), mine.name + ": the inputs");
    }
    if (!c.differences.empty()) {
        return c.differences;
    }
    // the system
    if (const auto *PHA = std::get_if<cora::dynamics::ParallelHybridAutomaton>(&model.system)) {
        // the components, then what binds them
        c.expect(cls == "parallelHybridAutomaton", "the class is " + cls);
        for (std::size_t i = 0; c.differences.empty() && i < names.size(); ++i) {
            c.automaton(PHA->components()[i], model.components[i],
                        Comparison::names(names[i]["outputs"]), sys["components"][i], true,
                        model.components[i].name);
        }
        if (cls == "parallelHybridAutomaton") {
            c.binds(*PHA, model.components, sys, names);
        }
        return c.differences;
    }
    const std::vector<std::string> outputs = Comparison::names(names[0]["outputs"]);
    if (const auto *HA = std::get_if<cora::dynamics::HybridAutomaton>(&model.system)) {
        // the only component; a linear system with an offset is a location that holds it
        if (cls == "linearSys") {
            const cora::dynamics::Location &loc = HA->locations().front();
            c.flow(loc.flow(), loc.c(), sys, model.name);
            c.outputs(
                model.components[0].outputs, outputs,
                [&](const std::vector<double> &z) { return output_values(loc, z); }, loc.dim(),
                loc.input_dim(), sys, model.name);
            return c.differences;
        }
        // else both are automata
        c.expect(cls == "hybridAutomaton", "the class is " + cls);
        if (c.differences.empty()) {
            c.automaton(*HA, model.components[0], outputs, sys, false, model.components[0].name);
        }
        return c.differences;
    }
    // a continuous system by its flow and its outputs
    const auto *linear = std::get_if<cora::dynamics::LinearSys>(&model.system);
    c.expect(cls == (linear != nullptr ? "linearSys" : "nonlinearSys"), "the class is " + cls);
    if (c.differences.empty()) {
        const auto n = int64_t(model.states.size()), m = int64_t(model.inputs.size());
        const cora::Tensor offset = cora::Tensor::zeros({n});
        const cora::dynamics::Flow flow =
            linear != nullptr ? cora::dynamics::Flow(*linear)
                              : std::get<cora::dynamics::NonlinearSys>(model.system);
        c.flow(flow, offset, sys, model.name);
        if (linear != nullptr) {
            c.outputs(
                model.components[0].outputs, outputs,
                [&](const std::vector<double> &z) { return values_at(model.output, z); }, n, m, sys,
                model.name);
        }
    }
    return c.differences;
}


// Two models --------------------------------------------------------------------------------------

/// Whether two regions are the same set.
inline bool same_region(const cora::dynamics::Region &a, const cora::dynamics::Region &b) {
    const auto *P = std::get_if<cora::sets::Polytope>(&a),
               *Q = std::get_if<cora::sets::Polytope>(&b);
    if (P != nullptr && Q != nullptr) {
        return P->dim() == Q->dim() && (P->dim() == 0 || same_polytope(*P, *Q));
    }
    const auto *L = std::get_if<cora::sets::LevelSet>(&a),
               *M = std::get_if<cora::sets::LevelSet>(&b);
    bool same = L != nullptr && M != nullptr && L->dim() == M->dim();
    for (int64_t k = 1; same && k <= 3; ++k) {
        const std::vector<double> z = sample_point(k, L->dim(), 0);
        same = same_numbers(constraint_values(*L, z), constraint_values(*M, z));
    }
    return same;
}

/// The values of a reset at a point.
inline std::vector<double> reset_values(const cora::dynamics::Reset &r,
                                        const std::vector<double> &z) {
    if (const auto *f = std::get_if<cora::dynamics::NonlinearReset>(&r)) {
        return values_at(f->expressions(), z);
    }
    if (cora::dynamics::reset_pre_state_dim(r) == 0) {
        return {};
    }
    return values_at(std::get<cora::dynamics::LinearReset>(r).nonlinear_reset().expressions(), z);
}

/// Whether two locations are the same: name, sets, flow of one class, outputs and transitions.
inline bool same_location(const cora::dynamics::Location &a, const cora::dynamics::Location &b) {
    bool same = a.name() == b.name() && a.dim() == b.dim() && a.input_dim() == b.input_dim() &&
                a.flow().index() == b.flow().index() && same_region(a.invariant(), b.invariant()) &&
                a.transitions().size() == b.transitions().size();
    for (int64_t k = 1; same && k <= 3; ++k) {
        const std::vector<double> z = sample_point(k, a.dim(), a.input_dim());
        same = same_numbers(values_at(flow_of(a), z), values_at(flow_of(b), z));
        for (std::size_t t = 0; same && t < a.transitions().size(); ++t) {
            const cora::dynamics::Transition &p = a.transitions()[t], &q = b.transitions()[t];
            same = p.target() == q.target() && p.label() == q.label() &&
                   p.reset().index() == q.reset().index() && same_region(p.guard(), q.guard()) &&
                   same_numbers(reset_values(p.reset(), z), reset_values(q.reset(), z));
        }
    }
    return same;
}

/// Whether two automata have the same locations.
inline bool same_automaton(const cora::dynamics::HybridAutomaton &a,
                           const cora::dynamics::HybridAutomaton &b) {
    return std::equal(a.locations().begin(), a.locations().end(), b.locations().begin(),
                      b.locations().end(), same_location);
}

/// Whether two systems are the same; parallel automata by their locations and the merged flows,
/// which hold the binds and the outputs.
inline bool same_system(const cora::dynamics::SpaceExModel &a,
                        const cora::dynamics::SpaceExModel &b) {
    if (a.system.index() != b.system.index()) {
        return false;
    }
    if (const auto *HA = std::get_if<cora::dynamics::HybridAutomaton>(&a.system)) {
        // the locations, then their outputs
        const auto &HB = std::get<cora::dynamics::HybridAutomaton>(b.system);
        bool same = same_automaton(*HA, HB);
        for (std::size_t l = 0; same && l < HA->locations().size(); ++l) {
            const std::vector<double> z =
                sample_point(1, HA->dim(), HA->locations()[l].input_dim());
            same = same_numbers(output_values(HA->locations()[l], z),
                                output_values(HB.locations()[l], z));
        }
        return same;
    }
    if (const auto *PA = std::get_if<cora::dynamics::ParallelHybridAutomaton>(&a.system)) {
        // the components, then every location product
        const auto &PB = std::get<cora::dynamics::ParallelHybridAutomaton>(b.system);
        bool same = PA->number_of_locations() == PB.number_of_locations() &&
                    std::equal(PA->components().begin(), PA->components().end(),
                               PB.components().begin(), PB.components().end(), same_automaton);
        for (int64_t l = 0; same && l < PA->number_of_locations(); ++l) {
            same = same_location(PA->location_product(PA->location_tuple(l)),
                                 PB.location_product(PB.location_tuple(l)));
        }
        return same;
    }
    // a continuous system with its outputs
    const auto whole = [](const cora::dynamics::SpaceExModel &m) {
        const auto region = [](int64_t n) { return cora::sets::Polytope::inf(n); };
        if (const auto *f = std::get_if<cora::dynamics::NonlinearSys>(&m.system)) {
            return cora::dynamics::Location("", region(f->dim()), {}, *f);
        }
        const auto &sys = std::get<cora::dynamics::LinearSys>(m.system);
        return cora::dynamics::Location("", region(sys.dim()), {}, sys);
    };
    const cora::dynamics::Location p = whole(a), q = whole(b);
    const std::vector<double> z = sample_point(2, p.dim(), p.input_dim());
    return same_location(p, q) && same_numbers(values_at(a.output, z), values_at(b.output, z));
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
