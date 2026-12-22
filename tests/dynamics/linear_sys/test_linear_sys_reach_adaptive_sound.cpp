// test_linear_sys_reach_adaptive_sound - the adaptive sound reach against CORALean's fixtures
//
// priv_reach_adaptive_sound on the lean backend against the expected values of CORALean's
// regression fixtures 12700 to 12707 of LinearSys.reachAdaptiveSoundFloat at nearest (two to ten
// states, with and without a varying input, an output matrix, a Lyapunov weight and skipped cells,
// and one whose finest level exceeds the bound): the same steps, with every step size, budget,
// error and set equal as a number. Then what the fixtures do not hold: a bound that is NaN, too few
// trials, a scale or a step size without an enclosure, and the pass on the grid of the steps, which
// gives the same sets.

// Authors:       ---
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Steps = std::optional<std::vector<AdaptiveSoundStep>>;


// The fixtures ------------------------------------------------------------------------------------

/// A scalar as the fixtures write it, "m*2^e".
double aux_value(const std::string &text) {
    const std::size_t star = text.find("*2^");
    return std::ldexp(std::stod(text.substr(0, star)), std::stoi(text.substr(star + 3)));
}

/// The entries of the matrix `name`, row-major, and its number of columns (0 if absent).
std::vector<double> aux_matrix(const Json &j, const std::string &name, int64_t &cols) {
    std::vector<double> out;
    cols = 0;
    if (const Json *M = j.find(name)) {
        cols = M->at("cols").integer();
        for (const Json &x : M->at("data").items) {
            out.push_back(aux_value(x.text));
        }
    }
    return out;
}

/// The system of a request; no input and the identity as output matrix where it has none.
VerifyZonoSystem aux_system(const Json &req) {
    VerifyZonoSystem S;
    int64_t one = 0;
    const std::vector<double> A = aux_matrix(req, "A", S.n);
    S.A = Tensor::from_data(A, {S.n, S.n});
    S.x0 = aux_matrix(req, "x0", one);
    S.G0 = aux_matrix(req, "G0", S.m);
    S.B = aux_matrix(req, "B", S.k);
    S.uc = aux_matrix(req, "uc", one);
    S.GU = aux_matrix(req, "GU", S.p);
    int64_t n = 0;
    S.C = aux_matrix(req, "C", n);
    S.q = int64_t(S.C.size()) / S.n;
    if (S.C.empty()) {
        S.C = Tensor::eye(S.n).data();
        S.q = S.n;
    }
    return S;
}

/// The options of a request.
AdaptiveSoundOptions aux_options(const Json &req) {
    AdaptiveSoundOptions opt;
    opt.t_final = aux_value(req["tFinal"].text);
    opt.error = aux_value(req["error"].text);
    opt.levels = int(req["levels"].integer());
    opt.max_trials = req["maxTrials"].integer();
    if (const Json *skip = req.find("skip")) {
        for (const Json &s : skip->items) {
            opt.skip.push_back({s[0].integer(), s[1].integer()});
        }
    }
    return opt;
}

/// The Lyapunov weight of a request, if it has one.
void aux_set_weight(VerifyZonotopeStepper &stepper, const Json &req) {
    if (req.find("P")) {
        int64_t n = 0;
        std::vector<double> P = aux_matrix(req, "P", n), L = aux_matrix(req, "L", n);
        stepper.set_weight(std::move(P), std::move(L), aux_value(req["a"].text));
    }
}


// The comparison ----------------------------------------------------------------------------------

/// Counts the values compared, and those that differ.
struct Count {
    int64_t values = 0, wrong = 0;
    void operator()(double mine, const Json &theirs) {
        ++values;
        wrong += mine == aux_value(theirs.text) ? 0 : 1;
    }
    void operator()(const std::vector<double> &mine, const Json &theirs) {
        const std::vector<Json> &data = theirs["data"].items;
        wrong += mine.size() == data.size() ? 0 : 1;
        for (std::size_t i = 0; i < mine.size() && i < data.size(); ++i) {
            (*this)(mine[i], data[i]);
        }
    }
    void operator()(const VerifyZono &mine, const Json &theirs) {
        const std::vector<Json> &G = theirs["G"].items;
        (*this)(mine.c, theirs["c"]);
        (*this)(mine.r, theirs["r"]);
        wrong += mine.G.size() == G.size() ? 0 : 1;
        for (std::size_t g = 0; g < mine.G.size() && g < G.size(); ++g) {
            (*this)(mine.G[g], G[g]);
        }
    }
};

/// The steps against the expected ones.
void aux_compare(const std::string &name, const Steps &mine, const Json &expected, Count &total) {
    check(mine.has_value() == expected["ok"].boolean, name + ": computed by both or neither");
    if (!mine || !expected["ok"].boolean) {
        return;
    }
    const std::vector<Json> &theirs = expected["steps"].items;
    check(mine->size() == theirs.size(), name + ": the same number of steps");
    Count n;
    for (std::size_t j = 0; j < mine->size() && j < theirs.size(); ++j) {
        const AdaptiveSoundStep &a = (*mine)[j];
        const Json &b = theirs[j];
        check(a.start == b["start"].integer() && a.width == b["width"].integer(),
              name + ": the cells of step " + std::to_string(j));
        // the tuning, then the sets where the step is not skipped
        n(a.dt, b["timeStep"]);
        n(a.budget, b["budget"]);
        n(a.error, b["error"]);
        n(a.error_end, b["errorEnd"]);
        check(a.sets.has_value() == !b["timeInterval"].is_null(),
              name + ": sets of step " + std::to_string(j) + " in both or neither");
        if (a.sets && !b["timeInterval"].is_null()) {
            n(a.sets->first, b["timeInterval"]);
            n(a.sets->second, b["timePoint"]);
        }
    }
    check(n.wrong == 0, name + ": " + std::to_string(n.wrong) + " of " + std::to_string(n.values) +
                            " values differ");
    total.values += n.values;
}


// The cases ---------------------------------------------------------------------------------------

/// The pass on the grid of the steps gives their sets, bit for bit.
void aux_pass_agrees(const std::string &name, VerifyZonotopePass &pass, const Steps &steps) {
    std::vector<VerifyGridStep> grid;
    for (const AdaptiveSoundStep &s : *steps) {
        grid.push_back({s.dt, s.sets.has_value(), s.budget});
    }
    const auto again = pass.run({}, grid);
    check(again && again->size() == steps->size(), name + ": the pass has the same steps");
    bool same = again.has_value();
    for (std::size_t j = 0; same && j < steps->size(); ++j) {
        const auto &a = (*steps)[j].sets;
        const auto &b = (*again)[j];
        same = a.has_value() == b.has_value() &&
               (!a || (a->first.c == b->Y.c && a->first.G == b->Y.G && a->first.r == b->Y.r));
    }
    check(same, name + ": the pass has the same sets");
}

/// Every fixture: the steps against the expected ones and the pass on their grid.
void fixtures_agree() {
    const std::filesystem::path file =
        std::filesystem::path(__FILE__).parent_path() / "fixtures" / "reach_adaptive_sound.jsonl";
    std::ifstream in(file);
    std::string line;
    int fixtures = 0;
    Count total;
    while (std::getline(in, line)) {
        const Json j = Json::parse(line);
        const Json &req = j["request"];
        const std::string name = "fixture " + req["id"].text;
        VerifyZonotopePass pass(aux_system(req));
        aux_set_weight(pass, req);
        const Steps steps = priv_reach_adaptive_sound(pass, aux_options(req));
        aux_compare(name, steps, j["expected"], total);
        if (steps) {
            aux_pass_agrees(name, pass, steps);
        }
        ++fixtures;
    }
    check(fixtures == 8 && total.values > 0, "eight fixtures were read from " + file.string());
    std::cout << fixtures << " fixtures, " << total.values << " values equal\n";
}

/// A damped rotation of two states with a varying input.
VerifyZonoSystem aux_rotation() {
    VerifyZonoSystem S;
    S.A = Tensor({{-0.5, 1.0}, {-1.0, -0.5}});
    S.x0 = {1.0, 0.0};
    S.G0 = {0.1, 0.0, 0.0, 0.1};
    S.B = {1.0, 0.5};
    S.uc = {0.1};
    S.GU = {0.05};
    S.C = {1.0, 0.0, 0.0, 1.0};
    S.n = S.m = S.q = 2;
    S.k = S.p = 1;
    return S;
}

/// The runs that end without steps, and the skipped cells.
void refusals_and_skips() {
    VerifyZonotopeStepper stepper(aux_rotation());
    AdaptiveSoundOptions opt{1.0, 0.1, 20, {}, 1000};
    const Steps full = priv_reach_adaptive_sound(stepper, opt);
    check(full.has_value(), "the rotation is computed");
    for (const AdaptiveSoundStep &s : full.value_or(std::vector<AdaptiveSoundStep>())) {
        check(s.error <= 0.1 && s.error_end <= 0.1, "every error is within the bound");
    }

    // a comparison with NaN refuses every trial; a bound of zero too
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), 0.0, -1.0}) {
        AdaptiveSoundOptions o = opt;
        o.error = bad;
        check(!priv_reach_adaptive_sound(stepper, o), "no steps within " + std::to_string(bad));
    }
    // fewer trials than steps, a horizon without a step size
    AdaptiveSoundOptions few = opt;
    few.max_trials = 2;
    check(!priv_reach_adaptive_sound(stepper, few), "the trials ran out");
    AdaptiveSoundOptions none = opt;
    none.t_final = 0.0;
    check(!priv_reach_adaptive_sound(stepper, none), "a step size of zero has no enclosure");

    // an overflow in the data reaches the errors as NaN or infinity and refuses the trial
    VerifyZonoSystem huge = aux_rotation();
    huge.x0 = {std::numeric_limits<double>::max(), 0.0};
    huge.G0[0] = std::numeric_limits<double>::max();
    VerifyZonotopeStepper overflow(huge);
    check(!priv_reach_adaptive_sound(overflow, opt), "an overflow is refused");

    // cells that need no sets: their steps have none
    AdaptiveSoundOptions skip = opt;
    skip.skip = {{0, int64_t(1) << 19}};
    const Steps some = priv_reach_adaptive_sound(stepper, skip);
    check(some.has_value(), "the rotation is computed with skipped cells");
    for (const AdaptiveSoundStep &s : some.value_or(std::vector<AdaptiveSoundStep>())) {
        check(s.sets.has_value() == (s.start + s.width > (int64_t(1) << 19)),
              "sets exactly outside the skipped cells");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope lean("lean");
    fixtures_agree();
    refusals_and_skips();
    return test::finish("linear_sys reach_adaptive_sound");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
