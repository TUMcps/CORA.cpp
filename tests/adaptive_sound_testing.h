// adaptive_sound_testing - CORALean's fixtures of the sound reaches for the tests
//
// The requests 12700 to 12707, 14404 to 14406, 14003, 14004, 14033 and 14034 of
// LinearSys.reachAdaptiveSoundFloat and 12720 to 12727, 14400 to 14403, 14000 to 14002 and 14030 to
// 14032 of LinearSys.reachStandardSoundFloat at nearest and their expected values, one JSON object
// {request, expected} per line of reach_adaptive_sound.jsonl and reach_standard_sound.jsonl in
// dynamics/linear_sys/fixtures; and the output sets of the standard sound reach.
//
// Syntax:
//           for (const test::AdaptiveCase &c : test::adaptive_fixtures()) { ... }
//           auto sets = test::standard_outputs(standard_case);
//
// See also: testing.h, priv_reach_adaptive_sound, priv_reach_standard_sound

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_batch_step.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace test {

/// A run of the adaptive sound reach: the system, the weight (P empty without one), the options and
/// CORALean's reply, if it is a fixture.
struct AdaptiveCase {
    std::string name;
    cora::dynamics::VerifyZonoSystem system;
    cora::dynamics::LyapunovWeight weight;
    cora::dynamics::AdaptiveSoundOptions options;
    cora::Json expected;
    bool speed = false; ///< the curvature from the speed A x + u
};

/// A scalar as the fixtures write it, "m*2^e".
inline double wire_value(const std::string &text) {
    const std::size_t star = text.find("*2^");
    return std::ldexp(std::stod(text.substr(0, star)), std::stoi(text.substr(star + 3)));
}

/// Counts the values compared, and those that differ.
struct ValueCount {
    int64_t values = 0, wrong = 0;
    void operator()(double mine, const cora::Json &theirs) {
        ++values;
        const double value = wire_value(theirs.text);
        wrong += mine == value || (std::isnan(mine) && std::isnan(value)) ? 0 : 1;
    }
    void operator()(const std::vector<double> &mine, const cora::Json &theirs) {
        const std::vector<cora::Json> &data = theirs["data"].items;
        wrong += mine.size() == data.size() ? 0 : 1;
        for (std::size_t i = 0; i < mine.size() && i < data.size(); ++i) {
            (*this)(mine[i], data[i]);
        }
    }
    void operator()(const cora::dynamics::VerifyZono &mine, const cora::Json &theirs) {
        const std::vector<cora::Json> &G = theirs["G"].items;
        (*this)(mine.c, theirs["c"]);
        (*this)(mine.r, theirs["r"]);
        wrong += mine.G.size() == G.size() ? 0 : 1;
        for (std::size_t g = 0; g < mine.G.size() && g < G.size(); ++g) {
            (*this)(mine.G[g], G[g]);
        }
    }
};

/// The entries of the matrix `name`, row-major, and its number of columns (0 if absent).
inline std::vector<double> wire_matrix(const cora::Json &j, const std::string &name,
                                       int64_t &cols) {
    std::vector<double> out;
    cols = 0;
    if (const cora::Json *M = j.find(name)) {
        cols = M->at("cols").integer();
        for (const cora::Json &x : M->at("data").items) {
            out.push_back(wire_value(x.text));
        }
    }
    return out;
}

/// The system of a request; no input and the identity as output matrix where it has none.
inline cora::dynamics::VerifyZonoSystem wire_system(const cora::Json &req) {
    cora::dynamics::VerifyZonoSystem S;
    int64_t one = 0;
    const std::vector<double> A = wire_matrix(req, "A", S.n);
    S.A = cora::Tensor::from_data(A, {S.n, S.n});
    S.x0 = wire_matrix(req, "x0", one);
    S.G0 = wire_matrix(req, "G0", S.m);
    S.B = wire_matrix(req, "B", S.k);
    S.uc = wire_matrix(req, "uc", one);
    S.GU = wire_matrix(req, "GU", S.p);
    int64_t n = 0;
    S.C = wire_matrix(req, "C", n);
    S.q = int64_t(S.C.size()) / S.n;
    if (S.C.empty()) {
        S.C = cora::Tensor::eye(S.n).data();
        S.q = S.n;
    }
    return S;
}

/// The options of a request.
inline cora::dynamics::AdaptiveSoundOptions wire_options(const cora::Json &req) {
    cora::dynamics::AdaptiveSoundOptions opt;
    opt.t_final = wire_value(req["tFinal"].text);
    opt.error = wire_value(req["error"].text);
    opt.levels = int(req["levels"].integer());
    opt.max_trials = req["maxTrials"].integer();
    if (const cora::Json *skip = req.find("skip")) {
        for (const cora::Json &s : skip->items) {
            opt.skip.push_back({s[0].integer(), s[1].integer()});
        }
    }
    return opt;
}

/// The Lyapunov weight of a request, P empty if it has none.
inline cora::dynamics::LyapunovWeight wire_weight(const cora::Json &req) {
    cora::dynamics::LyapunovWeight w;
    if (req.find("P")) {
        int64_t n = 0;
        w.P = wire_matrix(req, "P", n);
        w.L = wire_matrix(req, "L", n);
        w.a = wire_value(req["a"].text);
        if (const cora::Json *growth = req.find("growth")) {
            w.growth = wire_value(growth->text);
        }
    }
    return w;
}

/// Whether a request asks for the curvature from the speed (absent: matrix).
inline bool wire_speed(const cora::Json &req) {
    const cora::Json *curvature = req.find("curvature");
    return curvature != nullptr && curvature->text == "speed";
}

/// The option of the steps for the curvature from the speed or not.
inline cora::dynamics::alg::Curvature curvature(bool speed) {
    return speed ? cora::dynamics::alg::Curvature::speed : cora::dynamics::alg::Curvature::matrix;
}

/// The lines {request, expected} of the fixture file `name`.
inline std::vector<cora::Json> wire_fixtures(const std::string &name) {
    const std::filesystem::path folder = std::filesystem::path(__FILE__).parent_path();
    std::ifstream in(folder / "dynamics/linear_sys/fixtures" / name);
    std::vector<cora::Json> out;
    for (std::string line; std::getline(in, line);) {
        out.push_back(cora::Json::parse(line));
    }
    return out;
}

/// The fixtures of the adaptive reach, in their order.
inline std::vector<AdaptiveCase> adaptive_fixtures() {
    std::vector<AdaptiveCase> out;
    for (const cora::Json &j : wire_fixtures("reach_adaptive_sound.jsonl")) {
        const cora::Json &req = j["request"];
        out.push_back({"fixture " + req["id"].text, wire_system(req), wire_weight(req),
                       wire_options(req), j["expected"], wire_speed(req)});
    }
    return out;
}

/// The stepper of a case, with its weight.
inline cora::dynamics::VerifyZonotopePass adaptive_pass(const AdaptiveCase &c) {
    cora::dynamics::VerifyZonotopePass pass(c.system, curvature(c.speed));
    if (!c.weight.P.empty()) {
        pass.set_weight(c.weight);
    }
    return pass;
}


// The standard reach ------------------------------------------------------------------------------

/// A run of the standard sound reach: the system, the weight (P empty without one), the step size,
/// the number of steps and the order.
struct StandardCase {
    std::string name;
    cora::dynamics::VerifyZonoSystem system;
    cora::dynamics::LyapunovWeight weight;
    double time_step = 0;
    int64_t steps = 0;
    int order = 0;
    bool speed = false; ///< the curvature from the speed A x + u
};

/// The system of a case for the steps of alg::Standard, on the current backend: B u is the input
/// of the state space.
inline cora::dynamics::BatchStepSystem standard_system(const cora::dynamics::VerifyZonoSystem &S) {
    auto rows = [](const std::vector<double> &M, int64_t n, int64_t cols) {
        return cora::Tensor::from_data(M, {n, cols}).matrix_transpose();
    };
    cora::dynamics::BatchStepSystem out{cora::Tensor::from_data(S.A.data(), {S.n, S.n}),
                                        cora::Tensor::from_data(S.x0, {S.n}), rows(S.G0, S.n, S.m),
                                        cora::Tensor::zeros({S.n}), cora::Tensor::zeros({0, S.n})};
    if (S.k > 0) {
        const cora::Tensor BT = rows(S.B, S.n, S.k);
        out.u0 = cora::Tensor::from_data(S.uc, {1, S.k}).matmul(BT).squeeze(0);
        out.M = rows(S.GU, S.k, S.p).matmul(BT);
    }
    return out;
}

/// A zonotope whose last n generators are its box, on the host.
inline cora::dynamics::VerifyZono boxed(const cora::sets::Zonotope &Z) {
    cora::dynamics::VerifyZono out;
    out.c = Z.center().data();
    const std::vector<double> G = Z.generators().data();
    const std::size_t n = out.c.size(), g = G.size() / n - n;
    for (std::size_t j = 0; j < g; ++j) {
        out.G.emplace_back(G.begin() + std::ptrdiff_t(j * n),
                           G.begin() + std::ptrdiff_t((j + 1) * n));
    }
    for (std::size_t i = 0; i < n; ++i) {
        out.r.push_back(G[(g + i) * n + i]);
    }
    return out;
}

/// The output sets over the steps and at their ends, the images of the sets of alg::Standard under
/// C; none if a step has no enclosure.
inline std::optional<std::vector<cora::dynamics::StandardSoundSets>>
standard_outputs(const StandardCase &c) {
    if (!(c.time_step > 0)) {
        return std::nullopt;
    }
    cora::dynamics::BatchStepper steps(
        standard_system(c.system), c.time_step, curvature(c.speed),
        cora::dynamics::priv_standard_sound_count(c.order, c.system.n));
    if (cora::dynamics::priv_batch_any(steps.failed())) {
        return std::nullopt;
    }
    steps.set_weights({c.weight});
    if (c.steps > 0 && cora::dynamics::priv_batch_any(steps.failed())) {
        return std::nullopt;
    }
    // the steps, each set mapped to the outputs
    const cora::dynamics::VerifyZonotopeStepper outputs(c.system);
    std::vector<cora::dynamics::StandardSoundSets> out;
    for (int64_t k = 0; k < c.steps; ++k) {
        const cora::dynamics::BatchStepSets sets = steps.next();
        out.push_back({outputs.output(boxed(sets.interval)), outputs.output(boxed(sets.point))});
    }
    return out;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
