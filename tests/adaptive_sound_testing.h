// adaptive_sound_testing - CORALean's fixtures of the adaptive sound reach for the tests
//
// The requests 12700 to 12707 of LinearSys.reachAdaptiveSoundFloat at nearest and their expected
// values, one JSON object {request, expected} per line of
// dynamics/linear_sys/fixtures/reach_adaptive_sound.jsonl.
//
// Syntax:
//           for (const test::AdaptiveCase &c : test::adaptive_fixtures()) { ... }
//
// See also: testing.h, priv_reach_adaptive_sound

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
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
};

/// A scalar as the fixtures write it, "m*2^e".
inline double wire_value(const std::string &text) {
    const std::size_t star = text.find("*2^");
    return std::ldexp(std::stod(text.substr(0, star)), std::stoi(text.substr(star + 3)));
}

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
    }
    return w;
}

/// The fixtures, in their order.
inline std::vector<AdaptiveCase> adaptive_fixtures() {
    const std::filesystem::path folder = std::filesystem::path(__FILE__).parent_path();
    std::ifstream in(folder / "dynamics/linear_sys/fixtures/reach_adaptive_sound.jsonl");
    std::vector<AdaptiveCase> out;
    for (std::string line; std::getline(in, line);) {
        const cora::Json j = cora::Json::parse(line);
        const cora::Json &req = j["request"];
        out.push_back({"fixture " + req["id"].text, wire_system(req), wire_weight(req),
                       wire_options(req), j["expected"]});
    }
    return out;
}

/// The stepper of a case, with its weight.
inline cora::dynamics::VerifyZonotopePass adaptive_pass(const AdaptiveCase &c) {
    cora::dynamics::VerifyZonotopePass pass(c.system);
    if (!c.weight.P.empty()) {
        pass.set_weight(c.weight.P, c.weight.L, c.weight.a);
    }
    return pass;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
