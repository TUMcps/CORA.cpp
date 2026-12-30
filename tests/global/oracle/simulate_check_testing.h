// simulate_check_testing - the requests that check a simulated trajectory
//
// CORA.cpp simulates with Runge-Kutta steps or closed forms. The oracle takes the states, computes
// the reach sets of the start point with CORALean's proven steps and accepts a state only if the
// whole set is within the tolerance of it.
//
// Syntax:
//           Segments segs;
//           segs.add(dt, u, x);              // the state x after dt under the input u
//           segs.add(dt, u, x, restart);     // the same, started at the point restart
//           Json r = trajectory_request(f, n, m, x0, segs);
//
// See also: check_testing.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace test::oracle::check_answer {

/// The tolerance on a state of a simulation.
constexpr double kSimulationTol = 1e-3;
/// The reach steps of a segment, a power of two, so that the step size divides exactly.
constexpr int64_t kSteps = 2;

/// The verdict of a check at binary64, whose outward rounding the reach theorems need: the reach
/// sets are computed by the oracle, not compared with CORA.cpp's numbers.
inline bool sound_verdict(const std::string &op, Json request) {
    request.set("op", op).set("dtype", "binary64");
    return cora::lean::call(request).at("value").boolean;
}

/// The sound check says yes.
inline void holds(const std::string &what, const std::string &op, const Json &request) {
    test::check(sound_verdict(op, request), what + ": " + op + " refuses the answer");
}

/// The sound check says no: the answer of the request is wrong.
inline void refused(const std::string &what, const std::string &op, const Json &request) {
    test::check(!sound_verdict(op, request), what + ": " + op + " accepts a wrong answer");
}

/// A segment of a simulated trajectory: the state x after the time dt under the constant input u;
/// restart: the start of the segment if it does not continue the last one.
struct Segment {
    double dt;
    std::vector<double> u;
    std::vector<double> x;
    std::optional<std::vector<double>> restart;
};

/// The segments of a simulated trajectory.
struct Segments {
    std::vector<Segment> list;

    void add(double dt, const std::vector<double> &u, const std::vector<double> &x,
             const std::optional<std::vector<double>> &restart = std::nullopt) {
        list.push_back({dt, u, x, restart});
    }

    /// The segments on the wire, each of kSteps steps.
    Json json() const {
        Json out = Json::array();
        for (const Segment &segment : list) {
            Json s = Json::object()
                         .set("dt", num(segment.dt / double(kSteps)))
                         .set("u", vec(segment.u))
                         .set("x", vec(segment.x));
            if (segment.restart) {
                s.set("restart", vec(*segment.restart));
            }
            out.push(std::move(s));
        }
        return out;
    }
};

/// The trees of a field on n states and m inputs.
inline Json field_trees(const std::vector<cora::tensor::Expr> &f, int64_t n) {
    Json trees = Json::array();
    for (const cora::tensor::Expr &e : f) {
        trees.push(
            Json::parse(e.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    return trees;
}

/// The request of global.checkTrajectory for x' = f(x, u) from x0.
inline Json trajectory_request(const std::vector<cora::tensor::Expr> &f, int64_t m,
                               const std::vector<double> &x0, const Segments &segs,
                               double tol = kSimulationTol) {
    const auto n = int64_t(x0.size());
    return Json::object()
        .set("n", Json(n))
        .set("m", Json(m))
        .set("f", field_trees(f, n))
        .set("p", Json(int64_t{10}))
        .set("taylorTerms", Json(int64_t{3}))
        .set("zonotopeOrder", Json(int64_t{3}))
        .set("steps", Json(kSteps))
        .set("tol", num(tol))
        .set("x0", vec(x0))
        .set("segments", segs.json());
}

} // namespace test::oracle::check_answer

// ---------------------------------------  END OF CODE  ---------------------------------------- //
