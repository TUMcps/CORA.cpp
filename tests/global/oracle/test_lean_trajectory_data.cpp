// test_lean_trajectory_data - the operations on a trajectory against the oracle
//
// The sampling time, the constant flag and the times from a sampling time of the constructor, and
// points_at, initial_state, data_points (finite differences), uniform_time_step (linear
// interpolation) and concat (NaN padding) against TrajectoryFloat.lean, bit for bit at nearest, on
// the trajectories of test_lean_trajectory; whether an operation raises is compared, not the
// message. CORALean has no theorem about them, so the row is tested, not certified.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"
#include "trajectory_oracle_testing.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::DataPoints;
using cora::dynamics::Trajectory;
namespace oracle = test::oracle;
using namespace test::trajectory;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The operations on one trajectory against the oracle; `parts` are joined after it.
void aux_compare(const std::string &what, const Spec &s, std::optional<double> uniform,
                 const std::vector<Spec> &parts = {}, bool derivatives = true) {
    // 1. the oracle's answer
    Json request = Json::object();
    request.set("op", "global.trajectory")
        .set("dtype", cora::lean::dtype())
        .set("T", aux_spec(s))
        .set("derivatives", derivatives)
        .set("uniform", uniform ? cora::lean::wire_scalar(*uniform) : Json());
    if (!parts.empty()) {
        Json ps = Json::array();
        for (const Spec &p : parts) {
            ps.push(aux_spec(p));
        }
        request.set("parts", ps);
    }
    const Json reply = cora::lean::call(request);
    // 2. the constructor: both raise, or both make the same trajectory
    const std::optional<Trajectory> T =
        aux_try<Trajectory>([&] { return Trajectory(s.u, s.x, s.y, s.t, s.time_step); });
    test::check(T.has_value() == (reply.find("raised") == nullptr), what + ": raises alike");
    if (!T) {
        return;
    }
    aux_check_trajectory(what, *T, reply.at("T"));
    // 3. the points of every time point, and the initial state
    for (const auto &[outputs, key] : {std::pair{false, "pointsAt"}, {true, "outputsAt"}}) {
        const std::optional<Tensor> &a = outputs ? T->y() : T->x();
        for (int64_t k = 0; a && k < a->shape()[2]; ++k) {
            aux_check(what + " " + key + " " + std::to_string(k), T->points_at(k, outputs),
                      reply.at(key)[std::size_t(k)]);
        }
    }
    if (T->x()) {
        aux_check(what + " initial state", T->initial_state(), reply.at("initialState"));
    }
    // 4. the data points
    const std::optional<DataPoints> P =
        aux_try<DataPoints>([&] { return T->data_points(derivatives); });
    const Json &dp = reply.at("dataPoints");
    test::check(P.has_value() == (dp.find("raised") == nullptr),
                what + ": data points raise alike");
    if (P) {
        aux_check(what + " data x", P->x, dp.at("x"));
        aux_check(what + " data x next", P->x_next, dp.at("xNext"));
        if (derivatives) {
            aux_check(what + " data dx", P->dx, dp.at("dx"));
        }
        if (T->u()) {
            aux_check(what + " data u", P->u, dp.at("u"));
        }
    }
    // 5. the uniform time step
    const std::optional<Trajectory> U =
        aux_try<Trajectory>([&] { return T->uniform_time_step(uniform); });
    test::check(U.has_value() == (reply.at("uniform").find("raised") == nullptr),
                what + ": uniform raises alike");
    if (U) {
        aux_check_trajectory(what + " uniform", *U, reply.at("uniform"));
    }
    // 6. the parts joined after it
    if (!parts.empty()) {
        const std::optional<Trajectory> C = aux_try<Trajectory>([&] {
            std::vector<Trajectory> all{*T};
            for (const Spec &p : parts) {
                all.emplace_back(p.u, p.x, p.y, p.t, p.time_step);
            }
            return Trajectory::concat(all);
        });
        test::check(C.has_value() == (reply.at("concat").find("raised") == nullptr),
                    what + ": concat raises alike");
        if (C) {
            aux_check_trajectory(what + " concat", *C, reply.at("concat"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.trajectory", [](oracle::Random &rnd) {
        for (const Case &c : aux_cases(rnd)) {
            aux_compare(c.what, c.s, c.uniform, c.parts, c.derivatives);
        }
    });
    return test::finish("lean trajectory data");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
