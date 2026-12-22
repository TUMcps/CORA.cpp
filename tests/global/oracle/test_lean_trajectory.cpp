// test_lean_trajectory - the constructor and from_points of a trajectory against the oracle
//
// The constructor (the arrays kept, the time points, the sampling time, the constant steps, the
// counts and its checks) and from_points against trajectoryMakeFloat and
// trajectoryFromPointsFloat of global.trajectory, bit for bit at nearest: CORALean proves that an
// accepted trajectory keeps the arrays and nonnegative nondecreasing time points and that
// from_points moves entries only. The same seeded trajectories as test_lean_trajectory_data:
// inputs of K and K - 1 points, outputs, nearly uniform, uneven and late-starting time points.
// Raising: a sampling time off the mean step, decreasing times, two initial states; whether it
// raises is compared, not the message.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: coracpp/global/trajectory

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
#include <optional>
#include <string>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::Trajectory;
namespace oracle = test::oracle;
using namespace test::trajectory;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The constructor against the oracle's: both raise, or both make the same trajectory.
void aux_compare(const std::string &what, const Spec &s) {
    Json request = Json::object();
    request.set("op", "global.trajectory").set("dtype", cora::lean::dtype()).set("T", aux_spec(s));
    const Json reply = cora::lean::call(request);
    const std::optional<Trajectory> T =
        aux_try<Trajectory>([&] { return Trajectory(s.u, s.x, s.y, s.t, s.time_step); });
    test::check(T.has_value() == (reply.find("raised") == nullptr), what + ": raises alike");
    if (T) {
        aux_check_trajectory(what, *T, reply.at("T"));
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
            aux_compare(c.what, c.s);
        }
    });
    // from_points: the points of every time point as states
    oracle::run("global.trajectory", [](oracle::Random &rnd) {
        const std::vector<Tensor> points{rnd.matrix(3, 2), rnd.matrix(3, 2), rnd.matrix(3, 2)};
        Json request = Json::object();
        Json ps = Json::array();
        for (const Tensor &P : points) {
            ps.push(aux_wire(P));
        }
        request.set("op", "global.trajectory")
            .set("dtype", cora::lean::dtype())
            .set("T",
                 aux_spec(Spec{std::nullopt, aux_states(rnd, 1, 1, 2, 1), std::nullopt, {}, 0.1}))
            .set("points", ps);
        const Json reply = cora::lean::call(request);
        aux_check("from points", *Trajectory::from_points(points, {}, 0.1).x(),
                  reply.at("fromPoints"));
    });
    return test::finish("lean trajectory");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
