// test_lean_trajectory - the constructor and from_points of a trajectory against the oracle
//
// The constructor (the arrays and given time points kept, the counts, whether it raises) and
// from_points against trajectoryMakeFloat and trajectoryFromPointsFloat of global.trajectory, bit
// for bit at nearest: CORALean proves that an accepted trajectory keeps the arrays and time points,
// nonnegative and nondecreasing, and that from_points moves entries only. What is rounded or
// compared with a tolerance (the sampling time, the constant flag, times from a sampling time) is
// compared by test_lean_trajectory_data. The trajectories are its trajectories.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: coracpp/global/trajectory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"
#include "trajectory_oracle_testing.h"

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
        aux_check_arrays(what, *T, reply.at("T"));
        // given times are kept; times from a sampling time are rounded (test_lean_trajectory_data)
        if (!s.t.empty()) {
            aux_check_times(what + " t", T->t(), reply.at("T").at("t"));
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
