// test_lean_trajectory_error - LinearSys::trajectory_error agrees with the formalization
//
// The error set, c_tilde and d_tilde against the oracle's trajectoryError
// (LinearSys.trajectoryErrorFloat): an outer enclosure of the error of the constant flow, and of
// its coefficient and offset along the normal, by LinearSys.trajectoryErrorFloat_outer.
//
// See also: LinearSys::trajectory_error, test_linear_sys_trajectory_error.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/trajectoryError.m
// CORALean: HybridDynamics/Operations/TrajectoryErrorFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The time interval, the expansion point and the order.
struct Times {
    double t_min, t_max, t_c;
    int order;
};

/// A number of a request, exactly.
lean::Wire aux_number(double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); }

/// A vector (n) as the oracle takes it.
lean::Tensor aux_vec(const Tensor &v) { return lean::Tensor(v.expand_dims(-1)); }

/// The zonotope with every -0 of its generators as 0: a time interval of one point scales by 0.
Zonotope aux_zeros(const Zonotope &Z) {
    return {Z.center(),
            oracle::without_negative_zero(Z.generators().data()).reshape(Z.generators().shape())};
}

/// A random system of n states with the flows f (one or two).
void aux_case(oracle::Random &rnd, int64_t n, const Times &t, int flows) {
    const std::string name = "n = " + std::to_string(n) + ", order " + std::to_string(t.order) +
                             ", " + std::to_string(flows) +
                             " flows, t_c = " + std::to_string(t.t_c);
    const Tensor A = rnd.matrix(n, n), u = rnd.vector(n).squeeze(-1),
                 normal = rnd.vector(n).squeeze(-1);
    const Zonotope R = rnd.zonotope(n, n + 1);
    std::vector<Tensor> f{rnd.vector(n).squeeze(-1)};
    if (flows == 2) {
        f.push_back(rnd.vector(n).squeeze(-1));
    }
    // the error of CORA.cpp and of the oracle
    const TrajectoryError mine =
        LinearSys(A).trajectory_error(f, u, R, t.t_min, t.t_max, t.t_c, t.order, normal);
    const lean::Reply r = lean::ask("linearSys.trajectoryError", {{"A", lean::Tensor(A)},
                                                                  {"f1", aux_vec(f[0])},
                                                                  {"f2", aux_vec(f.back())},
                                                                  {"u", aux_vec(u)},
                                                                  {"R", lean::Zonotope(R)},
                                                                  {"tMin", aux_number(t.t_min)},
                                                                  {"tMax", aux_number(t.t_max)},
                                                                  {"tCenter", aux_number(t.t_c)},
                                                                  {"order", t.order},
                                                                  {"normal", aux_vec(normal)}});
    oracle::check(name + ": error", aux_zeros(mine.error), r.get<lean::Zonotope>("error"));
    oracle::check(name + ": c_tilde", mine.c_tilde, r.get<lean::Interval>("coefficient"));
    oracle::check(name + ": d_tilde", mine.d_tilde, r.get<lean::Interval>("offset"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSys.trajectoryError", [](oracle::Random &rnd) {
        aux_case(rnd, 1, {0.0, 0.25, 0.125, 4}, 1);
        aux_case(rnd, 2, {0.1, 0.3, 0.2, 6}, 2);
        aux_case(rnd, 3, {0.2, 0.2, 0.2, 3}, 1);
        aux_case(rnd, 3, {0.1, 0.4, -0.3, 5}, 2);
        aux_case(rnd, 5, {0.05, 0.1, 0.4, 1}, 1);
    });
    return test::finish("lean trajectory_error");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
