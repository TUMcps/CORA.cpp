// test_lean_linear_sys_reach_backward - the outer backward set at the end time is proven
//
// The set of alg::BackwardAe (outer, at the end time, the default) against the formalization: its
// halfspaces bit for bit with directed rounding (linearSys.backReachPoint), over a box that
// nonlinearSys.innerBoxHeld proves. By LinearSys.backReachPointFloat_outer every state from which
// some disturbance reaches the target whatever the input does lies in the set. By
// LinearSys.backReachRowsFloat_empty there is none if the rows (linearSys.backReachRows) have none.
//
// See also: alg::BackwardAe, test_linear_sys_reach_backward.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// ORACLE: contDynamics/@linearSys/reachBackward.m
// CORALean: ContDynamics/LinearSys/Operations/BackReachPointFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/BackReachRowsFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_back_reach_point.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// A number of a request, exactly.
lean::Wire aux_number(double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); }

/// Numbers row by row as a matrix of the given number of rows.
lean::Tensor aux_matrix(const Vec &v, std::size_t rows) {
    return lean::Tensor(Tensor::from_data(v, {int64_t(rows), int64_t(v.size() / rows)}));
}

/// Numbers as a column.
lean::Tensor aux_column(const Vec &v) { return aux_matrix(v, v.size()); }

/// The system, the target and the sets of a request.
std::vector<lean::Operand> aux_request(const BackReachData &d) {
    const std::size_t n = std::size_t(d.A.size(0));
    return {{"A", lean::Tensor(d.A)},
            {"M", lean::Tensor(d.M)},
            {"T", lean::Tensor(d.T)},
            {"timeStep", aux_number(d.time_step)},
            {"steps", int(d.steps)},
            {"C", aux_matrix(d.C, d.d.size())},
            {"d", aux_column(d.d)},
            {"B", aux_matrix(d.U.B, n)},
            {"cu", aux_column(d.U.c)},
            {"Gu", aux_matrix(d.U.G, d.U.c.size())},
            {"E", aux_matrix(d.W.B, n)},
            {"cw", aux_column(d.W.c)},
            {"Gw", aux_matrix(d.W.G, d.W.c.size())}};
}

/// Whether the reply holds the numbers v at the key.
bool aux_same(const lean::Reply &r, const char *key, const Vec &v) {
    return oracle::detail::values(r.get<lean::Tensor>(key)) == v;
}

/// The rows after the steps as the oracle computes them with directed rounding.
void aux_rows(const std::string &name, const BackReachParts &p) {
    const lean::DTypeScope directed("binary64");
    const lean::Reply r = lean::ask("linearSys.backReachRows", aux_request(p.data));
    test::check(aux_same(r, "normal", p.rows.normal), name + ": the normals of the rows");
    test::check(aux_same(r, "spread", p.rows.spread), name + ": the errors of the normals");
    test::check(aux_same(r, "offset", p.rows.offset), name + ": the offsets of the rows");
}

/// The set as the oracle computes it with directed rounding.
void aux_point(const std::string &name, const BackReachParts &p) {
    const lean::DTypeScope directed("binary64");
    std::vector<lean::Operand> request = aux_request(p.data);
    request.push_back({"z", aux_column(p.z)});
    request.push_back({"Y", lean::Interval(p.Y)});
    const lean::Reply r = lean::ask("linearSys.backReachPoint", request);
    test::check(aux_same(r, "normal", p.rows.normal), name + ": the normals");
    test::check(aux_same(r, "offset", p.offset), name + ": the offsets");
}

/// Whether the box of the parts is proved to hold the set, an exact certificate.
bool aux_held(const BackReachParts &p) {
    return lean::ask("nonlinearSys.innerBoxHeld",
                     {{"C", aux_matrix(p.rows.normal, p.offset.size())},
                      {"d", aux_column(p.offset)},
                      {"X", lean::Interval(p.Y)}})
        .get<bool>("held");
}

/// The set of the problem, its proof and the run of reach_backward, whose set it is.
void aux_run(const std::string &name, const LinearSys &sys, const BackwardProblem &problem,
             double dt) {
    // the box of the set proven, as on lean by default
    const LinProgCheckScope checked("on");
    const std::optional<BackReachParts> p = priv_back_reach_parts(sys, problem, dt);
    test::check(p.has_value(), name + ": the set is proven");
    if (!p) {
        return;
    }
    // the directed rounding is the host's: once is enough
    if (oracle::pass() == "lean") {
        aux_rows(name, *p);
        aux_point(name, *p);
        test::check(aux_held(*p), name + ": the box");
    }
    // the set of the run is that polytope
    const ReachSet<Set> R = sys.reach_backward(problem, alg::BackwardAe{.time_step = dt});
    const Polytope::Constraints H = R.time_point[0].as<Polytope>().constraints();
    test::check(H.A.data() == p->rows.normal && H.b.data() == p->offset,
                name + ": the set of reach_backward");
}

/// A double integrator whose input keeps every state out of a small target: the set is empty.
void aux_empty() {
    const LinProgCheckScope checked("on");
    const LinearSys sys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{1.0}, {0.5}}));
    const Polytope target(Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}}),
                          Tensor({0.1, 0.1, 0.1, 0.1}));
    const BackwardProblem problem{.target_set = target,
                                  .input_set = Zonotope(Tensor({0.2}), Tensor({{0.3}})),
                                  .t_final = 0.5};
    const std::optional<BackReachParts> p = priv_back_reach_parts(sys, problem, 0.05);
    test::check(p && p->z.empty(), "no state is forced into the target: proven");
    if (p && oracle::pass() == "lean") {
        aux_rows("no state", *p);
    }
    const ReachSet<Set> R = sys.reach_backward(problem, alg::BackwardAe{.time_step = 0.05});
    test::check(R.time_point[0].as<Polytope>().representsa("emptySet"), "no state: the set");
}

/// An oscillator without and with sets, and a random system with a target that is no box.
void aux_systems(oracle::Random &rnd) {
    const LinearSys osc(Tensor({{-1.0, -4.0}, {4.0, -1.0}}), Tensor({{1.0}, {0.5}}));
    BackwardProblem p{.target_set = Polytope(
                          Tensor({{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}),
                          Tensor({1.0, 1.0, 1.0, 1.0, 1.5})),
                      .t_final = 1.0};
    aux_run("no sets", osc, p, 0.05);
    p.input_set = Zonotope(Tensor({0.2}), Tensor({{0.3}}));
    aux_run("an input", osc, p, 0.05);
    p.disturbance_set = Zonotope(Tensor({0.01, -0.02}), Tensor({{0.05, 0.0}, {0.01, 0.02}}));
    aux_run("an input and a disturbance", osc, p, 0.05);
    // three states
    const LinearSys sys(rnd.matrix(3, 3), rnd.matrix(3, 2));
    aux_run("three states", sys,
            {.target_set = Polytope(rnd.zonotope(3, 4)),
             .input_set = rnd.zonotope(2, 3) * 0.05,
             .disturbance_set = rnd.zonotope(3, 2) * 0.05,
             .t_final = 0.4},
            0.02);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("linearSys.backReachPoint", [](oracle::Random &rnd) {
            aux_systems(rnd);
            aux_empty();
        });
    }
    return test::finish("test_lean_linear_sys_reach_backward");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
