// test_lean_linear_sys_krylov_steps - the steps of alg::Krylov against the CORALean oracle
//
// The oracle's linearSys.reachKrylov (LinearSys.reachKrylovFloat, krylov.cpp's order at nearest)
// against reach with alg::Krylov on the lean backend, bit for bit: every set at the end of a step
// and over it, and the input set and its center through B. Inputs are what krylov.cpp takes from
// the other Krylov files, recorded by priv_trace_krylov: per vector of R0 its windows (V, H, |v|,
// the correction matrix F, error, steps), the subspaces of the input solution RV (V, H, |v|, bound)
// and RV, the constant input (C V, H, its state rows V, G(H), bound). The oracle forms the rest:
// the zero vectors, the lifts |v| C V, the lengths of the rows of C and the error boxes, C R0,
// C RV, the steps and the curvature of the constant input (#605). The matrix exponentials are
// inputs too: the lean backend has none, so priv_krylov_set_expm takes eigen's for both. Stable,
// oscillating and rotating systems with and without inputs, an output matrix, a zero generator of
// R0, and twenty states whose windows restart.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_krylov.m
// ORACLE: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// ORACLE: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// ORACLE: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor, an interval or a zonotope on the wire.
Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }
Json aux_wire(const Interval &I) { return cora::lean::Wire(cora::lean::Interval(I)).json; }
Json aux_wire(const Zonotope &Z) { return cora::lean::Wire(cora::lean::Zonotope(Z)).json; }

/// A scalar on the wire.
Json aux_scalar(double x) { return Json(cora::lean::Tensor::encode(x)); }

/// A subspace {V, H, norm} on the wire.
Json aux_basis(const Tensor &V, const Tensor &H, double norm) {
    return Json::object().set("V", aux_wire(V)).set("H", aux_wire(H)).set("norm", aux_scalar(norm));
}

/// The request of the steps: what the other Krylov files computed (the trace), the exponentials,
/// the output map, R0, the input set and B (none: no input), the step size, the order, the steps.
Json aux_request(const KrylovTrace &tr, Json expm, const Tensor &C, const Zonotope &R0,
                 const std::optional<Zonotope> &U, const Tensor &B, double dt, int order,
                 int steps) {
    // the windows of the vectors of R0
    Json vectors = Json::array();
    for (const auto &v : tr.vectors) {
        if (!v) {
            vectors.push(Json());
            continue;
        }
        Json windows = Json::array();
        for (const KrylovTrace::Window &w : *v) {
            windows.push(aux_basis(w.V, w.H, w.norm)
                             .set("F", aux_wire(w.F))
                             .set("error", aux_scalar(w.error))
                             .set("steps", w.steps));
        }
        vectors.push(std::move(windows));
    }
    // the subspaces of the input solution, the constant input and the times
    Json spaces = Json::array();
    for (const auto &s : tr.input_spaces) {
        spaces.push(s ? aux_basis(s->V, s->H, s->norm).set("bound", aux_scalar(s->bound)) : Json());
    }
    // the constant input in its subspace
    const KrylovConstantInput &u = *tr.constant;
    Json constant = aux_basis(u.V_state, u.H, 0.0)
                        .set("proj", aux_wire(u.proj))
                        .set("G", aux_wire(u.G))
                        .set("bound", aux_scalar(u.bound))
                        .set("active", u.active);
    // the times at the end of the steps, and the request
    std::vector<double> times;
    for (int k = 1; k <= steps; ++k) {
        times.push_back(double(k) * dt);
    }
    Json request = Json::object()
                       .set("op", "linearSys.reachKrylov")
                       .set("dtype", cora::lean::dtype())
                       .set("timeStep", aux_scalar(dt))
                       .set("zonotopeOrder", int64_t(order))
                       .set("C", aux_wire(C))
                       .set("R0", aux_wire(R0))
                       .set("RV", aux_wire(*tr.RV))
                       .set("vectors", std::move(vectors))
                       .set("inputSpaces", std::move(spaces))
                       .set("constant", std::move(constant))
                       .set("times", aux_wire(Tensor::from_data(times, {int64_t(times.size())})))
                       .set("expm", std::move(expm));
    // the input split through B, which the oracle forms too
    if (U) {
        request.set("U", aux_wire(*U)).set("B", aux_wire(B));
    }
    return request;
}

/// reach with alg::Krylov of sys from R0 with the input set U against the oracle's steps.
void aux_compare(const std::string &what, const LinearSys &sys, const Zonotope &R0,
                 const std::optional<Zonotope> &U, double dt, int steps, double tol = 1e-8) {
    // the exponentials on eigen, recorded with their matrices
    Json expm = Json::array();
    priv_krylov_set_expm([&](const Tensor &M) {
        const std::vector<double> data = M.data();
        std::vector<double> e;
        {
            const BackendScope eigen("eigen");
            e = Tensor::from_data(data, M.shape()).expm().data();
        }
        const Tensor E = Tensor::from_data(e, M.shape());
        expm.push(Json::object().set("M", aux_wire(M)).set("E", aux_wire(E)));
        return E;
    });
    // CORA.cpp's run, its setup traced
    KrylovTrace trace;
    priv_trace_krylov(&trace);
    const alg::Krylov alg{.time_step = dt, .krylov_error = tol, .krylov_step = 5};
    const auto R = sys.reach({.initial_set = R0, .input_set = U, .t_final = steps * dt}, alg);
    priv_trace_krylov(nullptr);
    priv_krylov_set_expm({});
    // the oracle's steps from the trace
    const Tensor C = sys.C() ? *sys.C() : R0.center().eye_like(sys.dim());
    const Json reply = cora::lean::call(
        aux_request(trace, std::move(expm), C, R0, U, *sys.B(), dt, alg.zonotope_order, steps));
    const Json &out = reply.at("steps");
    const std::string dtype = cora::lean::dtype();
    // the input split through B, as the input solution and the constant input take it
    if (U) {
        test::check(oracle::agree(what + ": B U", *trace.V,
                                  cora::lean::Zonotope::from_json(dtype, reply.at("V"))),
                    what + ": the input set through B");
        const auto n = int64_t(trace.u_trans.size());
        test::check(oracle::agree(what + ": B c", Tensor::from_data(trace.u_trans, {n, 1}),
                                  cora::lean::Tensor::from_json(dtype, reply.at("uTrans"))),
                    what + ": its center through B");
    }
    test::check(out.size() == R.time_interval.size() && out.size() + 1 == R.time_point.size(),
                what + ": as many steps");
    for (std::size_t k = 0; k < out.size() && k < R.time_interval.size(); ++k) {
        const std::string tag = what + ", step " + std::to_string(k + 1);
        test::check(oracle::agree(tag + ": the set at its end", R.time_point[k + 1],
                                  cora::lean::Zonotope::from_json(dtype, out[k].at("timePoint"))),
                    tag + ": the set at its end");
        test::check(
            oracle::agree(tag + ": the set over it", R.time_interval[k],
                          cora::lean::Zonotope::from_json(dtype, out[k].at("timeInterval"))),
            tag + ": the set over it");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSys.reachKrylov", [](oracle::Random &rnd) {
        // the lean backend only: the exponentials are inputs there
        if (oracle::pass() != "lean") {
            return;
        }
        // a stable system of four states, no input
        const Tensor A4 = Tensor::from_data(
            {-1.0, 2.0, 0.0, 0.0, -2.0, -1.0, 0.5, 0.0, 0.0, 0.0, -0.5, 1.0, 0.0, 0.3, -1.0, -0.5},
            {4, 4});
        const Zonotope R4(
            Tensor::from_data({1.0, 0.5, -0.5, 0.25}, {4}),
            Tensor::from_data({0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.02, 0.0},
                              {3, 4}));
        aux_compare("stable", LinearSys(A4, Tensor::zeros({4, 1})), R4, std::nullopt, 0.05, 6);
        // with an input set off the origin and an output matrix
        const Tensor B4 = Tensor::from_data({1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5}, {4, 2});
        const Tensor C4 = Tensor::from_data({1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0}, {2, 4});
        const Zonotope U2(Tensor::from_data({0.2, -0.1}, {2}),
                          Tensor::from_data({0.05, 0.0, 0.0, 0.02}, {2, 2}));
        aux_compare("inputs, outputs", LinearSys(A4, B4, C4), R4, U2, 0.05, 6);
        // a fast rotation driven by a constant input: windows that restart
        const Tensor A2 = Tensor::from_data({-0.1, 8.0, -8.0, -0.1}, {2, 2});
        const Zonotope R2(Tensor::from_data({1.0, 0.0}, {2}),
                          Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {2, 2}));
        const Zonotope U1(Tensor::from_data({1.0}, {1}), Tensor::zeros({0, 1}));
        aux_compare("rotation", LinearSys(A2, Tensor::from_data({0.0, 1.0}, {2, 1})), R2, U1, 0.1,
                    8);
        // twenty random stable states at a tight tolerance: windows that restart
        const Tensor A20 = rnd.matrix(20, 20) * 0.5 - Tensor::eye(20) * 2.0;
        std::vector<double> c20(20, 0.1), G20(40, 0.0);
        G20[0] = 0.01;
        G20[27] = 0.02;
        const Zonotope R20(Tensor::from_data(c20, {20}), Tensor::from_data(G20, {2, 20}));
        aux_compare("windows", LinearSys(A20, Tensor::zeros({20, 1})), R20, std::nullopt, 0.1, 80,
                    1e-10);
    });
    return test::finish("alg::Krylov's steps against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
