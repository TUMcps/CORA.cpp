// test_lean_nonlin_das_sys_lin_error - the linearization error of a DAE step against CORALean
//
// The oracle's nonlinDASys.linError (NonlinDASys.linErrorFloat, priv_dae_lin_error.cpp's order at
// nearest) against priv_dae_lin_error on the lean backend, bit for bit: the error set, its bound
// and those of the errors of f and g, the algebraic variables, and the boxes the second
// derivatives are asked for. Inputs are the linearization (x*, y*, u*, g*, D, E, F^-1, C F^-1),
// the set R, the assumed error V_y of g, the centered input set U0, the decomposition, the orders,
// and what hessian_enclosure returned (recorded by priv_trace_dae_hessians): the system's symbolic
// derivatives are another file's. The oracle forms the rest: the boxes joined with the point, the
// set of (x, y, u) and its reduction, the midpoints and radii of the derivatives, the quadratic
// map, the parts of f and g combined by C F^-1 (per subsystem with a decomposition), and the
// algebraic variables. Systems with and without inputs, a linear one (no second derivatives), a
// coupled one with and without its decomposition, one whose sets are reduced, and one whose set
// lies off the point with an assumed error off the origin.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt.m
// ORACLE: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt_comp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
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
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// A tensor or a zonotope on the wire.
Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }
Json aux_wire(const Zonotope &Z) { return cora::lean::Wire(cora::lean::Zonotope(Z)).json; }

/// A range {lo, hi} on the wire.
Json aux_range(const Range &r) {
    return Json::object().set("lo", aux_wire(r.lo)).set("hi", aux_wire(r.hi));
}

/// The second derivatives on the wire: per entry none (zero) or its range of scalars.
Json aux_hessians(const Hessians &H) {
    Json out = Json::array();
    for (const auto &h : H) {
        out.push(h ? Json::array()
                         .push(Json(cora::lean::Tensor::encode(h->lo.data()[0])))
                         .push(Json(cora::lean::Tensor::encode(h->hi.data()[0])))
                   : Json());
    }
    return out;
}

/// The request: the linearization, the sets, the decomposition and the recorded derivatives.
Json aux_request(const DaeLinearized &lin, const Zonotope &R, const Zonotope &V_y,
                 const std::optional<Zonotope> &U0, const DaeDecomposition *dec,
                 const alg::DaeLinearization &alg, const std::vector<DaeHessianCall> &calls) {
    // the derivatives at the boxes CORA.cpp asked for
    Json hessians = Json::array();
    for (const DaeHessianCall &c : calls) {
        hessians.push(Json::object()
                          .set("x", aux_range(c.x))
                          .set("y", aux_range(c.y))
                          .set("u", aux_range(c.u))
                          .set("f", aux_hessians(c.f))
                          .set("g", aux_hessians(c.g)));
    }
    // the linearization as columns
    Json request = Json::object()
                       .set("op", "nonlinDASys.linError")
                       .set("dtype", cora::lean::dtype())
                       .set("xStar", aux_wire(lin.x_star.expand_dims(-1)))
                       .set("yStar", aux_wire(lin.y_star.expand_dims(-1)))
                       .set("uStar", aux_wire(lin.u_star.expand_dims(-1)))
                       .set("gStar", aux_wire(lin.g_star.expand_dims(-1)))
                       .set("D", aux_wire(lin.D))
                       .set("E", aux_wire(lin.E))
                       .set("Finv", aux_wire(lin.F_inv))
                       .set("CFinv", aux_wire(lin.CF_inv))
                       .set("R", aux_wire(R))
                       .set("Vy", aux_wire(V_y))
                       .set("errorOrder", int64_t(alg.error_order))
                       .set("zonotopeOrder", int64_t(alg.zonotope_order))
                       .set("hessians", std::move(hessians));
    if (U0) {
        request.set("U0", aux_wire(*U0));
    }
    // the subsystems: their selection matrices
    if (dec) {
        Json subs = Json::array();
        for (const DaeSubsystem &s : dec->subsystems) {
            subs.push(Json::object()
                          .set("X", aux_wire(s.X))
                          .set("Y", aux_wire(s.Y))
                          .set("Uv", aux_wire(s.Uv))
                          .set("Uy", aux_wire(s.Uy))
                          .set("Uu", aux_wire(s.Uu)));
        }
        request.set("decomposition", Json::object()
                                         .set("vGen", aux_wire(dec->v_gen.expand_dims(-1)))
                                         .set("subsystems", std::move(subs)));
    }
    return request;
}

/// priv_dae_lin_error of sys linearized at (x0, y0) with the input set U against the oracle.
void aux_compare(const std::string &what, const NonlinDASys &sys, const Tensor &x0,
                 const Tensor &y0, const std::optional<Zonotope> &U, const Zonotope &R,
                 const Zonotope &V_y, const DaeDecomposition *dec,
                 const alg::DaeLinearization &alg) {
    // the linearization and the centered inputs, as priv_dae_lin_reach forms them
    const int64_t m = sys.input_dim();
    const DaeLinearized lin = sys.linearize(x0, y0, U, x0.zeros_like({m}), alg.time_step);
    const std::optional<Zonotope> U0 =
        m == 0 ? std::nullopt
               : std::optional<Zonotope>(U ? *U - U->center()
                                           : Zonotope(x0.zeros_like({m}), x0.zeros_like({0, m})));
    // CORA.cpp's error, its derivatives recorded
    std::vector<DaeHessianCall> calls;
    priv_trace_dae_hessians(&calls);
    const DaeError err = priv_dae_lin_error(sys, lin, R, V_y, U0, dec, alg);
    priv_trace_dae_hessians(nullptr);
    // the oracle's error from the same inputs
    const Json reply = cora::lean::call(aux_request(lin, R, V_y, U0, dec, alg, calls));
    const std::string dtype = cora::lean::dtype();
    const auto tensor = [&](const char *key) {
        return cora::lean::Tensor::from_json(dtype, reply.at(key));
    };
    // the boxes the derivatives were asked for
    const Json &boxes = reply.at("boxes");
    test::check(boxes.size() == calls.size(), what + ": as many boxes");
    for (std::size_t i = 0; i < calls.size() && i < boxes.size(); ++i) {
        const std::string tag = what + ", box " + std::to_string(i);
        for (const auto &[key, r] : {std::pair<const char *, const Range *>{"x", &calls[i].x},
                                     {"y", &calls[i].y},
                                     {"u", &calls[i].u}}) {
            const Json &b = boxes[i].at(key);
            test::check(oracle::agree(tag + " " + key + ".lo", r->lo,
                                      cora::lean::Tensor::from_json(dtype, b.at("lo"))) &&
                            oracle::agree(tag + " " + key + ".hi", r->hi,
                                          cora::lean::Tensor::from_json(dtype, b.at("hi"))),
                        tag + ": the box of " + key);
        }
    }
    // the error set, the bounds and the algebraic variables
    test::check(oracle::agree(what + ": set", err.set,
                              cora::lean::Zonotope::from_json(dtype, reply.at("set"))),
                what + ": the error set");
    test::check(oracle::agree(what + ": bound", err.bound, tensor("bound")), what + ": its bound");
    test::check(oracle::agree(what + ": bound x", err.bound_x, tensor("boundX")),
                what + ": the bound of the error of f");
    test::check(oracle::agree(what + ": bound y", err.bound_y, tensor("boundY")),
                what + ": the bound of the error of g");
    test::check(oracle::agree(what + ": algebraic", err.algebraic,
                              cora::lean::Zonotope::from_json(dtype, reply.at("algebraic"))),
                what + ": the algebraic variables");
}

/// x' = y, 0 = y - x^2.
NonlinDASys square_system() {
    return NonlinDASys(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
}

/// x' = -x + y, 0 = y - x/2 - u: no second derivatives.
NonlinDASys linear_system() {
    return NonlinDASys(
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{-1 * x[0] + y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{y[0] - 0.5 * x[0] - u[0]}; },
        1, 1, 1);
}

/// x1' = y1, x2' = y2, 0 = y1 - y2, 0 = y2 - x2^2; one unused input.
NonlinDASys coupled_system() {
    return NonlinDASys([](const Vars &, const Vars &y, const Vars &) { return Vars{y[0], y[1]}; },
                       [](const Vars &x, const Vars &y, const Vars &) {
                           return Vars{y[0] - y[1], y[1] - x[1] * x[1]};
                       },
                       2, 1, 2);
}

/// Its subsystems: (x1, y1) reading y2 as its input, and (x2, y2) with an unused input.
DaeDecomposition coupled_decomposition() {
    const NonlinDASys first(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &, const Vars &y, const Vars &u) { return Vars{y[0] - u[0]}; }, 1, 1, 1);
    const NonlinDASys second(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 1,
        1);
    const Tensor zero = Tensor::from_data({0.0}, {1, 1});
    return {{{first, Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({1.0, 0.0}, {1, 2}),
              zero, Tensor::from_data({0.0, 1.0}, {1, 2}), zero},
             {second, Tensor::from_data({0.0, 1.0}, {1, 2}), Tensor::from_data({0.0, 1.0}, {1, 2}),
              zero, Tensor::from_data({0.0, 0.0}, {1, 2}), zero}},
            Tensor::from_data({0.0}, {1})};
}

/// Two states, two algebraic variables and an input, nonlinear in all of them.
NonlinDASys mixed_system() {
    return NonlinDASys(
        [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{x[1] * y[0] + u[0] * u[0], sin(x[0]) * y[1] - 0.5 * x[1]};
        },
        [](const Vars &x, const Vars &y, const Vars &u) {
            return Vars{2.0 * y[0] - x[0] * x[1] - u[0], y[1] + 0.3 * y[0] * y[0] - x[1]};
        },
        2, 1, 2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinDASys.linError", [](oracle::Random &rnd) {
        // the lean backend only: the derivatives are recorded there
        if (oracle::pass() != "lean") {
            return;
        }
        const alg::DaeLinearization a{.time_step = 0.01};
        // x' = y, 0 = y - x^2: no inputs
        const Zonotope R1(Tensor::from_data({0.01}, {1}), Tensor::from_data({0.2, 0.05}, {2, 1}));
        const Zonotope V1(Tensor::from_data({0.0}, {1}), Tensor::from_data({0.001}, {1, 1}));
        aux_compare("square", square_system(), Tensor::from_data({0.4}, {1}),
                    Tensor::from_data({0.16}, {1}), std::nullopt, R1, V1, nullptr, a);
        // a linear system: every second derivative zero
        const Zonotope U1(Tensor::from_data({0.0}, {1}), Tensor::from_data({0.1}, {1, 1}));
        aux_compare("linear", linear_system(), Tensor::from_data({1.0}, {1}),
                    Tensor::from_data({0.5}, {1}), U1, R1, V1, nullptr, a);
        // the coupled system, whole and decomposed
        const Zonotope R2(Tensor::from_data({0.0, 0.01}, {2}),
                          Tensor::from_data({0.05, 0.0, 0.0, 0.05, 0.01, -0.02}, {3, 2}));
        const Zonotope V2(Tensor::from_data({0.0, 0.0}, {2}),
                          Tensor::from_data({0.002, 0.0, 0.0, 0.001}, {2, 2}));
        const Zonotope U0(Tensor::from_data({0.0}, {1}), Tensor::zeros({0, 1}));
        const alg::DaeLinearization a20{.time_step = 0.01, .zonotope_order = 20};
        const DaeDecomposition dec = coupled_decomposition();
        for (const bool composed : {false, true}) {
            aux_compare(composed ? "coupled, decomposed" : "coupled", coupled_system(),
                        Tensor::from_data({0.1, 0.3}, {2}), Tensor::from_data({0.09, 0.09}, {2}),
                        U0, R2, V2, composed ? &dec : nullptr, a20);
        }
        // nonlinear in x, y and u, with more generators than the orders keep
        const Zonotope R3(rnd.point(2) * 0.01, rnd.matrix(14, 2) * 0.02);
        const Zonotope V3(Tensor::zeros({2}), rnd.matrix(3, 2) * 0.001);
        const Zonotope U3(Tensor::from_data({0.2}, {1}), Tensor::from_data({0.05, 0.02}, {2, 1}));
        const alg::DaeLinearization a2{.time_step = 0.01, .zonotope_order = 2, .error_order = 2};
        aux_compare("mixed, reduced", mixed_system(), Tensor::from_data({0.5, -0.3}, {2}),
                    Tensor::from_data({0.1, 0.2}, {2}), U3, R3, V3, nullptr, a2);
        // a set off the point, an assumed error off the origin
        const Zonotope R4(Tensor::from_data({0.5, -0.4}, {2}), rnd.matrix(3, 2) * 0.02);
        const Zonotope V4(Tensor::from_data({0.001, -0.002}, {2}), rnd.matrix(2, 2) * 0.001);
        aux_compare("mixed, off the point", mixed_system(), Tensor::from_data({0.5, -0.3}, {2}),
                    Tensor::from_data({0.1, 0.2}, {2}), U3, R4, V4, nullptr, a);
    });
    return test::finish("priv_dae_lin_error against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
