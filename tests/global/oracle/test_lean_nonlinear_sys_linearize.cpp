// test_lean_nonlinear_sys_linearize - the linearization of a nonlinear system against CORALean
//
// NonlinearSys::linearize returns the value f0 and the Jacobians A and B of f at its expansion
// point. CORALean proves how far such numbers lie from the exact ones
// (nonlinearSys.linearizeDistance: NonlinearSys.linearizeDistanceFloat, computed with directed
// rounding): CORA.cpp's are within a distance of rounding size, and the distance by which linearize
// itself refuses its numbers on lean (priv_linearize_distance) is the proven one bit for bit. B is
// read off the input set B (U - u*) of the unit box around u*.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/linearize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_directed_enclosure.h"
#include "dynamics/nonlinear_sys/private/priv_linearize_distance.h"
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
using namespace cora::tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// n states, two inputs: products, a quotient, a root, sin and cos (at directed rounding the oracle
/// has no exp).
Vars aux_field(const Vars &x, const Vars &u) {
    Vars out;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const Expr &next = x[(i + 1) % x.size()];
        const Expr root = sqrt(next * next + 2.0);
        out.push_back(sin(x[i]) * next + root * u[i % 2] - cos(u[1]) / (x[i] + 4.0) +
                      atan(next) * tan(x[i] * 0.2) + pow(next, 3));
    }
    return out;
}

Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }

/// The linearization of a system of n states over a set and a step.
void aux_case(oracle::Random &rnd, int64_t n) {
    // 1. CORA.cpp's linearization, with the unit box of inputs around u*
    const NonlinearSys sys(aux_field, n, 2);
    const Zonotope R = rnd.zonotope(n, n) * 0.5;
    const Zonotope U(rnd.point(2), Tensor::eye(2));
    const Linearized L = sys.linearize(R, U, 0.05);
    const Tensor B = L.U.generators().matrix_transpose();
    // 2. the oracle's distance from the exact ones at the same point, the field as trees
    Json trees = Json::array();
    for (const Expr &e : sys.expressions()) {
        trees.push(
            Json::parse(e.to_json(int(n), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    // the distance is proven at directed rounding only
    const cora::lean::DTypeScope directed("binary64");
    // CORA.cpp's own, which linearize checks on lean
    const Jacobians J{L.sys.A(), B, Tensor()};
    const std::optional<double> mine = priv_linearize_distance(sys, L.x_star, L.u_star, L.f0, J);
    Json request = Json::object();
    request.set("op", "nonlinearSys.linearizeDistance")
        .set("dtype", cora::lean::dtype())
        .set("n", n)
        .set("m", int64_t(2))
        .set("p", int64_t(kDirectedPrecision))
        .set("f", trees)
        .set("x", aux_wire(L.x_star))
        .set("u", aux_wire(L.u_star))
        .set("f0", aux_wire(L.f0))
        .set("A", aux_wire(L.sys.A()))
        .set("B", aux_wire(B));
    // 3. a distance of rounding size; -1 where the oracle does not certify the trees
    const Json reply = cora::lean::call(request);
    const std::string name = "linearize, n = " + std::to_string(n);
    const double d =
        reply.at("d").is_null() ? -1.0 : cora::lean::Tensor::decode(reply.at("d").text);
    test::check(d >= 0 && d <= 1e-12, name +
                                          ": within rounding errors of the exact value and "
                                          "Jacobians, distance " +
                                          std::to_string(d));
    if (oracle::pass() == "lean") {
        test::check(mine && *mine == d, name + ": the distance of CORA.cpp is the oracle's, " +
                                            oracle::detail::bits(mine ? *mine : -1.0) +
                                            " against " + oracle::detail::bits(d));
    }
}

/// The distance of a field with a square root, a tangent and a negative power, that of a wrong
/// value, and a field with an exponential, which has none.
void aux_checked() {
    const NonlinearSys sys(
        [](const Vars &x, const Vars &u) {
            return Vars{sqrt(x[0] + 1.0) * x[1], tan(x[0] * 0.5) + pow(x[1] + 3.0, -2) * u[0]};
        },
        2, 1);
    const Zonotope R(test::vec({0.3, 0.7}), Tensor::eye(2) * 0.1);
    const Zonotope U(test::vec({0.2}), Tensor::eye(1) * 0.1);
    const Linearized L = sys.linearize(R, U, 0.05);
    const Jacobians J = sys.jacobian(L.x_star, L.u_star);
    const std::optional<double> d = priv_linearize_distance(sys, L.x_star, L.u_star, L.f0, J);
    test::check(d && *d <= 1e-12, "linearize with a root, tan and a power: near the exact one");
    // a wrong value is far from the enclosure
    const std::optional<double> wrong =
        priv_linearize_distance(sys, L.x_star, L.u_star, L.f0 + 1.0, J);
    test::check(wrong && *wrong >= 1.0, "a wrong value is far from the exact one");
    // no certified enclosure of exp in doubles
    const NonlinearSys other([](const Vars &x) { return Vars{exp(x[0])}; }, 1);
    const Tensor x = test::vec({0.5});
    test::check(!priv_linearize_distance(other, x, std::nullopt, x, other.jacobian(x)),
                "a field with exp has no distance");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("nonlinearSys.linearizeDistance", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 3, 5}) {
                aux_case(rnd, n);
            }
            aux_checked();
        });
    }
    return test::finish("test_lean_nonlinear_sys_linearize");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
