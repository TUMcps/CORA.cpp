// test_lean_nonlinear_sys_linearize - the linearization of a nonlinear system against CORALean
//
// NonlinearSys::linearize returns the value f0 and the Jacobians A and B of f at its expansion
// point. CORALean proves how far such numbers lie from the exact ones
// (nonlinearSys.linearizeDistance: NonlinearSys.linearizeDistanceFloat, computed with directed
// rounding): CORA.cpp's are within a distance of rounding size. B is read off the input set
// B (U - u*) of the unit box around u*.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/linearize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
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
        out.push_back(sin(x[i]) * next + root * u[i % 2] - cos(u[1]) / (x[i] + 4.0));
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
    Json request = Json::object();
    request.set("op", "nonlinearSys.linearizeDistance")
        .set("dtype", cora::lean::dtype())
        .set("n", n)
        .set("m", int64_t(2))
        .set("p", int64_t(20))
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
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("nonlinearSys.linearizeDistance", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 3, 5}) {
                aux_case(rnd, n);
            }
        });
    }
    return test::finish("test_lean_nonlinear_sys_linearize");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
