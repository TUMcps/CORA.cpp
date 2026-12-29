// test_lean_reset_jacobians - the Jacobians of a nonlinear reset against CORALean
//
// NonlinearReset::jacobian against CORALean's NonlinearReset.jacobianFloat, the derivative trees of
// the reset, bit for bit at nearest, states before inputs. Polynomials and sines of states and
// inputs at eighths, where no sum or product rounds.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@nonlinearReset/derivatives.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using cora::dynamics::Jacobians;
using cora::dynamics::NonlinearReset;
using tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Polynomials and a sine of states and inputs.
Vars aux_map(const Vars &x, const Vars &u) {
    return {x[0] * x[0] * x[1] + 0.5 * x[1] * u[0] + u[1], x[0] * u[0] * u[0] - 2.0 * x[1] * x[1],
            sin(x[1]) + x[0] / 4.0 - u[1] * u[0] * x[0]};
}

/// n eighths, so that the polynomials are computed without rounding.
Tensor aux_eighths(oracle::Random &rnd, int64_t n) { return (rnd.point(n) * 8.0).round() / 8.0; }

/// The Jacobians of the reset against the boxes of the derivative trees.
void aux_jacobians(oracle::Random &rnd) {
    const NonlinearReset reset(aux_map, 2, 2, 3);
    const Vars x = {Expr::var(0), Expr::var(1)}, u = {Expr::var(2), Expr::var(3)};
    Json trees = Json::array();
    for (const Expr &e : aux_map(x, u)) {
        trees.push(Json::parse(e.to_json(2, [](double v) { return lean::Tensor::encode(v); })));
    }
    for (int trial = 0; trial < 20; ++trial) {
        const Tensor at = aux_eighths(rnd, 2), in = aux_eighths(rnd, 2);
        const lean::Reply reply =
            lean::ask("nonlinearReset.jacobian", {{"n", 2},
                                                  {"m", 2},
                                                  {"f", lean::Wire(trees, oracle::dtype())},
                                                  {"x", lean::Tensor(at.expand_dims(-1))},
                                                  {"u", lean::Tensor(in.expand_dims(-1))}});
        const Jacobians J = reset.jacobian(at, in);
        // + 0.0: a zero has no sign in the boxes
        const Tensor mine = Tensor::concat({J.x, J.u}, 1) + 0.0;
        const lean::Reply box = reply.member("J");
        oracle::same("nonlinearReset: J", mine.reshape({mine.numel()}), box, "inf");
        oracle::same("nonlinearReset: J", mine.reshape({mine.numel()}), box, "sup");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinearReset.jacobian")) {
        return test::finish("lean reset jacobians");
    }
    oracle::run("nonlinearReset.jacobian", aux_jacobians);
    return test::finish("lean reset jacobians");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
