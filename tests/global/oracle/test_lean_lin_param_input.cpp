// test_lean_lin_param_input - the input solution of a linear parametric system against CORALean
//
// priv_input_solution (CORA's priv_inputSolution and priv_inputTie) maps V r and the series over
// the inputs V = B U, adds the remainder over the box of V, the constant part B u + c through the
// integral, and the curvature of the constant input from the boxes [lower, 0] of the powers plus
// Liou's remainder. CORALean's inputSeriesFloat runs the same operations of its zonotope float
// layer in the same order. The series (CORA.cpp's own, a synthetic one with matrix-zonotope and
// interval powers), the factorials, the lower ends of the boxes and Liou's phi (libm's std::pow)
// and the infinity norm of A, and the decision whether B U + c holds the origin are inputs of
// both sides; that decision is the rows contains and representsa of the sets, certified on their
// own. Generators are dropped as exactly zero by CORALean and up to the machine epsilon by
// CORA.cpp; the sets here have none that small. Every other operation is compared bit for bit at
// nearest.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linParamSys/private/priv_inputSolution.m
// ORACLE: contDynamics/@linParamSys/private/priv_inputTie.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/oracle/lin_param_input.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether V + v_trans holds the origin, as priv_input_solution decides it.
bool aux_origin_contained(const Zonotope &V, const Tensor &v_trans) {
    const Zonotope full = V + v_trans.squeeze(-1);
    const Tensor origin = full.center().zeros_like();
    const double tol = resolve_tol(std::nullopt, origin.dtype());
    if (full.representsa("interval", machine_eps())) {
        return full.interval().contains(origin, tol).all();
    }
    return full.contains(origin, "exact", tol).all();
}

/// The input solution of CORA.cpp and of the oracle for a synthetic series.
void aux_agree(const std::string &name, Random &rnd, int64_t n, int64_t m, bool centered,
               bool with_B) {
    // 1. the system: a matrix zonotope with one generator, B and c
    const double r = 0.1;
    const int eta = 5, order = 2;
    const Zonotope A =
        Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
    const std::optional<Tensor> B = with_B ? std::optional<Tensor>(rnd.matrix(n, m)) : std::nullopt;
    const Tensor c = centered ? Tensor::zeros({n}) : rnd.point(n);
    const LinParamSys sys(A, B, c);
    // 2. the inputs: a centered set, the constant input
    const Zonotope U(Tensor::zeros({m}), rnd.matrix(m, 3).matrix_transpose());
    const Tensor u_trans = centered ? Tensor::zeros({m}) : rnd.point(m);
    // 3. a synthetic series: two matrix-zonotope powers, two interval powers, a remainder
    LinParamSeries series{rnd.mat_zonotope(n, n, 1),
                          Interval::matrix(Tensor::zeros({n, n}), Tensor::zeros({n, n})),
                          {},
                          {},
                          Interval::matrix(Tensor::zeros({n, n}), Tensor::zeros({n, n}))};
    for (int i = 0; i < 2; ++i) {
        series.zono_powers.push_back(0.1 * rnd.mat_zonotope(n, n, 1));
        const Tensor lo = rnd.matrix(n, n).abs() * -0.05, hi = rnd.matrix(n, n).abs() * 0.05;
        series.int_powers.push_back(Interval::matrix(lo, hi));
    }
    series.remainder =
        Interval::matrix(rnd.matrix(n, n).abs() * -0.001, rnd.matrix(n, n).abs() * 0.001);
    // 4. the weights and the decision of the origin, as the oracle's inputs
    std::vector<double> fact, lowers{-0.25 * r};
    for (int j = 0; j < 9; ++j) {
        fact.push_back(priv_factorial(j + 1));
    }
    for (int i = 3; i <= eta; ++i) {
        lowers.push_back((std::pow(i, -double(i) / (i - 1)) - std::pow(i, -1.0 / (i - 1))) * r);
    }
    const double norm_A = sys.A().interval().norm(Tensor::Norm::inf).item();
    const double epsilon = norm_A * r / (eta + 2);
    const double phi = std::pow(norm_A, eta + 1) * std::pow(r, eta + 1) /
                       (priv_factorial(eta + 1) * (1 - epsilon));
    const Zonotope V = B ? U.linear_map(*B) : Zonotope(Tensor::zeros({n}), Tensor::zeros({0, n}));
    const Tensor v_trans =
        (B ? B->matmul(u_trans.expand_dims(-1)) : Tensor::zeros({n, 1})) + c.expand_dims(-1);
    const bool holds = aux_origin_contained(V, v_trans);
    // 5. the input solution of CORA.cpp and of the oracle
    const LinParamInput mine = priv_input_solution(sys, series, U, u_trans, r, eta, order);
    const lean::LinParamInputAnswer theirs =
        lean::lin_param_input({B, c, U, u_trans, series.zono_powers, series.int_powers,
                               series.remainder, r, fact, lowers, phi, norm_A, holds, order});
    check(name + " input", mine.input, theirs.input);
    check(name + " translation", mine.translation, theirs.translation);
    check(name + " correction", mine.correction, theirs.correction);
    test::check(holds == centered, name + ": the inputs hold the origin as set up");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.inputSeries", [](Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 2}, {3, 2}, {3, 3}}) {
            const std::string size = ", n=" + std::to_string(n) + ", m=" + std::to_string(m);
            aux_agree("off the origin" + size, rnd, n, m, false, true);
            aux_agree("origin" + size, rnd, n, m, true, true);
            aux_agree("without B" + size, rnd, n, m, false, false);
        }
    });
    return test::finish("lean lin param input");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
