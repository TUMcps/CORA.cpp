// lin_param_input_testing - one step of a parametric system for the oracle tests
//
// Random inputs, and the comparison of priv_input_solution and priv_tie with CORALean.
//
// Syntax:
//           test::oracle::Inputs in = test::oracle::lin_param_inputs(rnd, n, m, centered, with_B);
//           test::oracle::check_lin_param_input(name, sys, series, in, r, eta, order, theirs);
//
// See also: test_lean_lin_param_input.cpp, test_lean_lin_param_input_varying.cpp,
//           test_lean_lin_param_input_supplied.cpp

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/oracle/lin_param_input.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>

namespace test::oracle {

using cora::Tensor;
using cora::Tol;
using cora::dynamics::LinParamInput;
using cora::dynamics::LinParamSeries;
using cora::dynamics::LinParamSys;
using cora::sets::Zonotope;

/// Whether V + v_trans holds the origin, as priv_input_solution decides it.
inline bool contains_origin(const Zonotope &V, const Tensor &v_trans) {
    const Zonotope full = V + v_trans.squeeze(-1);
    const Tensor origin = full.center().zeros_like();
    return full.contains(origin, "exact", Tol(0.0)).all();
}

/// The centered inputs, the constant input and whether B U + c holds the origin.
struct Inputs {
    std::optional<Tensor> B;
    Tensor c, u_trans;
    Zonotope U;
    bool holds;
};

/// Random inputs; centered ones hold the origin.
inline Inputs lin_param_inputs(Random &rnd, int64_t n, int64_t m, bool centered, bool with_B) {
    const std::optional<Tensor> B = with_B ? std::optional<Tensor>(rnd.matrix(n, m)) : std::nullopt;
    const Tensor c = centered ? Tensor::zeros({n}) : rnd.point(n);
    const Zonotope U(Tensor::zeros({m}), rnd.matrix(m, 3).matrix_transpose());
    const Tensor u_trans = centered ? Tensor::zeros({m}) : rnd.point(m);
    const Zonotope V = B ? U.linear_map(*B) : Zonotope(Tensor::zeros({n}), Tensor::zeros({0, n}));
    const Tensor v_trans =
        (B ? B->matmul(u_trans.expand_dims(-1)) : Tensor::zeros({n, 1})) + c.expand_dims(-1);
    return {B, c, u_trans, U, contains_origin(V, v_trans)};
}

/// Compares priv_input_solution and priv_tie with the reply.
inline void check_lin_param_input(const std::string &name, const LinParamSys &sys,
                                  const LinParamSeries &series, const Inputs &in, double r, int eta,
                                  int order, const cora::lean::LinParamInputAnswer &theirs) {
    const LinParamInput mine =
        cora::dynamics::priv_input_solution(sys, series, in.U, in.u_trans, r, eta, order);
    check(name + " input", mine.input, theirs.input);
    check(name + " translation", mine.translation, theirs.translation);
    check(name + " correction", mine.correction, theirs.correction);
    check(name + " F", cora::dynamics::priv_tie(series, eta), theirs.F);
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
