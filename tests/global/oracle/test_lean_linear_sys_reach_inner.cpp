// test_lean_linear_sys_reach_inner - inner reachable sets of a linear system against CORALean
//
// The algorithm Inner (CORA's reachInner of a linear system) maps the set of each step by e^{A dt},
// adds T B U and reduces the sum by reduce_under_approx; CORALean's reachInnerCora runs the same
// operations of its zonotope float layer in the same order, and reduceUnderApproxSumCora is the
// reduction "sum" alone. The exponential of [A I; 0 0] dt (the tensor backends' expm) gives e^{A
// dt} and T (taken on eigen: the lean backend has no expm), inputs of both sides, which
// linearSys.sampledDistance proves to be within rounding errors of the exact ones; Inner's loop
// (priv_inner_time_points) and the outputs are compared bit for bit at nearest.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/reachInner.m [reals]
// ORACLE: contSet/@zonotope/reduceUnderApprox.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "oracle_testing.h"
#include "sampled_oracle_testing.h"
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

/// A zonotope with m random generators, a zero one, a tiny one and two of equal length.
Zonotope aux_with_ties(oracle::Random &rnd, int64_t n, int64_t m) {
    const Zonotope Z = rnd.zonotope(n, m);
    const Tensor g = rnd.matrix(1, n);
    const Tensor extra =
        Tensor::concat({Tensor::zeros({1, n}), g * 1e-17, g, g * -1.0, rnd.matrix(1, n) * 0.5}, 0);
    return {Z.center(), Tensor::concat({Z.generators(), extra}, 0)};
}

/// The reduction "sum" of CORA.cpp and of the oracle.
void aux_reduce(oracle::Random &rnd, int64_t n, int64_t m, int order) {
    const Zonotope Z = aux_with_ties(rnd, n, m);
    const lean::Zonotope theirs =
        lean::ask("zonotope.reduceUnderApproxSum", {{"Z", lean::Zonotope(Z)}, {"order", order}})
            .get<lean::Zonotope>("Z");
    oracle::check("reduceUnderApproxSum", Z.reduce_under_approx("sum", order), theirs);
}

/// e^{A dt} and T of the step, as Inner reads them from the exponential of [A I; 0 0] dt, taken on
/// eigen (the lean backend has no matrix exponential).
std::pair<Tensor, Tensor> aux_step_matrices(const Tensor &A, double dt) {
    const int64_t n = A.size(0);
    const std::vector<double> data = A.data();
    std::vector<double> e;
    {
        const BackendScope eigen("eigen");
        const Tensor Ae = Tensor::from_data(data, {n, n});
        const Tensor top = Tensor::concat({Ae, Ae.eye_like(n)}, 1);
        const Tensor M = Tensor::concat({top, Ae.zeros_like(Shape{n, 2 * n})}, 0);
        e = (M * dt).expm().slice(0, 0, n).data();
    }
    const Tensor E = Tensor::from_data(e, {n, 2 * n});
    return {E.slice(1, 0, n), E.slice(1, n, 2 * n)};
}

/// The inner sets of CORA.cpp (Inner's loop and the outputs of the system) and of the oracle, with
/// an input set or without, with outputs or without.
void aux_reach(oracle::Random &rnd, int64_t n, int64_t m, int order, bool input, bool output) {
    // 1. a stable system, its sets and the matrices of a step
    const Tensor A = rnd.matrix(n, n) * 0.5 - Tensor::eye(n);
    const Tensor B = rnd.matrix(n, m);
    const std::optional<Tensor> C = output ? std::optional<Tensor>(rnd.matrix(2, n)) : std::nullopt;
    const LinearSys sys(A, B, C);
    const Zonotope X0 = rnd.zonotope(n, n + 1);
    const std::optional<Zonotope> U =
        input ? std::optional<Zonotope>(rnd.zonotope(m, 2) * 0.1) : std::nullopt;
    const int64_t steps = 5;
    const auto [e_at, T] = aux_step_matrices(A, 0.1);
    // (the proven distance is slow at directed rounding: once per system size)
    if (order == 1 && output) {
        oracle::check_sampled_distance(A, A.eye_like(n), 0.1, Tensor::concat({e_at, T}, 1),
                                       "reachInner, n = " + std::to_string(n));
    }
    // 2. CORA.cpp's sets: Inner's input of a step, its loop, the outputs
    const std::optional<Zonotope> TBU =
        U ? std::optional<Zonotope>(U->linear_map(T.matmul(B))) : std::nullopt;
    ReachSet<> R;
    R.time_step = 0.1;
    R.time_point = priv_inner_time_points(X0, e_at, TBU, steps, "sum", order);
    const ReachSet<> Y = sys.output_set(R);
    // 3. the oracle's, from the same matrices of the step
    std::vector<lean::Operand> operands{{"X0", lean::Zonotope(X0)},
                                        {"eAt", lean::Tensor(e_at)},
                                        {"T", lean::Tensor(T)},
                                        {"order", order},
                                        {"steps", steps}};
    if (U) {
        operands.push_back({"U", lean::Zonotope(*U)});
        operands.push_back({"B", lean::Tensor(B)});
    }
    if (C) {
        operands.push_back({"C", lean::Tensor(*C)});
    }
    const std::vector<lean::Reply> sets = lean::ask("linearSys.reachInner", operands).list("sets");
    test::check(sets.size() == Y.time_point.size(), "reachInner: the number of sets");
    for (std::size_t k = 0; k < sets.size() && k < Y.time_point.size(); ++k) {
        oracle::check("reachInner set " + std::to_string(k), Y.time_point[k],
                      sets[k].get<lean::Zonotope>("Z"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the reduction "sum": orders that keep none, one and several generators, and no reduction
    oracle::run("zonotope.reduceUnderApproxSum", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{1, 4}, {2, 6}, {3, 9}, {5, 4}}) {
            for (const int order : {1, 2, 3}) {
                aux_reduce(rnd, n, m, order);
            }
        }
    });
    // the inner sets: reductions from the first step on, with and without input and outputs
    oracle::run("linearSys.reachInner", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 1}, {3, 2}, {4, 2}}) {
            for (const int order : {1, 2, 5}) {
                aux_reach(rnd, n, m, order, true, true);
                aux_reach(rnd, n, m, order, true, false);
                aux_reach(rnd, n, m, order, false, false);
            }
        }
    });
    return test::finish("lean linear sys reach inner");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
