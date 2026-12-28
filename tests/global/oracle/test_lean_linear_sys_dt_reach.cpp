// test_lean_linear_sys_dt_reach - the sets of LinearSysDT::reach against the CORALean oracle
//
// Bit for bit: every set of LinearSysDT::reach from a zonotope is the oracle's linearSysDT.reach,
// the steps R(k+1) = reduce(A R(k) + U(k), order) of CORALean's LinearSysDT.reach. The input set
// U(k) = B (U + u(k)) + E W + c is formed by the oracle's sums and maps of zonotopes. The systems
// have every combination of input set, nominal input (one, or a row per step), disturbance and
// offset, in the dimensions 1 to 4, with orders that reduce and one that does not.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSysDT/reach.m
// ORACLE: contDynamics/@linearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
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
using namespace cora::dynamics;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSteps = 4;

/// The terms of a system and its problem beyond A and the initial set, any of them left out.
struct Terms {
    bool U, u, varying, W, c;
};

/// The zonotope of a point.
lean::Zonotope aux_point(const Tensor &x) { return Zonotope(x, x.zeros_like({0, x.shape()[0]})); }

/// The input set of step k in the state space, by the oracle; the origin without terms.
lean::Zonotope aux_input(const LinearSysDT &sys, const ReachProblem<> &problem, int64_t k) {
    std::optional<lean::Zonotope> sum;
    const auto add = [&sum](const lean::Zonotope &Z) { sum = sum ? sum->plus(Z) : Z; };
    // the input set and the nominal input of the step
    std::optional<lean::Zonotope> input;
    if (problem.input_set) {
        input = lean::Zonotope(*problem.input_set);
    }
    if (problem.input) {
        const lean::Zonotope u =
            aux_point(problem.input->ndim() == 1 ? *problem.input
                                                 : problem.input->slice(0, k, k + 1).squeeze(0));
        input = input ? input->plus(u) : u;
    }
    if (input) {
        add(input->linear_map(*sys.B()));
    }
    // the disturbance and the offset
    if (problem.disturbance_set) {
        add(lean::Zonotope(*problem.disturbance_set).linear_map(*sys.E()));
    }
    if (sys.c()) {
        add(aux_point(*sys.c()));
    }
    return sum ? *sum : aux_point(sys.A().zeros_like({sys.dim()}));
}

/// The sets of a random system with the terms against the oracle's.
void aux_compare(oracle::Random &rnd, int64_t n, const Terms &t, int order,
                 const std::string &what) {
    const int64_t m = 2, r = 1;
    const auto opt = [](bool on, const Tensor &T) { return on ? std::optional(T) : std::nullopt; };
    const LinearSysDT sys(rnd.matrix(n, n), rnd.matrix(n, m), opt(t.c, rnd.point(n)), std::nullopt,
                          std::nullopt, std::nullopt, opt(t.W, rnd.matrix(n, r)), std::nullopt,
                          0.1);
    ReachProblem<> problem;
    problem.initial_set = rnd.zonotope(n, 3 * n);
    problem.t_final = 0.1 * kSteps;
    if (t.U) {
        problem.input_set = rnd.zonotope(m, 2);
    }
    if (t.u) {
        problem.input = t.varying ? rnd.matrix(kSteps, m) : rnd.point(m);
    }
    if (t.W) {
        problem.disturbance_set = rnd.zonotope(r, 1);
    }
    // the oracle's run
    std::vector<lean::Zonotope> inputs;
    inputs.reserve(kSteps);
    for (int64_t k = 0; k < kSteps; ++k) {
        inputs.push_back(aux_input(sys, problem, k));
    }
    const auto theirs =
        lean::ask("linearSysDT.reach", {{"A", lean::Tensor(sys.A())},
                                        {"X0", lean::Zonotope(*problem.initial_set)},
                                        {"U", inputs},
                                        {"order", order}})
            .get<std::vector<lean::Zonotope>>("R");
    const ReachSet<> R = sys.reach(problem, alg::DiscreteStandard{.zonotope_order = order});
    test::check(R.time_point.size() == kSteps + 1 && theirs.size() == kSteps + 1, what + ": steps");
    for (std::size_t k = 0; k < theirs.size() && k < R.time_point.size(); ++k) {
        oracle::check(what, R.time_point[k], theirs[k]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSysDT.reach", [](oracle::Random &rnd) {
        for (int bits = 0; bits < 32; ++bits) {
            const Terms t{(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0, (bits & 8) != 0,
                          (bits & 16) != 0};
            // a row per step only of a nominal input
            if (t.varying && !t.u) {
                continue;
            }
            const int64_t n = 1 + bits % 4;
            for (const int order : {2, 50}) {
                aux_compare(rnd, n, t, order,
                            "terms " + std::to_string(bits) + ", order " + std::to_string(order));
            }
        }
    });
    return test::finish("lean linear sys dt reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
