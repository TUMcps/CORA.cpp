// test_linear_sys_output_states - the states that the rows of an output see
//
// priv_output_states against the closure of the pattern of A by hand and, on random patterns,
// against n rounds over all states; the system and the set of the chosen states. Then verify
// (support function) with states that no halfspace sees: the reported initial state has every
// state of the system and violates the halfspace, and an output that sees no state is decided by
// its offset.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_output_states.h"
#include "spec_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::sets::Zonotope;
using cora::specification::Specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The states --------------------------------------------------------------------------------------

using States = std::vector<int64_t>;

/// The system x' = A x, y = C x (the states without C).
LinearSys aux_system(const Tensor &A, const std::optional<Tensor> &C = std::nullopt) {
    return LinearSys(A, Tensor::zeros({A.size(0), 1}), C);
}

void the_pattern_decides(const std::string &b) {
    // x_4 -> x_3 -> x_2 -> x_1, and x_5 reads x_1 and itself
    const Tensor chain({{-1.0, 1.0, 0.0, 0.0, 0.0},
                        {0.0, -1.0, 1.0, 0.0, 0.0},
                        {0.0, 0.0, -1.0, 1.0, 0.0},
                        {0.0, 0.0, 0.0, 0.0, 0.0},
                        {1.0, 0.0, 0.0, 0.0, 9.0}});
    const LinearSys sys = aux_system(chain);
    check(priv_output_states(sys, {1, 0, 0, 0, 0}) == States{0, 1, 2, 3} &&
              priv_output_states(sys, {0, 0, 1, 0, 0}) == States{2, 3} &&
              priv_output_states(sys, {0, 0, 0, 1, 0}) == States{3} &&
              priv_output_states(sys, {0, 0, 0, 0, 1}) == States{0, 1, 2, 3, 4},
          b + ": the states of a chain");
    // two rows, -0 is zero, NaN is not
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(priv_output_states(sys, {0, 0, 1, 0, 0, 0, 0, 0, 1, -0.0}) == States{2, 3} &&
              priv_output_states(sys, {0, 0, nan, 0, 0}) == States{2, 3},
          b + ": two rows, a negative zero and a NaN");
    // entry by entry: the product 1 * 1 + (-1) * 1 is zero, the entries are not
    const Tensor C({{1.0, 0.0, 0.0, 0.0, 0.0},
                    {1.0, 0.0, 0.0, 0.0, 0.0},
                    {0.0, 0.0, 0.0, 1.0, 0.0},
                    {0.0, 0.0, 0.0, 0.0, 0.0}});
    const LinearSys out = aux_system(chain, C);
    check(priv_output_states(out, {1, -1, 0, 0}) == States{0, 1, 2, 3} &&
              priv_output_states(out, {0, 0, 2, 0}) == States{3} &&
              priv_output_states(out, {0, 0, 0, 1}).empty(),
          b + ": the states that the outputs read");
}

/// Random patterns against n rounds over all states.
void random_patterns(const std::string &b) {
    Rng rng(6);
    for (int run = 0; run < 60; ++run) {
        const std::size_t n = 1 + std::size_t(run) % 9;
        std::vector<double> A = rng.normal(n * n, 1.0), row = rng.normal(n, 1.0);
        for (double &v : A) {
            v = std::abs(v) < 1.2 ? 0.0 : v;
        }
        for (double &v : row) {
            v = std::abs(v) < 1.0 ? 0.0 : v;
        }
        // n rounds
        std::vector<char> seen(n);
        for (std::size_t i = 0; i < n; ++i) {
            seen[i] = row[i] != 0 ? 1 : 0;
        }
        for (std::size_t round = 0; round < n; ++round) {
            const std::vector<char> before = seen;
            for (std::size_t e = 0; e < n * n; ++e) {
                if (before[e / n] != 0 && A[e] != 0) {
                    seen[e % n] = 1;
                }
            }
        }
        States want;
        for (std::size_t i = 0; i < n; ++i) {
            if (seen[i] != 0) {
                want.push_back(int64_t(i));
            }
        }
        const auto k = static_cast<int64_t>(n);
        const std::string at = b + ": random pattern " + std::to_string(run);
        const LinearSys dense = aux_system(Tensor::from_data(A, {k, k}));
        const LinearSys sparse(SparseMatrix::from_dense(dense.A()), Tensor::zeros({k, 1}));
        check(priv_output_states(dense, row) == want, at);
        check(priv_output_states(sparse, row) == want, at + ", sparse");
        // the same system from both
        if (!want.empty()) {
            check(test::close(priv_select_states(sparse, want).A(),
                              priv_select_states(dense, want).A().data(), 0),
                  at + ", its system");
        }
    }
}

void the_chosen_states(const std::string &b) {
    const Tensor A({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}});
    const LinearSys sys(A, Tensor({{1.0}, {2.0}, {3.0}}), Tensor({{1.0, 2.0, 3.0}}));
    const LinearSys cut = priv_select_states(sys, {0, 2});
    check(test::close(cut.A(), {1, 3, 7, 9}, 0) && test::close(*cut.B(), {1, 3}, 0) &&
              test::close(*cut.C(), {1, 3}, 0),
          b + ": the system of two states");
    check(!priv_select_states(LinearSys(A), {1}).B().has_value(), b + ": without inputs");
    const Zonotope Z = priv_select_states(Zonotope(Tensor({1.0, 2.0, 3.0}), A), {0, 2});
    check(test::close(Z.center(), {1, 3}, 0) && test::close(Z.generators(), {1, 3, 4, 6, 7, 9}, 0),
          b + ": the set in two coordinates");
}


// The verification --------------------------------------------------------------------------------

/// verify of x' = diag(-1, 58) x, y = C x from R0 up to 1 against the specifications.
VerifyResult aux_verify(const Tensor &C, const Zonotope &R0,
                        const std::vector<Specification> &specs) {
    const LinearSys sys = aux_system(Tensor({{-1.0, 0.0}, {0.0, 58.0}}), C);
    return sys.verify({R0, Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), 1.0}, specs,
                      alg::ReachAvoidSupportFunction{});
}

/// The specification y <= d.
Specification aux_below(double d) {
    return Specification::safe_set(test::halfspace(test::column({1.0}), d));
}

/// verify against y <= d.
VerifyResult aux_verify(const Tensor &C, const Zonotope &R0, double d) {
    return aux_verify(C, R0, std::vector<Specification>{aux_below(d)});
}

/// The initial state of a hit is one of the whole system.
void a_hit_has_every_state(const std::string &b) {
    const Zonotope R0(Tensor({1.0, 2.0}), Tensor({{0.5, 0.25}, {0.0, 0.125}}));
    // y = -x_1 passes -0.5 later: from the smallest x_1, whose generator moves x_2 too
    const VerifyResult later = aux_verify(Tensor({{-1.0, 0.0}}), R0, -0.4);
    check(later.falsification && later.falsification->time > 0 &&
              test::close(later.falsification->x0, {0.5, 1.75}, 0),
          b + ": a hit later");
    const VerifyResult start = aux_verify(Tensor({{1.0, 0.0}}), R0, 1.4);
    check(start.falsification && start.falsification->time == 0 &&
              test::close(start.falsification->x0, {1.5, 2.25}, 0),
          b + ": a hit at the start");
}

/// An output that sees no state is 0: decided by its offset, and not at all by the offset 0.
void an_output_that_sees_nothing(const std::string &b) {
    const Tensor C({{0.0, 0.0}});
    const Zonotope R0(Tensor({1.0, 2.0}), Tensor({{0.5, 0.25}}));
    check(aux_verify(C, R0, 0.5).verified, b + ": 0 <= 0.5");
    const VerifyResult hit = aux_verify(C, R0, -0.5);
    check(hit.falsification && test::close(hit.falsification->x0, {1, 2}, 0), b + ": 0 <= -0.5");
    // the distance is 0 for all times: neither, with a warning and without a search
    std::vector<std::string> told;
    const WarningHandler before =
        set_warning_handler([&](const Message &m) { told.push_back(m.text); });
    const VerifyResult none = aux_verify(C, R0, 0.0);
    set_warning_handler(before);
    check(!none.verified && !none.falsification && told.size() == 1, b + ": 0 <= 0");
    // the violated one of two decides
    const VerifyResult both = aux_verify(C, R0, {aux_below(0.0), aux_below(-0.5)});
    check(both.falsification.has_value(), b + ": 0 <= 0 and 0 <= -0.5");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const auto run = [](const std::string &b) {
        the_pattern_decides(b);
        random_patterns(b);
        the_chosen_states(b);
        a_hit_has_every_state(b);
        an_output_that_sees_nothing(b);
    };
    {
        const BackendScope lean("lean");
        run("lean");
    }
    test::for_each_backend(run);
    return test::finish("linear_sys output_states");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
