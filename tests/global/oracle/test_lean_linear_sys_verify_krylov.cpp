// test_lean_linear_sys_verify_krylov - verify's sound Krylov algorithm against CORALean
//
// The Krylov algorithm keeps CORA.cpp's tuning (the plan of each direction's restart windows, the
// halving of the step, the Lyapunov weight it tries) and decides by CORALean's
// LinearSys.verifyKrylovPassFloat: the windows of every direction from the ball of e^{H L} with
// the start's error, their Gershgorin carry and the smaller weighted one, and the support bounds
// of every step from the iterates of the ball of e^{H dt} with their carried error. Here against
// the oracle, bit for bit at nearest, on systems of two to six states (a safe set that holds, one
// that does not, an unsafe set, inputs, an output matrix, a non-normal matrix whose weight is in
// use): the verdict of the last pass, every direction's windows (order, nu, error) and bounds. The
// long tier adds twenty states at a tight tolerance (restart windows).

// Authors:       Claude Opus 5.5
// Written:       19-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/verify.m
// ORACLE: coracpp/linearSys/krylov_windows
// ORACLE: coracpp/linearSys/verify_krylov
// ORACLE: coracpp/linearSys/verify_ra_krylov

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_krylov.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A problem: x' = A x + B u, y = C x, R0, U and the specifications.
struct Problem {
    Tensor A, B, C;
    Zonotope R0, U;
    std::vector<Specification> specs;
    double t_final = 1.0, time_step = 0.01, krylov_error = numerics::kKrylovError;
    bool scaled = false; ///< whether the run is expected in the states S^-1 x
};

/// A box about c of radius r in every coordinate.
Zonotope aux_box(const std::vector<double> &c, double r) {
    const auto n = int64_t(c.size());
    std::vector<double> G(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i * n + i)] = r;
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {n, n})};
}

/// The halfspace a'y <= b as a safe or an unsafe set.
Specification aux_half(const std::vector<double> &a, double b, bool safe) {
    const Polytope H = test::polytope({{Tensor::from_data(a, {int64_t(a.size()), 1}), b}});
    return safe ? Specification::safe_set(H) : Specification::unsafe_set(H);
}

/// The directions that the specifications stand for, in the states S^-1 x of the scales s.
struct Directions {
    std::vector<lean::VerifyKrylovDirection> list; ///< without their plans
    int64_t groups = 0;
};

/// One direction per halfspace a'y <= b of a safe set, w = S C' a and the limit b, each a group of
/// its own; per halfspace of an unsafe set, w = -S C' a, the strict limit -b, one group per set. An
/// equality is its two halfspaces.
Directions aux_directions(const Problem &P, const Tensor &row) {
    Directions out;
    for (const Specification &spec : P.specs) {
        const bool unsafe = spec.type() == SpecType::unsafe_set;
        const Polytope::Constraints C = spec.set().as<Polytope>().constraints();
        const auto add = [&](const Tensor &A, const Tensor &b, double sign) {
            if (A.numel() == 0) {
                return;
            }
            const std::vector<double> offsets = b.data();
            for (int64_t i = 0; i < int64_t(offsets.size()); ++i) {
                const Tensor a = A.slice(0, i, i + 1) * (unsafe ? -sign : sign);
                const Tensor w = a.matmul(P.C).multiply(row).matrix_transpose();
                out.list.push_back(
                    {w, {}, (unsafe ? -sign : sign) * offsets[std::size_t(i)], unsafe, out.groups});
                out.groups += unsafe ? 0 : 1;
            }
        };
        add(C.A, C.b, 1.0);
        add(C.Ae, C.be, 1.0);
        add(C.Ae, C.be, -1.0);
        out.groups += unsafe ? 1 : 0;
    }
    return out;
}

/// verify by the Krylov algorithm, its last pass against the oracle's. The oracle gets the
/// directions and the input from the problem; only the plans, the step sizes and the weight are
/// CORA.cpp's, which the oracle checks or which are tuning.
VerifyKrylovTrace aux_verify(const std::string &name, const Problem &P) {
    VerifyKrylovTrace trace;
    const LinearSys sys(P.A, P.B, P.C);
    alg::ReachAvoidKrylov alg;
    alg.time_step = P.time_step;
    alg.krylov_error = P.krylov_error;
    alg.krylov_step = 2;
    const VerifyResult mine =
        priv_verify_ra_krylov(sys, P.R0, P.U, P.t_final, P.specs, alg, &trace);
    test::check(mine.verified == trace.verified, name + ": the trace is of the last pass");
    test::check(trace.scales.empty() != P.scaled, name + ": the states S^-1 x");
    // the scales 2^e of the states that ran, all 1 where they are the given ones
    const int64_t n = P.A.shape()[0];
    std::vector<double> s(std::size_t(n), 1.0), inverse(s);
    for (std::size_t i = 0; i < trace.scales.size(); ++i) {
        s[i] = std::scalbn(1.0, trace.scales[i]);
        inverse[i] = std::scalbn(1.0, -trace.scales[i]);
    }
    const Tensor row = Tensor::from_data(s, {1, n}), column = Tensor::from_data(inverse, {n, 1});
    // the steps cover the horizon
    const double dt = std::ldexp(trace.dt0, -int(trace.halvings));
    test::check(trace.dt0 == P.time_step && double(trace.steps) * dt >= P.t_final * (1 - 1e-12) &&
                    double(trace.steps - 1) * dt < P.t_final,
                name + ": the steps of the pass");
    // the oracle's pass on the directions of the specifications
    Directions expected = aux_directions(P, row);
    test::check(expected.list.size() == trace.dirs.size() && expected.groups == trace.groups,
                name + ": the directions of the specifications");
    for (std::size_t i = 0; i < expected.list.size() && i < trace.dirs.size(); ++i) {
        lean::VerifyKrylovDirection &e = expected.list[i];
        const VerifyKrylovTraceDirection &d = trace.dirs[i];
        const std::string at = name + " direction " + std::to_string(i);
        test::check(e.w.data() == d.w, at + ": w");
        test::check(e.limit == d.limit && e.strict == d.strict && e.group == d.group,
                    at + ": limit and group");
        e.plan = d.plan;
    }
    // the weight CORA.cpp tried, for the oracle to check
    std::optional<lean::VerifyWeight> cert;
    if (!trace.P.empty()) {
        cert = lean::VerifyWeight{Tensor::from_data(trace.P, {n, n}),
                                  Tensor::from_data(trace.L, {n, n}), trace.a, trace.growth};
    }
    const lean::LinearSys oracle(P.A.multiply(column).multiply(row));
    const lean::VerifyKrylovPass theirs = oracle.verify_krylov_pass(
        P.R0.center().expand_dims(-1).multiply(column),
        P.R0.generators().matrix_transpose().multiply(column),
        P.B.matmul(P.U.center().expand_dims(-1)).multiply(column),
        P.B.matmul(P.U.generators()).multiply(column), expected.list, expected.groups, trace.dt0,
        trace.halvings, trace.steps, machine_eps(), cert);
    test::oracle::check(name + " verified", trace.verified, theirs.verified);
    test::check(theirs.dirs.size() == trace.dirs.size(), name + ": the same directions");
    // each direction: its windows, then its bounds, bit for bit
    for (std::size_t i = 0; i < trace.dirs.size() && i < theirs.dirs.size(); ++i) {
        const std::string at = name + " direction " + std::to_string(i);
        const VerifyKrylovTraceDirection &a = trace.dirs[i];
        const lean::VerifyKrylovDirectionResult &b = theirs.dirs[i];
        test::check(b.windows.has_value() || a.windows.empty(), at + ": windows computed");
        if (b.windows) {
            test::check(b.windows->size() == a.windows.size(), at + ": the same windows");
            for (std::size_t j = 0; j < a.windows.size() && j < b.windows->size(); ++j) {
                const std::string w = at + " window " + std::to_string(j);
                test::check(a.windows[j].order == (*b.windows)[j].order, w + ": the same order");
                test::oracle::check(w + " nu", a.windows[j].norm, (*b.windows)[j].nu);
                test::oracle::check(w + " err", a.windows[j].error, (*b.windows)[j].err);
            }
        }
        // the bounds on every step
        test::check(a.bounds.has_value() == b.bounds.has_value(), at + ": bounds in both");
        if (!a.bounds || !b.bounds) {
            continue;
        }
        test::check(a.bounds->size() == b.bounds->size(), at + ": the same steps");
        for (std::size_t j = 0; j < a.bounds->size() && j < b.bounds->size(); ++j) {
            test::oracle::check(at + " bound " + std::to_string(j), (*a.bounds)[j], (*b.bounds)[j]);
        }
    }
    return trace;
}

/// The damped rotation x' = [-0.5 2; -2 -0.5] x + [1; 0.5] u, y = x, from a box around (1, 0)
/// for one second, against the specification at the step size.
Problem aux_rotation(const Specification &spec, double time_step) {
    const Zonotope U(Tensor::from_data({0.2}, {1}), Tensor::from_data({0.1}, {1, 1}));
    return {Tensor({{-0.5, 2.0}, {-2.0, -0.5}}),
            Tensor({{1.0}, {0.5}}),
            Tensor::eye(2),
            aux_box({1.0, 0.0}, 0.1),
            U,
            {spec},
            1.0,
            time_step};
}

/// A sparse A is used as it is: the bounds of the dense one, which goes through the same kernel and
/// is compared with the oracle above.
void aux_sparse(const Problem &P, const VerifyKrylovTrace &dense) {
    const LinearSys sys(SparseMatrix::from_dense(P.A), P.B, P.C);
    alg::ReachAvoidKrylov alg;
    alg.time_step = P.time_step;
    alg.krylov_error = P.krylov_error;
    alg.krylov_step = 2;
    VerifyKrylovTrace trace;
    priv_verify_ra_krylov(sys, P.R0, P.U, P.t_final, P.specs, alg, &trace);
    bool same = trace.verified == dense.verified && trace.dirs.size() == dense.dirs.size();
    for (std::size_t i = 0; same && i < trace.dirs.size(); ++i) {
        same = trace.dirs[i].bounds == dense.dirs[i].bounds;
    }
    test::check(same, "sparse: the bounds of the dense matrix");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.verifyKrylovPass", [](test::oracle::Random &rnd) {
        // a damped rotation, y = x: a safe halfspace that holds and one the start leaves
        const Zonotope U1(Tensor::from_data({0.2}, {1}), Tensor::from_data({0.1}, {1, 1}));
        const Problem held = aux_rotation(aux_half({1.0, 0.0}, 1.5, true), 0.02);
        aux_sparse(held, aux_verify("holds", held));
        aux_verify("fails", aux_rotation(aux_half({1.0, 0.0}, 0.95, true), 0.02));
        aux_verify("unsafe", aux_rotation(aux_half({-1.0, 0.0}, -1.6, false), 0.02));
        // a limit that a finer step reaches: the step is halved
        for (const double b : {1.25, 1.22}) {
            aux_verify("halved " + std::to_string(b),
                       aux_rotation(aux_half({1.0, 0.0}, b, true), 0.25));
        }
        // a limit 5e-10 below the largest bound of the step size that a large limit runs
        const VerifyKrylovTrace wide =
            aux_verify("wide", aux_rotation(aux_half({1.0, 0.0}, 10.0, true), 0.02));
        double largest = 0;
        for (const double b : wide.dirs.at(0).bounds.value()) {
            largest = std::max(largest, b);
        }
        aux_verify("just below", aux_rotation(aux_half({1.0, 0.0}, largest - 5e-10, true), 0.02));
        // two safe sets and a safe set of two halfspaces, of which only one holds
        Problem two = aux_rotation(aux_half({1.0, 0.0}, 1.5, true), 0.02);
        two.specs.push_back(aux_half({1.0, 0.0}, 0.95, true));
        aux_verify("two sets", two);
        const Polytope rows = test::polytope({{Tensor::from_data({1.0, 0.0}, {2, 1}), 1.5},
                                              {Tensor::from_data({1.0, 0.0}, {2, 1}), 0.95}});
        aux_verify("two rows", aux_rotation(Specification::safe_set(rows), 0.02));
        // unsafe sets of two halfspaces and of an equality x_1 = -1.6 with x_2 <= 3
        aux_verify("unsafe two rows", aux_rotation(Specification::unsafe_set(rows), 0.02));
        const Polytope line(Tensor::from_data({0.0, 1.0}, {1, 2}), Tensor::from_data({3.0}, {1}),
                            Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({-1.6}, {1}));
        aux_verify("unsafe equality", aux_rotation(Specification::unsafe_set(line), 0.02));
        // a stable but non-normal block: the Gershgorin carry grows, the weight is tried
        const Tensor A3({{-1.0, 8.0, 0.0}, {0.0, -1.0, 8.0}, {0.0, 0.0, -1.0}});
        const Tensor B3({{0.0}, {0.0}, {1.0}});
        const Tensor C3({{1.0, 0.0, 0.0}});
        aux_verify("non-normal", {A3,
                                  B3,
                                  C3,
                                  aux_box({0.1, 0.0, 0.1}, 0.01),
                                  U1,
                                  {aux_half({1.0}, 50.0, true)},
                                  2.0,
                                  0.04});
        // unbalanced units: a damped x'' = -1e4 x with an input, in the states S^-1 x
        aux_verify("units", {Tensor({{0.0, 1.0}, {-1e4, -2.0}}),
                             Tensor({{0.0}, {1.0}}),
                             Tensor::eye(2),
                             aux_box({1.0, 0.0}, 0.1),
                             U1,
                             {aux_half({1.0, 0.0}, 1.2, true), aux_half({0.0, 1.0}, -120.0, false)},
                             0.25,
                             0.005,
                             numerics::kKrylovError,
                             true});
        // six states, two inputs, two outputs, random stable dynamics
        const Tensor A6 = rnd.matrix(6, 6) - Tensor::eye(6) * 3.0;
        const Zonotope U2(Tensor::from_data({0.1, -0.1}, {2}), Tensor::eye(2) * 0.05);
        aux_verify("six states",
                   {A6,
                    rnd.matrix(6, 2),
                    rnd.matrix(2, 6),
                    aux_box({1.0, 0.5, 0.0, -0.5, 0.2, 0.1}, 0.05),
                    U2,
                    {aux_half({1.0, 0.0}, 3.0, true), aux_half({0.0, 1.0}, -3.0, false)},
                    1.0,
                    0.02});
        // eight stiff states at a tight tolerance: the window of a direction restarts
        test::oracle::Random stiff(7);
        const Tensor A8 = stiff.matrix(8, 8) * 2.0 - Tensor::eye(8) * 8.0;
        std::vector<double> l8(8, 0.0);
        l8[0] = 1.0;
        const Problem V{A8,
                        stiff.matrix(8, 1),
                        Tensor::eye(8),
                        aux_box(std::vector<double>(8, 0.1), 0.01),
                        U1,
                        {aux_half(l8, 3.0, true)},
                        1.0,
                        0.05,
                        1e-14};
        test::check(aux_verify("restarts", V).dirs.at(0).windows.size() > 1,
                    "restarts: several windows");
        // the long tier: twenty states at a tight tolerance, restart windows (3 oracle minutes)
        if (test::long_tier()) {
            const Tensor A20 = rnd.matrix(20, 20) * 0.5 - Tensor::eye(20) * 2.0;
            std::vector<double> c20(20, 0.1);
            std::vector<double> l20(20, 0.0);
            l20[0] = 1.0;
            Problem W{A20,
                      rnd.matrix(20, 1),
                      Tensor::eye(20),
                      aux_box(c20, 0.01),
                      U1,
                      {aux_half(l20, 0.3, true)},
                      1.0,
                      0.05,
                      1e-14};
            aux_verify("windows", W);
        }
    });
    return test::finish("lean linearSys verify krylov");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
