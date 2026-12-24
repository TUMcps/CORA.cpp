// test_lean_hybrid_resets - the reset algebra of the hybrid automata against the CORALean oracle
//
// Bit for bit at nearest, where both ends of the oracle's interval coefficients are CORA.cpp's
// numbers: linearReset.synchronize (the input matrix column by column through the sum of the
// offsets), eye and resolve, and transition.synchronize. A nonlinear reset is compared by its
// values: at points x, u the composed reset of CORA.cpp against the oracle's box over the boxes
// [x, x], [u, u], for expressions of sums, differences, products and quotients by a constant, and
// linearReset.nonlinearReset of resets without inputs.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@linearReset/eye.m
// ORACLE: hybridDynamics/@linearReset/nonlinearReset.m
// ORACLE: hybridDynamics/@linearReset/resolve.m
// ORACLE: hybridDynamics/@linearReset/synchronize.m
// ORACLE: hybridDynamics/@nonlinearReset/evaluate.m
// ORACLE: hybridDynamics/@nonlinearReset/lift.m
// ORACLE: hybridDynamics/@nonlinearReset/resolve.m
// ORACLE: hybridDynamics/@nonlinearReset/synchronize.m
// ORACLE: hybridDynamics/@transition/synchronize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The wire ----------------------------------------------------------------------------------------

/// The wire matrix of a tensor (a vector is a column).
Json aux_wire(const Tensor &T) { return lean::Tensor::from(T).to_json(); }

/// The oracle's matrix of a reply.
lean::Tensor aux_read(const Json &j) { return lean::Tensor::from_json(lean::dtype(), j); }

/// The reply to `op` with the members of `req`.
Json aux_ask(const char *op, Json req) {
    req.set("op", op).set("dtype", lean::dtype());
    return lean::call(req);
}

/// A list of indices.
Json aux_ints(const std::vector<int64_t> &v) {
    Json out = Json::array();
    for (const int64_t k : v) {
        out.push(k);
    }
    return out;
}

/// The indices 0 to n - 1.
std::vector<int64_t> aux_range(int64_t n) {
    std::vector<int64_t> out;
    out.reserve(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        out.push_back(i);
    }
    return out;
}

/// The trees of the expressions over n states.
Json aux_trees(const std::vector<Expr> &f, int64_t n) {
    Json out = Json::array();
    for (const Expr &e : f) {
        out.push(Json::parse(e.to_json(int(n), [](double x) { return lean::Tensor::encode(x); })));
    }
    return out;
}

/// The box [x, x].
Json aux_box(const Tensor &x) {
    return Json::object().set("inf", aux_wire(x)).set("sup", aux_wire(x));
}

/// Both ends of an interval reply against CORA.cpp's tensor.
void aux_check_both(const std::string &what, const Tensor &mine, const Json &box) {
    oracle::check(what + ".inf", mine, aux_read(box.at("inf")));
    oracle::check(what + ".sup", mine, aux_read(box.at("sup")));
}


// Linear resets -----------------------------------------------------------------------------------

/// The oracle's sum of the matrices W and offsets w with the identity on ids.
Json aux_sum(const std::vector<Tensor> &W, const std::vector<Tensor> &w,
             const std::vector<int64_t> &ids) {
    Json resets = Json::array();
    for (std::size_t i = 0; i < W.size(); ++i) {
        resets.push(Json::object().set("A", aux_wire(W[i])).set("c", aux_wire(w[i])));
    }
    return aux_ask("linearReset.synchronizeSound",
                   Json::object().set("resets", resets).set("idStates", aux_ints(ids)));
}

/// synchronize of one to four resets, with and without c and the identity; B column by column.
void aux_synchronize(oracle::Random &rnd) {
    for (const int k : {1, 2, 3, 4}) {
        for (const std::vector<int64_t> &ids : {std::vector<int64_t>{}, {0, 2}}) {
            std::vector<LinearReset> resets;
            std::vector<Tensor> W, w;
            for (int i = 0; i < k; ++i) {
                const Tensor A = rnd.matrix(3, 3), B = rnd.matrix(3, 2);
                const Tensor c = i == 1 ? Tensor::zeros({3}) : rnd.point(3);
                resets.emplace_back(A, B, i == 1 ? std::nullopt : std::optional<Tensor>(c));
                W.push_back(A);
                w.push_back(c);
            }
            const LinearReset s = LinearReset::synchronize(resets, ids);
            const Json reply = aux_sum(W, w, ids);
            aux_check_both("synchronize.A", s.A(), reply.at("A"));
            aux_check_both("synchronize.c", *s.c(), reply.at("c"));
            // a column of B is the offset of the sum of resets with that column as c
            for (int64_t j = 0; j < 2; ++j) {
                std::vector<Tensor> column;
                column.reserve(resets.size());
                for (const LinearReset &r : resets) {
                    column.push_back(r.B()->slice(1, j, j + 1).squeeze(1));
                }
                const std::vector<Tensor> none(resets.size(), Tensor::zeros({3, 3}));
                aux_check_both("synchronize.B", s.B()->slice(1, j, j + 1).squeeze(1),
                               aux_sum(none, column, {}).at("c"));
            }
        }
    }
}

/// eye: the oracle's sum of the zero reset with the identity on every state; B is zero.
void aux_eye(oracle::Random &) {
    for (const int64_t n : {1, 3, 7}) {
        const LinearReset e = LinearReset::eye(n, 2);
        const Json reply = aux_sum({Tensor::zeros({n, n})}, {Tensor::zeros({n})}, aux_range(n));
        aux_check_both("eye.A", e.A(), reply.at("A"));
        aux_check_both("eye.c", *e.c(), reply.at("c"));
        test::check(e.B() && e.B()->abs().sum().item() == 0, "eye: B zero");
    }
}

/// resolve: slots bound to the outputs of two components and to global inputs, several to one.
void aux_resolve(oracle::Random &rnd) {
    const std::vector<std::vector<std::vector<InputBind>>> cases{
        {{{-1, 1}, {1, 0}}, {{0, 1}, {-1, 0}}},
        {{{0, 0}}, {{1, 0}, {0, 1}, {-1, 2}}},
        {{{0, 0}, {1, 0}, {0, 1}}, {{-1, 0}, {-1, 0}, {-1, 0}, {0, 0}}},
        {{{0, 0}, {1, 0}}, {}}};
    for (const auto &binds : cases) {
        const std::vector<Tensor> outputs{rnd.matrix(2, 4), rnd.matrix(1, 4)};
        int64_t slots = 0;
        for (const auto &comp : binds) {
            slots += int64_t(comp.size());
        }
        const LinearReset r(rnd.matrix(4, 4), rnd.matrix(4, slots), rnd.point(4));
        // every component reads and writes all states
        Json components = Json::array();
        for (std::size_t i = 0; i < binds.size(); ++i) {
            Json list = Json::array();
            for (const InputBind &b : binds[i]) {
                list.push(Json::array().push(b.component).push(b.index));
            }
            components.push(Json::object()
                                .set("C", aux_wire(outputs[i]))
                                .set("stateBind", aux_ints(aux_range(4)))
                                .set("inputBinds", list));
        }
        const Json reply = aux_ask("linearReset.resolveSound", Json::object()
                                                                   .set("A", aux_wire(r.A()))
                                                                   .set("B", aux_wire(*r.B()))
                                                                   .set("c", aux_wire(*r.c()))
                                                                   .set("components", components));
        const LinearReset s = r.resolve(outputs, binds);
        aux_check_both("resolve.A", s.A(), reply.at("A"));
        aux_check_both("resolve.c", *s.c(), reply.at("c"));
        if (s.B()) {
            aux_check_both("resolve.B", *s.B(), reply.at("B"));
        }
    }
}

/// nonlinearReset of a linear reset without inputs, by its values at points.
void aux_nonlinear_of_linear(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 5}) {
        // a zero row and zero weights
        const Tensor A = rnd.matrix(3, n).multiply(Tensor::from_data({1, 0, 1}, {3, 1}));
        const Tensor c = rnd.point(3), x = rnd.point(n);
        const LinearReset r(A, std::nullopt, c);
        // the oracle takes a square matrix: more rows than states become zero columns
        const int64_t N = std::max<int64_t>(3, n);
        const Tensor square = Tensor::concat({A, Tensor::zeros({3, N - n})}, 1);
        const Tensor rows = Tensor::concat({square, Tensor::zeros({N - 3, N})}, 0);
        const Tensor offset = Tensor::concat({c, Tensor::zeros({N - 3})}, 0);
        const Tensor at = Tensor::concat({x, Tensor::zeros({N - n})}, 0);
        const Json reply = aux_ask("linearReset.nonlinearResetBox", Json::object()
                                                                        .set("A", aux_wire(rows))
                                                                        .set("c", aux_wire(offset))
                                                                        .set("X", aux_box(at)));
        const Tensor mine = r.nonlinear_reset().evaluate(x);
        for (const char *end : {"inf", "sup"}) {
            const lean::Tensor Y = aux_read(reply.at("Y").at(end));
            const std::vector<double> data = Y.gather().data();
            oracle::check("nonlinearReset", mine,
                          Tensor::from_data({data[0], data[1], data[2]}, {3}));
        }
    }
}


// Nonlinear resets --------------------------------------------------------------------------------

/// f(x, u) = (x0 u0 + x1 / 4, x1 x1 - 2.5 x0, c - x0 x1 u0) of two states and one input.
std::vector<Expr> aux_f(double c) {
    const Expr x0 = Expr::var(0), x1 = Expr::var(1), u = Expr::var(2);
    return {x0 * u + x1 / Expr(4.0), x1 * x1 - Expr(2.5) * x0, Expr(c) - x0 * x1 * u};
}

/// evaluate at points.
void aux_evaluate(oracle::Random &rnd) {
    const std::vector<Expr> f = aux_f(0.3);
    const NonlinearReset r(f, 2, 1);
    for (int k = 0; k < 8; ++k) {
        const Tensor x = rnd.point(2), u = rnd.point(1);
        const Json reply = aux_ask("nonlinearReset.evaluateBox", Json::object()
                                                                     .set("n", 2)
                                                                     .set("m", 1)
                                                                     .set("f", aux_trees(f, 2))
                                                                     .set("X", aux_box(x))
                                                                     .set("U", aux_box(u)));
        aux_check_both("evaluate", r.evaluate(x, u), reply.at("Y"));
    }
}

/// lift into a space of four states and two inputs, with and without the identity.
void aux_lift(oracle::Random &rnd) {
    const Expr x0 = Expr::var(0), x1 = Expr::var(1), u = Expr::var(2);
    const std::vector<Expr> f{x0 * u + x1 / Expr(4.0), x1 * x1 - Expr(2.5) * x0};
    for (const bool identity : {true, false}) {
        const Tensor x = rnd.point(4), v = rnd.point(2);
        Json req = Json::object().set("f", aux_trees(f, 2)).set("N", 4).set("M", 2);
        req.set("stateBind", aux_ints({2, 0})).set("inputBind", aux_ints({1}));
        req.set("identity", identity).set("X", aux_box(x)).set("U", aux_box(v));
        const NonlinearReset lifted = NonlinearReset(f, 2, 1).lift(4, 2, {2, 0}, {1}, identity);
        aux_check_both("lift", lifted.evaluate(x, v),
                       aux_ask("nonlinearReset.liftBox", req).at("Y"));
    }
}

/// synchronize of one to four resets, with and without identity states.
void aux_synchronize_nonlinear(oracle::Random &rnd) {
    for (const int k : {1, 2, 3, 4}) {
        for (const std::vector<int64_t> &ids : {std::vector<int64_t>{}, {1}}) {
            std::vector<NonlinearReset> resets;
            Json trees = Json::array();
            for (int i = 0; i < k; ++i) {
                const std::vector<Expr> f = aux_f(rnd.uniform(-2.0, 2.0));
                // three states, the third one unread
                const std::vector<Expr> g =
                    tensor::substitute(f, {Expr::var(0), Expr::var(1), Expr::var(3)});
                resets.emplace_back(g, 3, 1);
                trees.push(aux_trees(g, 3));
            }
            const Tensor x = rnd.point(3), u = rnd.point(1);
            Json req = Json::object().set("n", 3).set("m", 1).set("resets", trees);
            req.set("idStates", aux_ints(ids)).set("X", aux_box(x)).set("U", aux_box(u));
            aux_check_both("synchronize", NonlinearReset::synchronize(resets, ids).evaluate(x, u),
                           aux_ask("nonlinearReset.synchronizeBox", req).at("Y"));
        }
    }
}

/// resolve: three slots, a global input and the outputs of two components on three states.
void aux_resolve_nonlinear(oracle::Random &rnd) {
    const Expr z0 = Expr::var(0), z1 = Expr::var(1), z2 = Expr::var(2), s0 = Expr::var(3),
               s1 = Expr::var(4), s2 = Expr::var(5);
    const std::vector<Expr> f{z0 * s0 + s1, z1 - s2, z2 * s1};
    const std::vector<std::vector<Expr>> y{{Expr(0.5) * z2}, {z0 + z1, z1 * z1}};
    const std::vector<std::vector<InputBind>> binds{{{1, 1}, {-1, 0}}, {{0, 0}}};
    // every component reads and writes all states
    Json components = Json::array();
    for (std::size_t i = 0; i < binds.size(); ++i) {
        Json list = Json::array();
        for (const InputBind &b : binds[i]) {
            list.push(Json::array().push(b.component).push(b.index));
        }
        components.push(Json::object()
                            .set("h", aux_trees(y[i], 3))
                            .set("stateBind", aux_ints(aux_range(3)))
                            .set("inputBinds", list));
    }
    const NonlinearReset r = NonlinearReset(f, 3, 3).resolve(y, binds);
    for (int k = 0; k < 4; ++k) {
        const Tensor x = rnd.point(3), u = rnd.point(1);
        Json req = Json::object().set("n", 3).set("f", aux_trees(f, 3));
        req.set("components", components).set("X", aux_box(x)).set("U", aux_box(u));
        aux_check_both("resolve", r.evaluate(x, u),
                       aux_ask("nonlinearReset.resolveBox", req).at("Y"));
    }
}


// Transitions -------------------------------------------------------------------------------------

/// synchronize of one to three transitions with linear resets without inputs: the guard and the
/// sum of the resets; the target is the caller's.
void aux_transitions(oracle::Random &rnd) {
    for (const int k : {1, 2, 3}) {
        std::vector<Transition> transitions;
        Json list = Json::array();
        for (int i = 0; i < k; ++i) {
            const Polytope guard(rnd.matrix(2, 3), rnd.point(2).abs() + 1.0);
            const LinearReset r(rnd.matrix(3, 3), std::nullopt, rnd.point(3));
            transitions.emplace_back(guard, r, 0, "go");
            list.push(Json::object()
                          .set("guard", lean::Polytope(guard).to_json())
                          .set("A", aux_wire(r.A()))
                          .set("c", aux_wire(*r.c()))
                          .set("target", 0)
                          .set("component", i));
        }
        // the joint jump with state 1 kept: the guards and the sum of the resets
        Json req = Json::object().set("n", 3).set("transitions", list);
        req.set("idStates", aux_ints({1})).set("locID", aux_ints({0, 0, 0}));
        const Json reply = aux_ask("transition.synchronizeSound", req);
        const Transition s = Transition::synchronize(transitions, {1}, 0);
        const auto &r = std::get<LinearReset>(s.reset());
        aux_check_both("jump.A", r.A(), reply.at("A"));
        aux_check_both("jump.c", *r.c(), reply.at("c"));
        const Polytope &guard = std::get<Polytope>(s.guard());
        oracle::check("guard.A", guard.A(), aux_read(reply.at("guard").at("A")));
        oracle::check("guard.b", guard.b(), aux_read(reply.at("guard").at("b")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearReset.synchronizeSound", aux_synchronize);
    oracle::run("linearReset.synchronizeSound", aux_eye);
    oracle::run("linearReset.resolveSound", aux_resolve);
    oracle::run("linearReset.nonlinearResetBox", aux_nonlinear_of_linear);
    oracle::run("nonlinearReset.evaluateBox", aux_evaluate);
    oracle::run("nonlinearReset.liftBox", aux_lift);
    oracle::run("nonlinearReset.synchronizeBox", aux_synchronize_nonlinear);
    oracle::run("nonlinearReset.resolveBox", aux_resolve_nonlinear);
    oracle::run("transition.synchronizeSound", aux_transitions);
    return test::finish("lean hybrid resets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
