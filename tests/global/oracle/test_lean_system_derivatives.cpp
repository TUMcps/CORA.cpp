// test_lean_system_derivatives - the derivatives of NonlinearSys and NonlinDASys against the oracle
//
// The Jacobian and Hessian expressions the constructor takes (aux_derivatives) and the third
// derivatives (third_order_enclosure), against the oracle's global.expr with `system`
// (ExprSystemFloat.lean). They are then evaluated, bit for bit at nearest, by:
// dynamics (one point and a batch), jacobian, hessian, enclosure, hessian_enclosure and
// third_order_enclosure. The systems are van der Pol, a pendulum with an input, and a system of
// three states with an input, products, a quotient and exp. NonlinDASys (the Jacobian of (f, g)
// at once, the Hessian on first use) by dynamics, constraints (one point and a batch), jacobian and
// hessian_enclosure, on two systems of states, algebraic variables and an input. A zero agrees up
// to its sign and a NaN up to its payload (the wire carries neither).

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/nonlinearSys/derivative_evaluation
// ORACLE: coracpp/nonlinDASys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::NonlinDASys;
using cora::dynamics::NonlinearSys;
using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::Range;
using test::expr::Program;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The values agree: the same bits, a zero up to its sign, a NaN up to its payload.
void aux_same(const std::string &what, const std::vector<double> &mine,
              const std::vector<double> &lean) {
    bool same = mine.size() == lean.size();
    for (std::size_t i = 0; same && i < mine.size(); ++i) {
        same = (std::isnan(mine[i]) && std::isnan(lean[i])) || (mine[i] == 0 && lean[i] == 0) ||
               oracle::agree_value(mine[i], lean[i]);
    }
    test::check(same, what + ": exactly the oracle's values");
}

/// A list of the indices first, first + 1, ..., first + count - 1.
Json aux_ids(int first, int count) {
    Json ids = Json::array();
    for (int k = 0; k < count; ++k) {
        ids.push(first + k);
    }
    return ids;
}

/// The nonzero ranges of CORA.cpp and of the oracle agree, and so do the zeros.
void aux_check_nonzero(const std::string &what, const std::vector<std::optional<Range>> &mine,
                       const Json &theirs) {
    test::check(theirs.at("raised").is_null(), what + ": the oracle encloses");
    if (!theirs.at("raised").is_null()) {
        return;
    }
    const Json &ranges = theirs.at("ranges");
    test::check(mine.size() == ranges.size(), what + ": as many entries");
    for (std::size_t k = 0; k < mine.size() && k < ranges.size(); ++k) {
        const Json &r = ranges[k];
        test::check(mine[k].has_value() == !r.is_null(), what + ": the same zeros");
        if (mine[k] && !r.is_null()) {
            aux_same(what + " lo", mine[k]->lo.data(), cora::lean::read_scalars(r.at("lo")));
            aux_same(what + " hi", mine[k]->hi.data(), cora::lean::read_scalars(r.at("hi")));
        }
    }
}

/// The system of the steps `f` of p (n states, m inputs) against the oracle at two points and one
/// box of z = (x, u).
void aux_compare(const std::string &name, const Program &p, const std::vector<int> &f, int n, int m,
                 oracle::Random &rnd, double lo, double hi, double width) {
    const int d = n + m, r = int(f.size()), P = int(p.built.size());
    // 1. CORA.cpp's system: its variables are the program's var(0..d-1)
    const NonlinearSys sys(
        [&](const std::vector<Expr> &, const std::vector<Expr> &) {
            std::vector<Expr> out;
            out.reserve(f.size());
            for (const int k : f) {
                out.push_back(p.at(k));
            }
            return out;
        },
        n, m);
    // 2. the points and the box of z
    std::vector<std::vector<double>> points(2, std::vector<double>(std::size_t(d)));
    std::vector<double> blo(static_cast<std::size_t>(d)), bhi(static_cast<std::size_t>(d));
    for (auto &pt : points) {
        for (double &v : pt) {
            v = rnd.uniform(lo, hi);
        }
    }
    for (std::size_t i = 0; i < std::size_t(d); ++i) {
        blo[i] = rnd.uniform(lo, hi - width);
        bhi[i] = blo[i] + rnd.uniform(0.0, width);
    }
    // 3. the request: the program, its derivatives, the matrices and the nonzero entries
    Json pts = Json::array(), fs = Json::array(), mats = Json::array();
    for (const auto &pt : points) {
        pts.push(cora::lean::wire_scalars(pt));
    }
    // the components, then the steps of the Jacobian and of each Hessian
    for (const int k : f) {
        fs.push(k);
    }
    const int jac = P, hess = P + r * d, third = hess + r * d * d;
    mats.push(Json::object()
                  .set("exprs", aux_ids(jac, r * d))
                  .set("first", 0)
                  .set("rows", r)
                  .set("cols", d));
    for (int i = 0; i < r; ++i) {
        mats.push(Json::object()
                      .set("exprs", aux_ids(hess, r * d * d))
                      .set("first", i * d * d)
                      .set("rows", d)
                      .set("cols", d));
    }
    // the whole request
    Json request = Json::object();
    request.set("op", "global.expr")
        .set("dtype", cora::lean::dtype())
        .set("program", p.steps)
        .set("system", Json::object().set("f", fs).set("d", d).set("third", true))
        .set("points", pts)
        .set("boxes", Json::array().push(Json::object()
                                             .set("lo", cora::lean::wire_scalars(blo))
                                             .set("hi", cora::lean::wire_scalars(bhi))))
        .set("matrix", mats)
        .set("nonzero",
             Json::array().push(aux_ids(hess, r * d * d)).push(aux_ids(third, r * d * d * d)));
    const Json reply = cora::lean::call(request);
    // 4. the values at each point: dynamics, the Jacobians, the Hessians
    Tensor xs, us;
    for (std::size_t q = 0; q < points.size(); ++q) {
        const std::string at = name + " point " + std::to_string(q);
        const std::vector<double> &z = points[q];
        const Tensor x = Tensor::from_data(std::vector<double>(z.begin(), z.begin() + n), {n});
        const std::optional<Tensor> u =
            m == 0 ? std::nullopt
                   : std::optional<Tensor>(
                         Tensor::from_data(std::vector<double>(z.begin() + n, z.end()), {m}));
        std::vector<double> fv;
        fv.reserve(f.size());
        for (const int k : f) {
            fv.push_back(cora::lean::read_scalars(reply.at("values")[std::size_t(k)].at("v"))[q]);
        }
        aux_same(at + " dynamics", sys.dynamics(x, u).data(), fv);
        // the Jacobian (r x d): A's row, then B's
        const cora::dynamics::Jacobians J = sys.jacobian(x, u);
        std::vector<double> mine;
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < n; ++j) {
                mine.push_back(J.x.data()[std::size_t(i) * std::size_t(n) + std::size_t(j)]);
            }
            for (int j = 0; j < m; ++j) {
                mine.push_back(J.u.data()[std::size_t(i) * std::size_t(m) + std::size_t(j)]);
            }
        }
        const Json &matrices = reply.at("matrices");
        aux_same(at + " jacobian", mine, cora::lean::read_scalars(matrices[0].at("m")[q]));
        const std::vector<Tensor> H = sys.hessian(x, u);
        for (int i = 0; i < r; ++i) {
            aux_same(at + " hessian " + std::to_string(i), H[std::size_t(i)].data(),
                     cora::lean::read_scalars(matrices[std::size_t(i) + 1].at("m")[q]));
        }
    }
    // 5. the dynamics of both points as a batch (N, n)
    std::vector<double> X, U, F;
    for (const std::vector<double> &pt : points) {
        X.insert(X.end(), pt.begin(), pt.begin() + n);
        U.insert(U.end(), pt.begin() + n, pt.end());
    }
    for (std::size_t q = 0; q < points.size(); ++q) {
        for (const int k : f) {
            F.push_back(cora::lean::read_scalars(reply.at("values")[std::size_t(k)].at("v"))[q]);
        }
    }
    const int64_t N = int64_t(points.size());
    aux_same(
        name + " dynamics of a batch",
        sys.dynamics(Tensor::from_data(X, {N, n}),
                     m == 0 ? std::nullopt : std::optional<Tensor>(Tensor::from_data(U, {N, m})))
            .data(),
        F);
    // 6. the ranges over the box: f, the Hessian, the third derivatives
    const Range bx(Tensor::from_data(std::vector<double>(blo.begin(), blo.begin() + n), {n, 1}),
                   Tensor::from_data(std::vector<double>(bhi.begin(), bhi.begin() + n), {n, 1}));
    const std::optional<Range> bu =
        m == 0 ? std::nullopt
               : std::optional<Range>(Range(
                     Tensor::from_data(std::vector<double>(blo.begin() + n, blo.end()), {m, 1}),
                     Tensor::from_data(std::vector<double>(bhi.begin() + n, bhi.end()), {m, 1})));
    const Range E = sys.enclosure(bx, bu);
    std::vector<double> elo, ehi;
    for (const int k : f) {
        const Json &box = reply.at("ranges")[std::size_t(k)].at("box");
        elo.push_back(cora::lean::read_scalars(box.at("lo"))[0]);
        ehi.push_back(cora::lean::read_scalars(box.at("hi"))[0]);
    }
    aux_same(name + " enclosure lo", E.lo.data(), elo);
    aux_same(name + " enclosure hi", E.hi.data(), ehi);
    aux_check_nonzero(name + " hessian enclosure", sys.hessian_enclosure(bx, bu),
                      reply.at("nonzero")[0]);
    aux_check_nonzero(name + " third order enclosure", sys.third_order_enclosure(bx, bu),
                      reply.at("nonzero")[1]);
}

/// The points' entries `from` to `to` of every point, as rows (N, to - from), or one vector.
Tensor aux_part(const std::vector<std::vector<double>> &points, int from, int to, bool batch) {
    std::vector<double> data;
    for (const auto &pt : points) {
        data.insert(data.end(), pt.begin() + from, pt.begin() + to);
    }
    return batch ? Tensor::from_data(data, {int64_t(points.size()), to - from})
                 : Tensor::from_data(data, {to - from});
}

/// The box's entries `from` to `to` as a range (to - from, 1).
Range aux_box(const std::vector<double> &lo, const std::vector<double> &hi, int from, int to) {
    return {
        Tensor::from_data(std::vector<double>(lo.begin() + from, lo.begin() + to), {to - from, 1}),
        Tensor::from_data(std::vector<double>(hi.begin() + from, hi.begin() + to), {to - from, 1})};
}

/// The DAE of the steps f (n) and g (p) of p (n states, p algebraic variables, m inputs) against
/// the oracle at two points and one box of z = (x, y, u).
void aux_compare_dae(const std::string &name, const Program &prog, const std::vector<int> &f,
                     const std::vector<int> &g, int n, int p, int m, oracle::Random &rnd, double lo,
                     double hi, double width) {
    const int d = n + p + m, rows = n + p, P = int(prog.built.size());
    // 1. CORA.cpp's system: its variables are the program's var(0..d-1)
    const auto pick = [&](const std::vector<int> &ids) {
        return [&prog, ids](const std::vector<Expr> &, const std::vector<Expr> &,
                            const std::vector<Expr> &) {
            std::vector<Expr> out;
            out.reserve(ids.size());
            for (const int k : ids) {
                out.push_back(prog.at(k));
            }
            return out;
        };
    };
    const NonlinDASys sys(pick(f), pick(g), n, m, p);
    // 2. the points and the box of z
    std::vector<std::vector<double>> points(2, std::vector<double>(static_cast<std::size_t>(d)));
    std::vector<double> blo(static_cast<std::size_t>(d)), bhi(static_cast<std::size_t>(d));
    for (auto &pt : points) {
        for (double &v : pt) {
            v = rnd.uniform(lo, hi);
        }
    }
    for (std::size_t i = 0; i < std::size_t(d); ++i) {
        blo[i] = rnd.uniform(lo, hi - width);
        bhi[i] = blo[i] + rnd.uniform(0.0, width);
    }
    // 3. the request: the program, the derivatives in the DAE's order, the Jacobian, the Hessian
    Json pts = Json::array(), fs = Json::array();
    for (const auto &pt : points) {
        pts.push(cora::lean::wire_scalars(pt));
    }
    // the rows of f, then those of g
    for (const std::vector<int> *ids : {&f, &g}) {
        for (const int k : *ids) {
            fs.push(k);
        }
    }
    // the whole request
    Json request = Json::object();
    request.set("op", "global.expr")
        .set("dtype", cora::lean::dtype())
        .set("program", prog.steps)
        .set("system", Json::object().set("f", fs).set("d", d).set("dae", true))
        .set("points", pts)
        .set("boxes", Json::array().push(Json::object()
                                             .set("lo", cora::lean::wire_scalars(blo))
                                             .set("hi", cora::lean::wire_scalars(bhi))))
        .set("matrix", Json::object()
                           .set("exprs", aux_ids(P, rows * d))
                           .set("first", 0)
                           .set("rows", rows)
                           .set("cols", d))
        .set("nonzero", aux_ids(P + rows * d, rows * d * d));
    const Json reply = cora::lean::call(request);
    // the oracle's values of the steps at point q (all points if q < 0)
    const auto values = [&](const std::vector<int> &ids, int q) {
        std::vector<double> out;
        for (std::size_t t = 0; t < points.size(); ++t) {
            for (const int k : ids) {
                if (q < 0 || int(t) == q) {
                    out.push_back(
                        cora::lean::read_scalars(reply.at("values")[std::size_t(k)].at("v"))[t]);
                }
            }
        }
        return out;
    };
    // 4. f, g and the Jacobians at each point; the blocks of a row in z's order (x, y, u)
    for (std::size_t q = 0; q < points.size(); ++q) {
        const std::string at = name + " point " + std::to_string(q);
        const Tensor x = aux_part({points[q]}, 0, n, false),
                     y = aux_part({points[q]}, n, n + p, false),
                     u = aux_part({points[q]}, n + p, d, false);
        aux_same(at + " dynamics", sys.dynamics(x, y, u).data(), values(f, int(q)));
        aux_same(at + " constraints", sys.constraints(x, y, u).data(), values(g, int(q)));
        const auto [Jf, Jg] = sys.jacobian(x, y, u);
        std::vector<double> mine;
        for (const cora::dynamics::Jacobians *J : {&Jf, &Jg}) {
            const int64_t r = J->x.shape()[0];
            for (int64_t i = 0; i < r; ++i) {
                for (const Tensor *B : {&J->x, &J->y, &J->u}) {
                    const int64_t c = B->shape()[1];
                    for (int64_t j = 0; j < c; ++j) {
                        mine.push_back(B->data()[std::size_t(i * c + j)]);
                    }
                }
            }
        }
        aux_same(at + " jacobian", mine, cora::lean::read_scalars(reply.at("matrices").at("m")[q]));
    }
    // 5. both points as a batch
    const Tensor X = aux_part(points, 0, n, true), Y = aux_part(points, n, n + p, true),
                 U = aux_part(points, n + p, d, true);
    aux_same(name + " dynamics of a batch", sys.dynamics(X, Y, U).data(), values(f, -1));
    aux_same(name + " constraints of a batch", sys.constraints(X, Y, U).data(), values(g, -1));
    // 6. the Hessians of f and then of g over the box
    const auto [Hf, Hg] = sys.hessian_enclosure(
        aux_box(blo, bhi, 0, n), aux_box(blo, bhi, n, n + p), aux_box(blo, bhi, n + p, d));
    std::vector<std::optional<Range>> all(Hf.begin(), Hf.end());
    all.insert(all.end(), Hg.begin(), Hg.end());
    aux_check_nonzero(name + " hessian enclosure", all, reply.at("nonzero"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.expr", [](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return; // the values are compared on lean
        }
        // 1. van der Pol: x1' = x2, x2' = mu (1 - x1^2) x2 - x1
        {
            Program p;
            const int x1 = p.var(0), x2 = p.var(1), mu = p.c(1.5), one = p.c(1.0);
            const int f2 = p.minus(p.times(p.times(mu, p.minus(one, p.pow(x1, 2))), x2), x1);
            aux_compare("van der Pol", p, {x2, f2}, 2, 0, rnd, -2.0, 2.0, 0.5);
        }
        // 2. a pendulum with friction and an input
        {
            Program p;
            const int th = p.var(0), w = p.var(1), u = p.var(2);
            const int g = p.c(9.81), l = p.c(0.7), d = p.c(0.25);
            const int f2 = p.plus(
                p.minus(p.neg(p.rdivide(p.times(g, p.fn(ExprOp::sin, th)), l)), p.times(d, w)),
                p.times(p.fn(ExprOp::cos, th), u));
            aux_compare("pendulum", p, {w, f2}, 2, 1, rnd, -3.0, 3.0, 1.0);
        }
        // 3. three states and an input: products, a quotient by a state, exp
        {
            Program p;
            const int a = p.var(0), b = p.var(1), c = p.var(2), u = p.var(3);
            const int f1 = p.minus(p.times(a, b), p.times(p.c(0.5), c));
            const int f2 = p.plus(p.rdivide(p.times(b, u), p.plus(a, p.c(3.0))), p.pow(c, 3));
            const int f3 = p.times(p.fn(ExprOp::exp, p.times(p.c(-0.2), a)), p.minus(b, u));
            aux_compare("three states", p, {f1, f2, f3}, 3, 1, rnd, -1.0, 1.0, 0.4);
        }
        // 4. a DAE: x' = -x + y u, 0 = y^2 + x y - u (one state, one algebraic variable)
        {
            Program p;
            const int x = p.var(0), y = p.var(1), u = p.var(2);
            const int f1 = p.plus(p.neg(x), p.times(y, u));
            const int g1 = p.minus(p.plus(p.pow(y, 2), p.times(x, y)), u);
            aux_compare_dae("DAE 1+1", p, {f1}, {g1}, 1, 1, 1, rnd, 0.2, 1.5, 0.4);
        }
        // 5. two states, two algebraic variables: sin, a quotient, exp
        {
            Program p;
            const int x1 = p.var(0), x2 = p.var(1), y1 = p.var(2), y2 = p.var(3), u = p.var(4);
            const int f1 = p.minus(x2, p.times(p.c(0.3), p.fn(ExprOp::sin, y1)));
            const int f2 = p.plus(p.rdivide(y2, p.plus(x1, p.c(2.0))), u);
            const int g1 = p.minus(y1, p.times(x1, x2));
            const int g2 = p.minus(p.fn(ExprOp::exp, p.times(p.c(0.1), y2)), p.plus(x2, u));
            aux_compare_dae("DAE 2+2", p, {f1, f2}, {g1, g2}, 2, 2, 1, rnd, -1.0, 1.0, 0.5);
        }
    });
    return test::finish("lean system derivatives");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
