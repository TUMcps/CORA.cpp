// test_lean_level_set_intersect - LevelSet::intersect against the CORALean oracle
//
// The oracle's levelSet.intersect (LevelSet.intersectFloat, intersect.cpp's order at nearest), bit
// for bit: empty, the box (a flat or coarse expansion) or the polynomial zonotope that solves
// f = 0 for the state of the largest partial derivative (its center, dependent and independent
// generators, exponents), and the point of a set without extent. The oracle's inputs are the
// values of the level set's function, which the expression rows certify: f at the point, the box
// that tighten_domain contracts to the level set, and f, its gradient and Hessian at the box's
// center and its third derivatives over the box (Expr::eval_tensor and Expr::enclose, as
// intersect.cpp takes them), and the repository tolerance. Parabolas, circles on random boxes,
// cubic surfaces in three states, a flat equation, a missed circle and points on and off a line.
// intersect.cpp computes in doubles, so it runs on the host backend; a point's generators are at
// most two (their sum is then the same in any order). A zero is compared as +0.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@levelSet/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/oracle/level_set.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/level_set/level_set_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The values of f that intersect takes at the center of the box and over it.
void aux_derivatives(const LevelSet &ls, const Interval &box, lean::LevelSetIntersectIn &in) {
    const auto n = std::size_t(ls.dim());
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    // the expressions f_i, f_ij and f_ijk
    std::vector<Expr> grad, hess, third;
    for (std::size_t i = 0; i < n; ++i) {
        grad.push_back(ls.gradient(0, int64_t(i)));
    }
    for (std::size_t i = 0; i < n * n; ++i) {
        hess.push_back(grad[i / n].diff(int(i % n)));
    }
    for (std::size_t i = 0; i < n * n * n; ++i) {
        third.push_back(hess[i % (n * n)].diff(int(i / (n * n))));
    }
    // the center, a scalar per state, and the box
    std::vector<Tensor> at;
    std::vector<Range> ranges;
    for (std::size_t i = 0; i < n; ++i) {
        at.push_back(Tensor::like(box.inf(), {0.5 * (lo[i] + hi[i])}, {1, 1}));
        ranges.emplace_back(Tensor::like(box.inf(), {lo[i]}, {1, 1}),
                            Tensor::like(box.inf(), {hi[i]}, {1, 1}));
    }
    in.f = Expr::eval_tensor(ls.equations(), at).front().item();
    std::vector<double> g, h, tlo, thi;
    for (const Tensor &v : Expr::eval_tensor(grad, at)) {
        g.push_back(v.item());
    }
    for (const Tensor &v : Expr::eval_tensor(hess, at)) {
        h.push_back(v.item());
    }
    for (const Range &r : Expr::enclose(third, ranges)) {
        tlo.push_back(r.lo.item());
        thi.push_back(r.hi.item());
    }
    const auto m = int64_t(n);
    in.grad = Tensor::like(box.inf(), g, {m});
    in.hess = Tensor::like(box.inf(), h, {m, m});
    in.third_lo = Tensor::like(box.inf(), tlo, {m * m, m});
    in.third_hi = Tensor::like(box.inf(), thi, {m * m, m});
}

/// Whether two tensors agree bit for bit, a zero as +0.
bool aux_same(const std::string &what, const Tensor &a, const Tensor &b) {
    return oracle::agree(what, a + 0.0, b + 0.0);
}

/// intersect of the set against the oracle from the values it takes.
void aux_compare(const std::string &what, const LevelSet &ls, const PolyZonotope &S, bool point) {
    const std::optional<PolyZonotope> mine = ls.intersect(S);
    // the inputs: the point and f there, or the contracted box and f's derivatives
    const int64_t n = ls.dim();
    lean::LevelSetIntersectIn in;
    in.point = point;
    in.c0 = S.center();
    in.gens = S.generators();
    in.tol = resolve_tol(std::nullopt);
    in.grad = S.center().zeros_like({n});
    in.hess = in.third_lo = in.third_hi = S.center().zeros_like({0, n});
    if (point) {
        in.g = ls.fun_han(S.center() + S.generators().sum(-2)).item();
    } else if (const std::optional<Interval> box = ls.tighten_domain(S.interval())) {
        in.box = std::make_pair(box->inf(), box->sup());
        aux_derivatives(ls, *box, in);
    }
    const lean::LevelSetIntersectOut theirs = lean::level_set_intersect(in);
    // empty, the box, or the set in its parts
    test::check(mine.has_value() == !theirs.empty, what + ": empty");
    if (!mine || theirs.empty) {
        return;
    }
    // the box as a polynomial zonotope, or the oracle's set
    Tensor c = theirs.c, G = theirs.G;
    if (theirs.is_box) {
        const PolyZonotope expected{Interval(theirs.lo, theirs.hi)};
        c = expected.center();
        G = expected.generators();
    }
    test::check(
        aux_same(what + ": c", mine->center(), c) &&
            aux_same(what + ": G", mine->generators(), G.reshape(mine->generators().shape())),
        what + ": the center and the dependent generators");
    if (!theirs.is_box && !point) {
        test::check(aux_same(what + ": GI", mine->independent_generators(), theirs.GI) &&
                        mine->exponents() == theirs.E,
                    what + ": the independent generators and the exponents");
    }
}

/// The set of a point with dependent generators of zero exponents (no extent).
PolyZonotope aux_point(const std::vector<double> &c, const std::vector<std::vector<double>> &gens) {
    const auto n = int64_t(c.size()), h = int64_t(gens.size());
    if (h == 0) {
        return PolyZonotope(Zonotope(test::vec(c), Tensor::zeros({0, n})));
    }
    std::vector<double> G;
    Exponents E;
    for (const std::vector<double> &g : gens) {
        G.insert(G.end(), g.begin(), g.end());
        E.emplace_back(1, 0);
    }
    return {test::vec(c), Tensor::from_data(G, {h, n}), Tensor::zeros({0, n}), E, {1}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::string host = backend().name();
    oracle::run("levelSet.intersect", [&](oracle::Random &) {
        if (oracle::pass() != "lean" || host == "lean") {
            return;
        }
        // intersect computes in doubles: the values on the host backend
        const BackendScope on_host(host);
        const Expr x1 = Expr::var(0), x2 = Expr::var(1), x3 = Expr::var(2);
        // parabolas, either sign: the set that solves for x2
        const PolyZonotope wide(test::box({-1, -2}, {1, 2}));
        aux_compare("parabola", LevelSet(x2 + x1 * x1, 2, CompOp::eq), wide, false);
        aux_compare("flipped", LevelSet(-(x2 + x1 * x1), 2, CompOp::eq), wide, false);
        aux_compare("tilted", LevelSet(x2 - 0.3 * x1 * x1 + 0.7 * x1 - 0.1, 2, CompOp::eq),
                    PolyZonotope(test::box({-0.5, -1}, {0.75, 1.5})), false);
        // circles on random boxes: sets and boxes
        Rng rng(17);
        for (int k = 0; k < 8; ++k) {
            std::vector<double> p(3);
            rng.uniform(p.data(), 3, 0.5, 1.5);
            const LevelSet circle(test::circle(1.0, 1.0, 0.3 * p[2]), 2, CompOp::eq);
            aux_compare("circle " + std::to_string(k), circle,
                        PolyZonotope(test::box({p[0] - 0.5, p[1] - 0.5}, {p[0] + 0.5, p[1] + 0.5})),
                        false);
        }
        // cubic surfaces in three states: third derivatives, the cross terms
        const LevelSet cubic(x1 * x1 * x1 + x2 * x3 - 2.0 * x3 + 0.5 * x1 * x2 + 0.25, 3,
                             CompOp::eq);
        aux_compare("cubic", cubic, PolyZonotope(test::box({-0.5, -0.25, -1}, {0.5, 0.75, 1})),
                    false);
        aux_compare("cubic, wide", cubic, PolyZonotope(test::box({-2, -2, -2}, {2, 1, 3})), false);
        // a flat equation, a circle that misses the box
        aux_compare("flat", LevelSet(pow(x1, 2) - 1.0, 1, CompOp::eq),
                    PolyZonotope(test::box({-1}, {1})), false);
        aux_compare("missed", LevelSet(test::circle(0, 0, 1), 2, CompOp::eq),
                    PolyZonotope(test::box({3, 3}, {4, 4})), false);
        // points on and off a line, with and without generators of no extent
        const LevelSet line(x1 - 1.0, 2, CompOp::eq);
        aux_compare("on the line", line, aux_point({1.0, 0.0}, {}), true);
        aux_compare("off the line", line, aux_point({2.0, 0.0}, {}), true);
        aux_compare("on, generators", line, aux_point({0.75, 0.5}, {{0.125, 1}, {0.125, -2}}),
                    true);
        aux_compare("below, generators", line, aux_point({0.25, 0.5}, {{0.125, 1}}), true);
    });
    return test::finish("LevelSet::intersect against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
