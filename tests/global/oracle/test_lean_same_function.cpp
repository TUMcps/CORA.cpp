// test_lean_same_function - nonlinear systems, resets and level sets that are proved to be equal
//
// Two functions are equal only with a proof: node by node, multiplied out over the rationals, or
// operation by operation, their numbers up to the tolerance. The verdicts are those of CORALean's
// DynExpr.sameFunction (sameFunction_within; at tolerance 0 sameFunction_eval); a level set is
// compared, and freed of a redundant constraint, by LevelSet.isequalTrees (isequalTrees_exact) and
// compactTrees (compactTrees_exact) at tolerance 0.
//
// See also: NonlinearSys::isequal, NonlinearReset::isequal, LevelSet::isequal, LevelSet::compact

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/isequal.m [one-sided]
// ORACLE: contDynamics/@nonlinearSys/eq.m [one-sided]
// ORACLE: contDynamics/@nonlinearSys/ne.m [one-sided]
// ORACLE: hybridDynamics/@nonlinearReset/isequal.m [one-sided]
// ORACLE: hybridDynamics/@nonlinearReset/eq.m [one-sided]
// ORACLE: hybridDynamics/@nonlinearReset/ne.m [one-sided]
// ORACLE: contSet/@levelSet/isequal.m [one-sided]
// ORACLE: contSet/@levelSet/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/set.h"
#include "expr_program.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using cora::tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The wire ----------------------------------------------------------------------------------------

/// The trees of the expressions over n states.
Json aux_trees(const std::vector<Expr> &f, int64_t n) {
    Json out = Json::array();
    for (const Expr &e : f) {
        out.push(Json::parse(e.to_json(int(n), [](double x) { return lean::Tensor::encode(x); })));
    }
    return out;
}

/// The reply to `op` with the members of `req`.
Json aux_ask(const std::string &op, Json req) {
    req.set("op", op).set("dtype", lean::dtype());
    return lean::call(req);
}

Json aux_ops(const LevelSet &S) {
    Json out = Json::array();
    for (const CompOp op : S.comp_ops()) {
        out.push(Json(op == CompOp::le ? "le" : op == CompOp::lt ? "lt" : "eq"));
    }
    return out;
}


// The comparisons ---------------------------------------------------------------------------------

/// How many verdicts were true and false, over all cases.
int count_true = 0, count_false = 0;

void aux_same(const std::string &what, bool mine, const Json &reply) {
    const bool theirs = reply.at("value").boolean;
    test::check(mine == theirs, what + ": " + std::to_string(mine) + " against the oracle's");
    (theirs ? count_true : count_false) += 1;
}

/// Two lists of functions of two states and one input, as systems and as resets,
/// at the tolerance, == and != where it is the default one.
void aux_functions(const std::string &what, const std::vector<Expr> &f, const std::vector<Expr> &g,
                   double tol) {
    const bool by_default = tol == resolve_tol(std::nullopt);
    const auto ask = [&](const std::string &op) {
        return aux_ask(op, Json::object()
                               .set("n", 2)
                               .set("m", 1)
                               .set("tol", lean::wire_scalar(tol))
                               .set("f", aux_trees(f, 2))
                               .set("g", aux_trees(g, 2)));
    };
    const NonlinearReset r(f, 2, 1), s(g, 2, 1);
    const Json resets = ask("nonlinearReset.isequalExact");
    aux_same(what + ", resets", r.isequal(s, tol), resets);
    if (by_default) {
        aux_same(what + ", resets ==", r == s, resets);
        aux_same(what + ", resets !=", !(r != s), resets);
    }
    // a system has a function per state
    if (f.size() != 2 || g.size() != 2) {
        return;
    }
    const auto fields = [](const std::vector<Expr> &h) {
        return NonlinearSys(
            [&](const std::vector<Expr> &x, const std::vector<Expr> &u) {
                return std::vector<Expr>{tensor::substitute(h[0], {x[0], x[1], u[0]}),
                                         tensor::substitute(h[1], {x[0], x[1], u[0]})};
            },
            2, 1);
    };
    const NonlinearSys a = fields(f), b = fields(g);
    const Json systems = ask("nonlinearSys.isequalExact");
    aux_same(what + ", systems", a.isequal(b, tol), systems);
    if (by_default) {
        aux_same(what + ", systems ==", a == b, systems);
        aux_same(what + ", systems !=", !(a != b), systems);
    }
}

/// Two level sets of space, and each without a redundant constraint.
void aux_level_sets(const std::string &what, const LevelSet &S, const LevelSet &T) {
    aux_same(what, S.isequal(T, 0.0),
             aux_ask("levelSet.isequalExact", Json::object()
                                                  .set("n", 3)
                                                  .set("f", aux_trees(S.equations(), 3))
                                                  .set("ops", aux_ops(S))
                                                  .set("g", aux_trees(T.equations(), 3))
                                                  .set("ops2", aux_ops(T))));
    for (const LevelSet &L : {S, T}) {
        const Json left =
            aux_ask("levelSet.compactExact", Json::object()
                                                 .set("n", 3)
                                                 .set("f", aux_trees(L.equations(), 3))
                                                 .set("ops", aux_ops(L)));
        const LevelSet mine = L.compact("all", 0.0).as<LevelSet>(), none = LevelSet::empty(3);
        const std::vector<Expr> &given =
            left.at("empty").boolean ? none.equations() : L.equations();
        test::check(aux_ops(mine).dump() == left.at("ops").dump(), what + ": the comparisons");
        // the first constraints as they were
        for (std::size_t i = 0; i < mine.equations().size(); ++i) {
            test::check(test::expr::tree(mine.equations()[i]) == test::expr::tree(given[i]),
                        what + ": the constraint that is left");
        }
    }
}


// The cases ---------------------------------------------------------------------------------------

/// Pairs of functions of (x, y, u): written differently, or different.
std::vector<std::pair<Expr, Expr>> aux_pairs(oracle::Random &rnd) {
    const Expr x = Expr::var(0), y = Expr::var(1), u = Expr::var(2);
    const double a = rnd.uniform(-2, 2), b = rnd.uniform(0.1, 2);
    return {
        {x * y + a, x * y + a},
        {pow(x + y, 2), x * x + 2.0 * x * y + pow(y, 2)},
        {(x + a) * (x - a), x * x - Expr(a) * Expr(a)},
        {pow(x * 0.5 + u, 3) - y, -y + pow(u + x / 2.0, 3)},
        // a tenth is not the number 0.1
        {x / 10.0, x * 0.1},
        {x / b, x * (1.0 / b)},
        {sin(x + y), sin(y + x)},
        {sin(x) + exp(y * y - x), sin(x) + exp(-x + pow(y, 2))},
        {sin(x) * y, y * sin(x)},
        {pow(sin(x), 2) + pow(cos(x), 2), Expr(1.0)},
        {sqrt(x + y + 4.0), sqrt(4.0 + x + y)},
        {x / (y + 5.0), x / (5.0 + y)},
        {pow(y + 5.0, -2), pow(5.0 + y, -2)},
        {x * y, x * y + 1e-12},
        {x + -x, Expr(0.0)},
        {pow(x + y, 20), pow(y + x, 20)},
        {atan(x) - log(y + 4.0), atan(x) - log(4.0 + y) + u},
        {pow(x + y + u + 1.0, 9), pow(pow(1.0 + u + y + x, 3), 3)},
        // other operations in the terms, in another order, twice, or of one side only
        {sin(x) + y * exp(u), exp(u) * y + sin(x)},
        {pow(sin(x * y) + a, 2), sin(y * x) * (sin(x * y) + 2.0 * a) + Expr(a) * Expr(a)},
        {sin(x) + sin(x) * 1e-9, sin(x)},
        {cos(x) - cos(x) + u, u},
        {x / (y * y + 5.0) - sin(x / (5.0 + y * y)), -sin(x / (y * y + 5.0)) + x / (5.0 + y * y)},
        // numbers a little off: in a term, relatively, below an operation, in an exponent
        {x * y, x * y + 1e-8},
        {1e6 * x + y, (1e6 + 1e-7) * x + y},
        {1e6 * x + y, 1e6 * (1.0 + 1e-8) * x + y},
        {sin(a * x) + y, y + sin(a * (1.0 + 1e-10) * x)},
        {sin(a * x) + y, y + sin(a * (1.0 + 1e-3) * x)},
        {sin(a * x) + sin(b * x), sin(b * x) + sin(a * x)},
        {pow(x + a, 3), pow(x + a * (1.0 + 1e-13), 3)}};
}

void aux_all_functions(oracle::Random &rnd) {
    const auto pairs = aux_pairs(rnd);
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &[f, g] = pairs[i];
        const auto &[p, q] = pairs[(i + 1) % 3];
        for (const double tol : {0.0, resolve_tol(std::nullopt), 1e-6}) {
            aux_functions("pair " + std::to_string(i) + " at " + std::to_string(tol), {f, p},
                          {g, q}, tol);
        }
    }
    // another number of components
    aux_functions("a component more", {pairs[0].first}, {pairs[0].first, pairs[1].first}, 0.0);
}

void aux_all_level_sets(oracle::Random &rnd) {
    const std::vector<CompOp> all{CompOp::le, CompOp::lt, CompOp::eq};
    for (const auto &[f, g] : aux_pairs(rnd)) {
        for (const CompOp p : all) {
            // one constraint, two on one function, two on opposite ones
            aux_level_sets("one", LevelSet(f, 3, p), LevelSet(g, 3, CompOp::le));
            for (const CompOp q : all) {
                aux_level_sets("two", LevelSet({f, g}, 3, {p, q}), LevelSet({g, f}, 3, {q, p}));
                aux_level_sets("opposite", LevelSet({f, -g}, 3, {p, q}),
                               LevelSet(f, 3, CompOp::eq));
            }
        }
    }
    // three constraints in another order, and one that is missing
    const auto pairs = aux_pairs(rnd);
    const auto &[f, f2] = pairs[1];
    const auto &[g, g2] = pairs[2];
    const Expr h = pairs[6].first;
    aux_level_sets("three", LevelSet({f, g, h}, 3, all),
                   LevelSet({h, f2, g2}, 3, {CompOp::eq, CompOp::le, CompOp::lt}));
    aux_level_sets("three, one twice", LevelSet({f, f, g}, 3, {CompOp::le, CompOp::le, CompOp::le}),
                   LevelSet({f2, g2, g2}, 3, {CompOp::le, CompOp::le, CompOp::le}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("levelSet.isequalExact")) {
        return test::finish("lean same function");
    }
    oracle::run("nonlinearReset.isequalExact", aux_all_functions);
    oracle::run("levelSet.isequalExact", aux_all_level_sets);
    test::check(count_true > 100 && count_false > 100, "both verdicts occur");
    return test::finish("lean same function");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
