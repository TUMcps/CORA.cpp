// test_lean_linprog_certify - the exact check of the solver's answers against CORALean
//
// linprog against CORALean's LinProg.certify (op global.linprog with certify, proved by
// LinProg.certify_sound), bit for bit at nearest: per cost the lower bound, the point, the upper
// bound of its cost and the emptiness, each absent where unproved. The programs are those of
// test_lean_linprog: support functions of polytopes (free variables, the residual repaired over the
// rationals), the bounds of constrained zonotopes, emptiness (a Farkas certificate), Chebyshev
// centers, one-sided bounds and negative right-hand sides, degenerate vertices, affine functions
// d'(c + G x) (the op's fields G, c), unbounded programs
// and the programs the solver refuses; P = {3x <= 1, -x <= 0, 0 <= y <= 1}, whose largest x the
// solver rounds below 1/3; and polytopes whose facets rounding tilts (fixtures 12413-12415), where
// the repair adds one row or a row per column.

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ORACLE: coracpp/global/linprog_certify
// ORACLE: coracpp/global/linprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/rng.h"
#include "global/priv_linprog.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::LinProg;
using cora::LinProgResult;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// A scalar for the wire: NaN is null, the infinities "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isnan(x)) {
        return Json();
    }
    if (std::isinf(x)) {
        return Json(x > 0 ? "inf" : "-inf");
    }
    return Json(cora::lean::Tensor::encode(x));
}

/// A list of scalars for the wire.
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (double x : v) {
        out.push(aux_scalar(x));
    }
    return out;
}

/// Whether a certified value of the wire (null where unproved) is v, bit for bit.
bool aux_same(const Json &j, const std::optional<double> &v) {
    if (j.is_null() || !v) {
        return j.is_null() && !v;
    }
    const double x = cora::lean::Tensor::decode(j.text);
    return x == *v && std::signbit(x) == std::signbit(*v);
}

/// Whether a certified point of the wire (null where unproved) is p, entry by entry.
bool aux_same(const Json &j, const std::optional<std::vector<double>> &p) {
    if (j.is_null() || !p) {
        return j.is_null() && !p;
    }
    if (j.size() != p->size()) {
        return false;
    }
    for (std::size_t i = 0; i < p->size(); ++i) {
        if (!aux_same(j[i], std::optional<double>((*p)[i]))) {
            return false;
        }
    }
    return true;
}

/// The bound, none where it is not proved.
std::optional<double> aux_proved(double bound) {
    return std::isfinite(bound) ? std::optional(bound) : std::nullopt;
}

/// The request of the program with its costs, or its directions, checked.
Json aux_request(const LinProg &lp, Json costs) {
    Json request = Json::object();
    request.set("op", "global.linprog")
        .set("dtype", cora::lean::dtype())
        .set("certify", true)
        .set("n", lp.n)
        .set("Aineq", aux_scalars(lp.Aineq))
        .set("bineq", aux_scalars(lp.bineq))
        .set("Aeq", aux_scalars(lp.Aeq))
        .set("beq", aux_scalars(lp.beq))
        .set("lb", aux_scalars(lp.lb))
        .set("ub", aux_scalars(lp.ub))
        .set("costs", std::move(costs));
    return request;
}

/// CORA.cpp's certificates, or its error, against the oracle's reply.
void aux_compare_replies(const std::string &what, const std::vector<LinProgResult> &qs, bool raised,
                         const Json &reply) {
    const bool lean_raised = !reply.at("raised").is_null();
    test::check(raised == lean_raised, what + ": both raise or neither");
    if (raised || lean_raised) {
        return;
    }
    // each cost: the bounds, the point, the emptiness
    const Json &results = reply.at("results");
    test::check(results.size() == qs.size(), what + ": one certificate per cost");
    for (std::size_t k = 0; k < qs.size() && k < results.size(); ++k) {
        const Json &r = results[k];
        const std::string at = what + ", cost " + std::to_string(k);
        test::check(aux_same(r.at("lower"), aux_proved(qs[k].lower)), at + ": lower bound");
        test::check(aux_same(r.at("upper"), aux_proved(qs[k].upper)), at + ": upper bound");
        const std::optional<std::vector<double>> point =
            qs[k].feasible ? std::optional(qs[k].x) : std::nullopt;
        test::check(aux_same(r.at("x"), point), at + ": point");
        test::check(r.at("empty").boolean == qs[k].empty, at + ": emptiness");
    }
}

/// linprog(lp, costs) against the oracle: both raise, or every certificate is the same.
void aux_compare(const std::string &what, const LinProg &lp,
                 const std::vector<std::vector<double>> &costs) {
    // CORA.cpp's certificates, or its error
    std::vector<LinProgResult> qs;
    bool raised = false;
    try {
        qs = cora::linprog(lp, costs);
    } catch (const std::exception &) {
        raised = true;
    }
    Json cs = Json::array();
    for (const std::vector<double> &c : costs) {
        cs.push(aux_scalars(c));
    }
    aux_compare_replies(what, qs, raised, cora::lean::call(aux_request(lp, std::move(cs))));
}

/// linprog of the functions d'(c + G x) against the oracle's: per direction the same certificate.
void aux_compare_affine(const std::string &what, const LinProg &lp, const std::vector<double> &G,
                        const std::vector<double> &c,
                        const std::vector<std::vector<double>> &directions) {
    const std::vector<LinProgResult> qs = cora::linprog(lp, G, c, directions);
    Json ds = Json::array();
    for (const std::vector<double> &d : directions) {
        ds.push(aux_scalars(d));
    }
    Json request = aux_request(lp, std::move(ds));
    request.set("G", aux_scalars(G)).set("c", aux_scalars(c));
    aux_compare_replies(what, qs, false, cora::lean::call(request));
}

/// n numbers of the standard normal distribution.
std::vector<double> aux_normal(oracle::Random &rnd, int n) {
    std::vector<double> v(n);
    for (double &x : v) {
        x = rnd.scalar();
    }
    return v;
}

/// The product of the rows (r, n) of A with x.
std::vector<double> aux_times(const std::vector<double> &A, const std::vector<double> &x) {
    const std::size_t n = x.size(), r = n == 0 ? 0 : A.size() / n;
    std::vector<double> b(r, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            b[i] += A[i * n + j] * x[j];
        }
    }
    return b;
}

/// The costs of a support function in each direction and its negation, the unit vectors, none.
std::vector<std::vector<double>> aux_directions(oracle::Random &rnd, int n, int count) {
    std::vector<std::vector<double>> costs;
    for (int k = 0; k < count; ++k) {
        std::vector<double> d = aux_normal(rnd, n);
        costs.push_back(d);
        for (double &x : d) {
            x = -x;
        }
        costs.push_back(d);
    }
    for (int j = 0; j < n; ++j) {
        std::vector<double> e(n, 0.0);
        e[j] = 1.0;
        costs.push_back(e);
        e[j] = -1.0;
        costs.push_back(e);
    }
    costs.emplace_back();
    return costs;
}

/// A polytope A x <= b around a random center c: m random normals at random distances.
LinProg aux_polytope(oracle::Random &rnd, int n, int m) {
    LinProg lp;
    lp.n = n;
    lp.Aineq = aux_normal(rnd, n * m);
    const std::vector<double> c = aux_normal(rnd, n);
    lp.bineq = aux_times(lp.Aineq, c);
    for (double &b : lp.bineq) {
        b += rnd.uniform(0.2, 2.0);
    }
    return lp;
}

/// Polytopes with free variables, with an equality and without.
void aux_polytopes(oracle::Random &rnd) {
    for (int n : {2, 3, 5}) {
        for (int m : {n + 1, 3 * n}) {
            LinProg lp = aux_polytope(rnd, n, m);
            aux_compare("polytope n = " + std::to_string(n) + ", m = " + std::to_string(m), lp,
                        aux_directions(rnd, n, 3));
            const std::vector<double> a = aux_normal(rnd, n);
            lp.Aeq = a;
            lp.beq = {aux_times(a, aux_normal(rnd, n))[0] * 0.01};
            aux_compare("polytope with an equality, n = " + std::to_string(n), lp,
                        aux_directions(rnd, n, 2));
        }
    }
}

/// The factors of constrained zonotopes in [-1, 1] under p equalities, and an infeasible one.
void aux_con_zonotopes(oracle::Random &rnd) {
    for (int h : {3, 6, 10}) {
        for (int p : {1, 2}) {
            LinProg lp;
            lp.n = h;
            lp.Aeq = aux_normal(rnd, p * h);
            std::vector<double> beta(h);
            for (double &x : beta) {
                x = rnd.uniform(-0.5, 0.5);
            }
            lp.beq = aux_times(lp.Aeq, beta);
            lp.lb.assign(h, -1.0);
            lp.ub.assign(h, 1.0);
            const std::string at = "conZonotope h = " + std::to_string(h);
            aux_compare(at, lp, aux_directions(rnd, h, 2));
            for (double &b : lp.beq) {
                b = 10.0 * h;
            }
            aux_compare(at + ", infeasible", lp, aux_directions(rnd, h, 1));
        }
    }
}

/// Empty programs: opposite halfspaces, and a row 0 <= -1.
void aux_empty(oracle::Random &rnd) {
    LinProg lp = aux_polytope(rnd, 3, 6);
    aux_compare("emptiness, feasible", lp, {{}});
    const std::vector<double> a = aux_normal(rnd, 3);
    for (double s : {1.0, -1.0}) {
        for (double x : a) {
            lp.Aineq.push_back(s * x);
        }
        lp.bineq.push_back(-1.0);
    }
    aux_compare("emptiness, infeasible", lp, {{}, {1.0, 0.0, 0.0}});
    LinProg zero;
    zero.n = 2;
    zero.Aineq = {0.0, 0.0, 1.0, 1.0};
    zero.bineq = {-1.0, 1.0};
    aux_compare("emptiness, a row 0 <= -1", zero, {{1.0, 0.0}});
}

/// A Chebyshev center: the radius a nonnegative variable of its own.
void aux_chebyshev(oracle::Random &rnd) {
    const int n = 3, m = 7;
    const LinProg P = aux_polytope(rnd, n, m);
    LinProg lp;
    lp.n = n + 1;
    for (int i = 0; i < m; ++i) {
        double norm = 0;
        for (int j = 0; j < n; ++j) {
            lp.Aineq.push_back(P.Aineq[i * n + j]);
            norm += P.Aineq[i * n + j] * P.Aineq[i * n + j];
        }
        lp.Aineq.push_back(std::sqrt(norm));
    }
    lp.bineq = P.bineq;
    lp.lb.assign(n + 1, -kInf);
    lp.lb[n] = 0.0;
    lp.ub.assign(n + 1, kInf);
    std::vector<double> f(n + 1, 0.0);
    f[n] = -1.0;
    aux_compare("Chebyshev center", lp, {f});
}

/// One-sided and two-sided bounds, negative right-hand sides, a degenerate vertex.
void aux_bounds(oracle::Random &rnd) {
    LinProg lp = aux_polytope(rnd, 4, 6);
    lp.lb = {-kInf, 0.5, -2.0, -kInf};
    lp.ub = {1.0, kInf, 3.0, kInf};
    for (double &b : lp.bineq) {
        b -= 1.5;
    }
    aux_compare("mixed bounds", lp, aux_directions(rnd, 4, 3));
    lp.Aeq = aux_normal(rnd, 4);
    lp.beq = {-0.25};
    aux_compare("mixed bounds with an equality", lp, aux_directions(rnd, 4, 2));
    // many rows through the origin: ties in the ratio test
    LinProg deg;
    deg.n = 3;
    deg.Aineq = aux_normal(rnd, 3 * 12);
    deg.bineq.assign(12, 0.0);
    deg.lb.assign(3, -1.0);
    deg.ub.assign(3, 1.0);
    aux_compare("degenerate vertex", deg, aux_directions(rnd, 3, 3));
}

/// Unbounded programs, none without constraints, and the refused ones.
void aux_special() {
    LinProg lp;
    lp.n = 2;
    lp.Aineq = {1.0, 0.0};
    lp.bineq = {1.0};
    aux_compare("unbounded", lp, {{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}});
    LinProg free;
    free.n = 2;
    aux_compare("no constraint", free, {{0.0, 0.0}, {1.0, 0.0}, {}});
    LinProg crossed;
    crossed.n = 2;
    crossed.lb = {0.0, 1.0};
    crossed.ub = {1.0, 0.5};
    aux_compare("crossed bounds", crossed, {{1.0, 1.0}});
    LinProg none;
    aux_compare("no variable", none, {{}});
    // x = -3 by its bounds against the row x >= -2: the solver's point lies above the upper bound
    LinProg beyond;
    beyond.n = 1;
    beyond.Aineq = {0.0, -1.0};
    beyond.bineq = {1e8, 2.0};
    beyond.lb = {-3.0};
    beyond.ub = {-3.0};
    aux_compare("a point above its upper bound only", beyond, {{1.0}});
    // no point, and a Farkas value of exactly 0 proves nothing
    LinProg farkas;
    farkas.n = 2;
    farkas.Aineq = {7.0, 7.0};
    farkas.bineq = {0.0};
    farkas.Aeq = {0.0, -3.0};
    farkas.beq = {1.0};
    farkas.lb = {1.0, -kInf};
    farkas.ub = {kInf, kInf};
    aux_compare("a Farkas value of 0", farkas, {{1.0, -0.080063779797710732}});
    // the bounds 0.001 and 7 sum to no double: the rounded value must stay on its side
    LinProg sum;
    sum.n = 2;
    sum.lb = {0.001, 7.0};
    sum.ub = {kInf, 10.0};
    aux_compare("a bound that is no double", sum, {{1.0, 1.0}, {-1.0, -1.0}});
}

/// The box programs of a polygon and a polytope of a zonotope (test_plot_cont_set) whose facets
/// rounding tilts, and of a tilted cube: the repair adds the facets the solver's basis leaves out.
void aux_tilted() {
    // the polygon: 8 rows of 2 coordinates
    LinProg polygon;
    polygon.n = 2;
    polygon.Aineq = {-0x1.0000000000000p+0,  -0x1.2fda06041b922p-57,
                     0x1.371ef127922a9p-58,  -0x1.0000000000000p+0,
                     0x1.c9f25c5bfedd8p-2,   -0x1.c9f25c5bfedd8p-1,
                     0x1.8fce095e0c6d4p-1,   -0x1.3fd8077e70577p-1,
                     0x1.0000000000000p+0,   0x0.0p+0,
                     -0x1.1c825cd82bdd4p-57, 0x1.0000000000000p+0,
                     -0x1.c9f25c5bfeddbp-2,  0x1.c9f25c5bfeddap-1,
                     -0x1.8fce095e0c6d5p-1,  0x1.3fd8077e70577p-1};
    polygon.bineq = {0x1.3333333333333p-1, -0x1.ffffffffffffcp-2, 0x1.6e5b7d16657e9p-3,
                     0x1.efc20b9d94878p-1, 0x1.4ccccccccccccp+1,  0x1.c000000000000p+1,
                     0x1.6e5b7d16657e1p+1, 0x1.e7c30b6d9e855p+0};
    // the polytope: 12 rows of 3 coordinates
    LinProg polytope;
    polytope.n = 3;
    polytope.Aineq = {
        0x1.6aa29a421b3cdp-1,  0x1.60d58f2b901f8p-1,  -0x1.39a162d163aa4p-3, 0x1.7d938fade63f3p-1,
        -0x1.a9f21d68d1644p-4, -0x1.513501f2fb1a1p-1, 0x1.ef1c5a39dd485p-1,  -0x1.fd41bbe3bf089p-3,
        0x1.c4ac353c3807bp-5,  0x1.ca81e9131abf0p-3,  -0x1.7e16ece540f48p-1, -0x1.40f4898d5f85bp-1,
        0x1.1fcc0e1119bb8p-2,  -0x1.dfa96cc72ae32p-1, 0x1.aa5db6065f02dp-3,  0x1.48d9f11be6871p-5,
        -0x1.120af397401b4p-3, 0x1.fafaa90b03659p-1,  -0x1.6aa29a421b3cdp-1, -0x1.60d58f2b901f8p-1,
        0x1.39a162d163aa4p-3,  -0x1.7d938fade63f3p-1, 0x1.a9f21d68d1644p-4,  0x1.513501f2fb1a1p-1,
        -0x1.ef1c5a39dd485p-1, 0x1.fd41bbe3bf089p-3,  -0x1.c4ac353c3807bp-5, -0x1.ca81e9131abf0p-3,
        0x1.7e16ece540f48p-1,  0x1.40f4898d5f85bp-1,  -0x1.1fcc0e1119bb8p-2, 0x1.dfa96cc72ae32p-1,
        -0x1.aa5db6065f02dp-3, -0x1.48d9f11be6871p-5, 0x1.120af397401b4p-3,  -0x1.fafaa90b03659p-1};
    polytope.bineq = {0x1.fea1281683112p+0, 0x1.82e6967268dd5p-1, 0x1.3abfbd03def54p+1,
                      0x1.31abf0b7672a0p-2, 0x1.de101d0e2f02dp+0, 0x1.b7d6b27bb787ep+1,
                      0x1.30cf3f3d19a96p+0, 0x1.e649bf714463ap+0, 0x1.3736649966854p-2,
                      0x1.2dd9ca81e9131p+1, 0x1.e3ecec09ca8ecp-2, -0x1.35ab1860ac47ap-1};
    // a tilted cube: no single extra row repairs it, a row per column does (fixture 12415)
    const double e = 0x1p-57;
    LinProg cube;
    cube.n = 3;
    cube.Aineq = {-1.0, -e,   -e,  1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                  0.0,  -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0};
    cube.bineq = {0.6, 1.0, 1.0, 1.0, 1.0, 1.0};
    // both ends of every coordinate, against the oracle and proved
    for (const LinProg *lp : {&polygon, &polytope, &cube}) {
        std::vector<std::vector<double>> costs;
        for (int j = 0; j < lp->n; ++j) {
            for (const double s : {1.0, -1.0}) {
                std::vector<double> f(std::size_t(lp->n), 0.0);
                f[std::size_t(j)] = s;
                costs.push_back(f);
            }
        }
        aux_compare("a tilted polytope of " + std::to_string(lp->n) + " coordinates", *lp, costs);
        const std::vector<LinProgResult> qs = cora::linprog(*lp, costs);
        test::check(
            std::all_of(qs.begin(), qs.end(), [](const auto &q) { return std::isfinite(q.lower); }),
            "a tilted polytope: every bound proved");
    }
}

/// Rows of eight directions in space, each eight times up to 1e-9, all at distance one: of nearly
/// equal rows the solver may weigh two that no combination of theirs makes the cost.
LinProg aux_nearly_equal_rows(std::uint64_t seed) {
    cora::Rng rng(seed);
    const std::vector<double> base = rng.normal(24, 1.0), noise = rng.normal(192, 1e-9);
    std::vector<double> A;
    for (std::size_t i = 0; i < 64; ++i) {
        std::vector<double> a(3);
        for (std::size_t j = 0; j < 3; ++j) {
            a[j] = base[3 * (i % 8) + j] + noise[3 * i + j];
        }
        const double length = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        for (const double x : a) {
            A.push_back(x / length);
        }
    }
    LinProg lp;
    lp.n = 3;
    lp.Aineq = A;
    lp.bineq.assign(64, 1.0);
    return lp;
}

/// The multipliers of nearly equal rows, found over the rationals; also with an equality and
/// bounds.
void aux_nearly_equal() {
    for (const std::uint64_t seed : {1640, 1643, 1650}) {
        LinProg lp = aux_nearly_equal_rows(seed);
        std::vector<std::vector<double>> costs;
        for (std::size_t j = 0; j < 6; ++j) {
            costs.emplace_back(3, 0.0);
            costs.back()[j / 2] = j % 2 == 0 ? 1.0 : -1.0;
        }
        aux_compare("nearly equal rows", lp, costs);
        lp.Aeq = {1.0, 1.0, 1.0};
        lp.beq = {0.125};
        lp.lb = {-0.25, -kInf, -kInf};
        aux_compare("nearly equal rows, an equality and a bound", lp, costs);
    }
}

/// P = {3x <= 1, -x <= 0, 0 <= y <= 1}: the largest x is 1/3, which no double is.
void aux_third() {
    LinProg P;
    P.n = 2;
    P.Aineq = {3.0, 0.0, -1.0, 0.0};
    P.bineq = {1.0, 0.0};
    P.lb = {-kInf, 0.0};
    P.ub = {kInf, 1.0};
    aux_compare("P with the largest x 1/3", P, {{-1.0, 0.0}, {1.0, 0.0}, {0.0, -1.0}});
}

/// Functions d'(c + G x) with an offset: over free variables, where the multipliers need the
/// repair, and over no variable, where only the offset is left.
void aux_affine(oracle::Random &rnd) {
    for (const int n : {2, 3, 5}) {
        const LinProg lp = aux_polytope(rnd, n, 3 * n);
        const std::vector<double> G = aux_normal(rnd, 3 * n), c = aux_normal(rnd, 3);
        std::vector<std::vector<double>> directions;
        directions.reserve(4);
        for (int k = 0; k < 4; ++k) {
            directions.push_back(aux_normal(rnd, 3));
        }
        aux_compare_affine("affine functions, n = " + std::to_string(n), lp, G, c, directions);
    }
    const LinProg none;
    aux_compare_affine("affine functions of no variable", none, {}, aux_normal(rnd, 3),
                       {aux_normal(rnd, 3), aux_normal(rnd, 3)});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the check itself on every pass, the solver's backend apart
    const cora::LinProgCheckScope on("on");
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.linprog", [](oracle::Random &rnd) {
        aux_polytopes(rnd);
        aux_con_zonotopes(rnd);
        aux_empty(rnd);
        aux_chebyshev(rnd);
        aux_bounds(rnd);
        aux_special();
        aux_third();
        aux_nearly_equal();
        aux_tilted();
        aux_affine(rnd);
    });
    // negative inequality multipliers of a wrong answer count as zero
    oracle::run("global.linprog", [](oracle::Random &rnd) {
        for (int k = 0; k < 8; ++k) {
            const LinProg lp = aux_polytope(rnd, 3, 7);
            const std::vector<std::vector<double>> costs = aux_directions(rnd, 3, 2);
            const auto proved = [&](double y) {
                cora::detail::priv_tamper_linprog([y](const LinProg &, LinProgResult &r) {
                    std::fill(r.dual_ineq.begin(), r.dual_ineq.end(), y);
                });
                std::vector<double> lower;
                lower.reserve(costs.size());
                for (const LinProgResult &q : cora::linprog(lp, costs)) {
                    lower.push_back(q.lower);
                }
                cora::detail::priv_tamper_linprog({});
                return lower;
            };
            test::check(proved(-5.0) == proved(0.0), "linprog: negative multipliers");
        }
    });
    // data that is not finite: nothing is claimed, and the status is "unbounded"
    oracle::run("global.linprog", [](oracle::Random &) {
        for (const double bad : {std::numeric_limits<double>::quiet_NaN(), kInf}) {
            LinProg lp;
            lp.n = 2;
            lp.Aeq = {1.0, 1.0};
            lp.beq = {bad};
            lp.lb = {0.0, 0.0};
            lp.ub = {1.0, 1.0};
            const LinProgResult q = cora::linprog(lp, {{1.0, 0.0}}).front();
            test::check(q.status == LinProgResult::Status::unbounded && !q.empty && !q.feasible,
                        "linprog: data that is not finite");
        }
    });
    return test::finish("lean linprog certify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
