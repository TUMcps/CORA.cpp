// test_lean_rand_point - random points from CORA.cpp's draws against CORALean
//
// The test repeats the draws of CORA.cpp with a generator of the same seed, sends them to the
// oracle, which checks that they lie in their range and computes the points, and compares bit for
// bit. CORALean proves at the reals that such a point lies in its set
// (`Zonotope.randPointFloat_mem`, `Interval.randPointFloat_mem`, `Capsule.randPointFloat_mem`,
// `PolyZonotope.randPointFloat_mem`, `EmptySet.randPoint_exact`). A certificate of the kind
// `reals`. The walks and the points that a solver finds are not repeated here.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/randPoint_.m [reals]
// ORACLE: contSet/@interval/randPoint_.m [reals]
// ORACLE: contSet/@capsule/randPoint_.m [reals]
// ORACLE: contSet/@polyZonotope/randPoint_.m [reals]
// ORACLE: contSet/@emptySet/randPoint_.m [reals]
// ORACLE: contSet/@contSet/randPoint_.m [reals]
// ORACLE: contSet/@contSet/randPoint.m [reals]
// ORACLE: matrixSet/@matZonotope/randPoint.m [reals]
// ORACLE: matrixSet/@intervalMatrix/randPoint.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int64_t kPoints = 7;

/// (rows, cols) numbers of the next draws of `rng`, uniform in (lo, hi], row by row.
Tensor aux_draw(Rng &rng, int64_t rows, int64_t cols, double lo, double hi) {
    return Tensor::from_data(rng.uniform(std::size_t(rows * cols), lo, hi), {rows, cols});
}

/// The oracle's points of the request against CORA.cpp's, bit for bit.
void aux_same(const std::string &what, const Tensor &mine, const char *op,
              const std::vector<lean::Operand> &operands) {
    oracle::check(what, mine, lean::ask(op, operands).get<lean::Tensor>("P"));
}

/// The factors of a zonotope with m generators, one column per point.
Tensor aux_factors(uint64_t seed, int64_t m, bool extreme) {
    Rng rng(seed);
    std::vector<double> b = rng.uniform(std::size_t(m * kPoints), -1.0, 1.0);
    if (extreme) {
        for (double &v : b) {
            v = v < 0.0 ? -1.0 : 1.0;
        }
    }
    return Tensor::from_data(b, {m, kPoints});
}

void aux_zonotope(oracle::Random &rnd) {
    const int64_t n = 3, m = 5;
    const Tensor c = rnd.point(n), G = rnd.matrix(m, n);
    const Zonotope Z(c, G);
    // both types that draw factors, through the class and the base class
    for (const bool extreme : {false, true}) {
        const std::string type = extreme ? "extreme" : "standard";
        const Tensor B = aux_factors(11, m, extreme);
        const std::vector<lean::Operand> operands{
            {"c", lean::Wire(c)}, {"G", lean::Wire(G.matrix_transpose())}, {"B", lean::Wire(B)}};
        Rng own(11), base(11);
        aux_same("zonotope " + type, Z.rand_point(kPoints, type, own), "zonotope.randPoint",
                 operands);
        const ContSet &S = Z;
        aux_same("contSet " + type, S.rand_point(kPoints, type, base), "zonotope.randPoint",
                 operands);
    }
}

void aux_mat_zonotope(oracle::Random &rnd) {
    const int64_t r = 2, c = 3, h = 4;
    const Zonotope A = Zonotope::matrix(rnd.matrix(r, c), rnd.matrix(h, r * c).reshape({h, r, c}));
    const Zonotope S = A.stacked();
    for (const bool extreme : {false, true}) {
        const std::string type = extreme ? "extreme" : "standard";
        Rng own(12);
        // a matrix is stacked column by column
        const Tensor mine =
            A.rand_point(kPoints, type, own).matrix_transpose().reshape({kPoints, r * c});
        aux_same("matZonotope " + type, mine, "zonotope.randPoint",
                 {{"c", lean::Wire(S.center())},
                  {"G", lean::Wire(S.generators().matrix_transpose())},
                  {"B", lean::Wire(aux_factors(12, h, extreme))}});
    }
}

/// The fractions of the extreme points are those of the unit box, a side without width flat.
void aux_interval(oracle::Random &rnd) {
    const int64_t n = 4;
    const Tensor a = rnd.point(n), b = rnd.point(n);
    Tensor lo = a.minimum(b);
    const Tensor hi = a.maximum(b);
    // one side without width
    std::vector<double> low = lo.data();
    low[1] = hi.data()[1];
    lo = Tensor::from_data(low, {n});
    const Interval I(lo, hi);
    Rng own(13), draws(13);
    const Tensor U = aux_draw(draws, n, kPoints, 0.0, 1.0);
    aux_same(
        "interval standard", I.rand_point(kPoints, "standard", own), "interval.randPoint",
        {{"lo", lean::Wire(lo)}, {"hi", lean::Wire(hi)}, {"U", lean::Wire(U)}, {"snap", false}});
    std::vector<double> width(std::size_t(n), 1.0);
    width[1] = 0.0;
    const Interval unit(lo.zeros_like(), Tensor::from_data(width, {n}));
    // the corners of the unit box snap to the bounds
    Rng extreme(14), corners(14);
    const Tensor W = unit.rand_point(kPoints, "extreme", corners).matrix_transpose();
    aux_same(
        "interval extreme", I.rand_point(kPoints, "extreme", extreme), "interval.randPoint",
        {{"lo", lean::Wire(lo)}, {"hi", lean::Wire(hi)}, {"U", lean::Wire(W)}, {"snap", true}});
}

void aux_interval_matrix(oracle::Random &rnd) {
    const int64_t r = 2, c = 3, n = r * c;
    const Tensor a = rnd.matrix(r, c), b = rnd.matrix(r, c);
    const Tensor lo = a.minimum(b), hi = a.maximum(b);
    const Interval A = Interval::matrix(lo, hi);
    const Tensor l = lo.matrix_transpose().reshape({n}), u = hi.matrix_transpose().reshape({n});
    Rng own(15), draws(15), extreme(15);
    const Tensor U = aux_draw(draws, n, kPoints, 0.0, 1.0);
    const Tensor standard =
        A.rand_point(kPoints, "standard", own).matrix_transpose().reshape({kPoints, n});
    aux_same("intervalMatrix standard", standard, "interval.randPoint",
             {{"lo", lean::Wire(l)}, {"hi", lean::Wire(u)}, {"U", lean::Wire(U)}, {"snap", false}});
    // the corners, from the standard points as their draws
    const Tensor corner =
        A.rand_point(kPoints, "extreme", extreme).matrix_transpose().reshape({kPoints, n});
    aux_same("intervalMatrix extreme", corner, "interval.randCorner",
             {{"lo", lean::Wire(l)}, {"hi", lean::Wire(u)}, {"X", lean::Wire(standard)}});
}

void aux_capsule(oracle::Random &rnd) {
    const int64_t n = 3;
    const Tensor c = rnd.point(n), g = rnd.point(n);
    const double r = 0.7;
    const Capsule C(c, g, r);
    // the directions are drawn for both types, the two radii for the standard one only
    for (const bool is_extreme : {false, true}) {
        const std::string type = is_extreme ? "extreme" : "standard";
        Rng own(16), draws(16);
        const Tensor X = aux_draw(draws, n, kPoints, -1.0, 1.0);
        Tensor s = Tensor::zeros({1, kPoints}), t = s;
        if (!is_extreme) {
            s = aux_draw(draws, 1, kPoints, -1.0, 1.0);
            t = aux_draw(draws, 1, kPoints, 0.0, 1.0);
        }
        // the point of the draws
        aux_same("capsule " + type, C.rand_point(kPoints, type, own), "capsule.randPoint",
                 {{"c", lean::Wire(c)},
                  {"g", lean::Wire(g)},
                  {"r", r},
                  {"X", lean::Wire(X)},
                  {"s", lean::Wire(s)},
                  {"t", lean::Wire(t)},
                  {"extreme", is_extreme}});
    }
}

void aux_poly_zonotope(oracle::Random &rnd) {
    const int64_t n = 2, p = 2, q = 2;
    const Exponents E{{1, 0}, {0, 3}, {2, 1}, {4, 2}};
    const PolyZonotope S(rnd.point(n), rnd.matrix(4, n), rnd.matrix(q, n), E, {1, 2});
    const lean::PolyZonotope Z(S);
    // standard: the factors and then the independent ones
    Rng own(17), draws(17);
    const Tensor A = aux_draw(draws, p, kPoints, -1.0, 1.0);
    const Tensor B = aux_draw(draws, q, kPoints, -1.0, 1.0);
    aux_same("polyZonotope standard", S.rand_point(kPoints, "standard", own),
             "polyZonotope.randPoint", {{"Z", Z}, {"A", lean::Wire(A)}, {"B", lean::Wire(B)}});
    // extreme: extreme points of the box of all factors
    const Tensor one = A.full_like({p + q}, 1.0);
    Rng extreme(18), corners(18);
    const Tensor F = Interval(-one, one).rand_point(kPoints, "extreme", corners).matrix_transpose();
    aux_same(
        "polyZonotope extreme", S.rand_point(kPoints, "extreme", extreme), "polyZonotope.randPoint",
        {{"Z", Z}, {"A", lean::Wire(F.slice(0, 0, p))}, {"B", lean::Wire(F.slice(0, p, p + q))}});
}

void aux_empty_set(oracle::Random &) {
    Rng rng(19);
    aux_same("emptySet", EmptySet(3).rand_point(kPoints, rng), "emptySet.randPoint", {{"n", 3}});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("zonotope.randPoint")) {
        return test::finish("lean rand point");
    }
    oracle::run("zonotope.randPoint", [](oracle::Random &rnd) {
        aux_zonotope(rnd);
        aux_mat_zonotope(rnd);
    });
    oracle::run("interval.randPoint", aux_interval);
    oracle::run("interval.randCorner", aux_interval_matrix);
    oracle::run("capsule.randPoint", aux_capsule);
    oracle::run("polyZonotope.randPoint", aux_poly_zonotope);
    oracle::run("emptySet.randPoint", aux_empty_set);
    return test::finish("lean rand point");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
