// test_cont_set_size_property - dimensions and sizes of random sets, entries of interval matrices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@contSet/dim.m
// PROPERTY: contSet/@contSet/dim.m
// PROPERTY: contSet/@capsule/dim.m
// PROPERTY: contSet/@emptySet/dim.m
// PROPERTY: contSet/@fullspace/dim.m
// PROPERTY: contSet/@interval/dim.m
// PROPERTY: contSet/@interval/size.m
// PROPERTY: contSet/@interval/length.m
// PROPERTY: contSet/@interval/isscalar.m
// PROPERTY: contSet/@interval/reshape.m
// PROPERTY: contSet/@interval/subsref.m
// PROPERTY: contSet/@interval/subsasgn.m
// PROPERTY: contSet/@levelSet/dim.m
// PROPERTY: contSet/@polygon/dim.m
// PROPERTY: contSet/@polytope/dim.m
// PROPERTY: contSet/@probZonotope/dim.m
// PROPERTY: contSet/@zonoBundle/dim.m
// PROPERTY: contSet/@zonotope/dim.m
// PROPERTY: matrixSet/@intervalMatrix/size.m
// PROPERTY: matrixSet/@intervalMatrix/isempty.m
// PROPERTY: matrixSet/@matPolytope/dim.m
// PROPERTY: matrixSet/@matPolytope/size.m
// PROPERTY: matrixSet/@matPolytope/numverts.m
// PROPERTY: matrixSet/@matPolytope/vertices.m
// PROPERTY: matrixSet/@matZonotope/dim.m
// PROPERTY: matrixSet/@matZonotope/size.m
// PROPERTY: matrixSet/@matZonotope/numgens.m
// PROPERTY: matrixSet/@matZonotope/isempty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "record_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::tensor::Expr;
using test::check;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random integer in lo..hi.
int64_t draw(Rng &rng, int64_t lo, int64_t hi) {
    return lo + std::min(hi - lo, int64_t(rng.uniform(0.0, double(hi - lo + 1))));
}

/// Every class reports the number of coordinates of the data it was built of, also after a map into
/// another space; the generators of each set are more than its dimension.
void dimensions(Rng &rng, const std::string &b) {
    const int64_t n = draw(rng, 2, 4), q = n + draw(rng, 1, 3), m = n + draw(rng, 1, 2);
    const Tensor c = random(rng, {n}), sup = c + random(rng, {n}).abs();
    const Zonotope Z(c, random(rng, {q, n}));
    const Interval I(c, sup);
    const auto is = [&](const ContSet &S, int64_t want, const std::string &what) {
        check(S.dim() == want, b + ": " + what + ": dimension " + std::to_string(S.dim()) +
                                   " for " + std::to_string(want));
    };
    // one set of every class
    is(Z, n, "zonotope");
    is(I, n, "interval");
    is(Capsule(c, random(rng, {n}), 1.0), n, "capsule");
    is(EmptySet(q), q, "emptySet");
    is(Fullspace(q), q, "fullspace");
    is(Polytope(random(rng, {q, n}), random(rng, {q})), n, "polytope of constraints");
    is(Polytope(random(rng, {q, n})), n, "polytope of vertices");
    is(ZonoBundle({Z, Zonotope(c, random(rng, {q + 1, n}))}), n, "zonoBundle");
    check(ProbZonotope(Z, random(rng, {q, n}).slice(0, 0, 2)).dim() == n, b + ": probZonotope");
    // a level set of the sum of n variables, and a polygon
    Expr sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum = sum + Expr::var(int(i));
    }
    is(LevelSet(sum - 1.0, n, CompOp::le), n, "levelSet");
    is(Polygon(random(rng, {q, 2})), 2, "polygon");
    // a linear map onto m coordinates and a projection onto two
    const Tensor M = random(rng, {m, n});
    for (const ContSet *S : {static_cast<const ContSet *>(&Z), static_cast<const ContSet *>(&I)}) {
        is(S->linear_map(M).get(), m, "mapped");
        is(S->project({0, n - 1}).get(), 2, "projected");
    }
}

/// size, length, isscalar and dim(rows, columns) of interval matrices of every small shape.
void sizes(Rng &rng, const std::string &b) {
    for (int64_t r = 1; r <= 3; ++r) {
        for (int64_t k = 1; k <= 4; ++k) {
            const Tensor inf = random(rng, {r, k});
            const Interval M = Interval::matrix(inf, inf + 1.0);
            const std::string what = b + ": " + std::to_string(r) + " x " + std::to_string(k);
            check(M.elem_shape() == Shape{r, k} && M.dim(1) == r && M.dim(2) == k && M.dim() == r,
                  what + ": size of the interval matrix");
            check(M.length() == std::max(r, k) && M.is_scalar() == (r == 1 && k == 1),
                  what + ": length and isscalar");
            check(!M.is_empty(), what + ": not empty");
            const Interval v(inf.reshape({r * k}), inf.reshape({r * k}) + 1.0);
            check(v.elem_shape() == Shape{r * k} && v.length() == r * k &&
                      v.is_scalar() == (r * k == 1),
                  what + ": the vector of the entries");
        }
    }
}

/// reshape, subsref (take) and subsasgn (assign) entry by entry.
void entries(Rng &rng, const std::string &b) {
    const int64_t r = draw(rng, 2, 3), k = draw(rng, 3, 4);
    const Tensor inf = random(rng, {r, k}), sup = inf + random(rng, {r, k}).abs();
    const Interval M = Interval::matrix(inf, sup);
    const std::vector<double> lo = inf.data(), hi = sup.data();
    // the reshape keeps the entries in row-major order
    const Interval flat = M.reshape({r * k}), turned = M.reshape({k, r});
    check(flat.inf().data() == lo && flat.sup().data() == hi && turned.inf().data() == lo &&
              turned.elem_shape() == Shape{k, r},
          b + ": reshape keeps the entries");
    // columns 2 and 0 and rows 1 and 0, entry by entry
    const std::vector<int64_t> cols{2, 0}, rows{1, 0};
    const std::vector<double> by_col = M.take(cols, -1).inf().data(),
                              by_row = M.take(rows, -2).sup().data();
    for (int64_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            check(by_col[std::size_t(i) * 2 + j] == lo[std::size_t(i * k + cols[j])],
                  b + ": subsref of columns");
        }
    }
    for (std::size_t i = 0; i < 2; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            check(by_row[i * std::size_t(k) + std::size_t(j)] == hi[std::size_t(rows[i] * k + j)],
                  b + ": subsref of rows");
        }
    }
    // the assigned columns hold the values, all others stay
    const Tensor v = random(rng, {r, 2});
    const Interval A = M.assign(cols, Interval::matrix(v, v + 1.0), -1);
    const std::vector<double> got = A.inf().data(), put = v.data();
    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            double want = lo[std::size_t(i * k + j)];
            for (std::size_t c = 0; c < 2; ++c) {
                want = j == cols[c] ? put[std::size_t(i) * 2 + c] : want;
            }
            check(got[std::size_t(i * k + j)] == want, b + ": subsasgn");
        }
    }
}

/// Matrix zonotopes and polytopes report the shape and the number of their data.
void matrix_sets(Rng &rng, const std::string &b) {
    const int64_t r = draw(rng, 2, 3), k = draw(rng, 4, 5), h = draw(rng, 2, 6);
    const Tensor C = random(rng, {r, k}), G = random(rng, {h, r, k}), W = random(rng, {h, r, k});
    const Zonotope Z = Zonotope::matrix(C, G);
    check(Z.dim(1) == r && Z.dim(2) == k && Z.dim() == r * k && Z.nr_generators() == h &&
              !Z.representsa("emptySet"),
          b + ": the sizes of a matrix zonotope");
    const Polytope P = Polytope::matrix(W);
    check(P.dim(1) == r && P.dim(2) == k && P.dim() == r * k && P.vertex_matrices().size(0) == h &&
              P.vertex_matrices().data() == W.data() && !P.representsa("emptySet"),
          b + ": the sizes and vertices of a matrix polytope");
    check(!Interval::matrix(C, C).representsa("emptySet"), b + ": an interval matrix");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(16);
        for (int k = 0; k < 5; ++k) {
            dimensions(rng, b);
            entries(rng, b);
            matrix_sets(rng, b);
        }
        sizes(rng, b);
    });
    return test::finish("cont_set size property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
