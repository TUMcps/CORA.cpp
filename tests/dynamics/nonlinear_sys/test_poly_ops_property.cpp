// test_poly_ops_property - the reductions and sums of poly-adaptive keep the points of the sets
//
// A polynomial zonotope is the polynomial c + sum_j G_j prod_k a_k^E_jk plus the independent
// part GI b. On seeded random sets with even and odd exponents: a reduction (the adaptive one, at
// several shares of the box; the one of the dependent generators only) keeps the dependent
// factors of the set, and the point of the set at sampled factors is the point of the reduced set
// at the same dependent factors up to the box of its independent generators; the restructuring
// does the same with the box of the independent part made dependent, and has no independent
// part; absorbing the independent generators into dependent ones gives the same points at the
// factors of the new generators, which are those b; the sum of equal factors adds the points; the
// map by an interval matrix holds the product of every sampled matrix of the interval with the
// points; the radius is the half width of the box of the set, which holds every sampled point;
// and the volume ratio is monotone: a ratio that is exceeded is exceeded by every smaller one.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contSet/@polyZonotope/private/priv_reduceAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "sets/poly_zonotope/poly_zonotope_testing.h" // IWYU pragma: keep
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random polynomial zonotope in n dimensions: h dependent generators over p factors with
/// exponents 0 to 3 (even and odd), q independent generators.
PolyZonotope random_set(Rng &rng, int64_t n, int h, int p, int q) {
    Exponents E;
    for (int j = 0; j < h; ++j) {
        std::vector<int> e(size_t(p), 0);
        e[size_t(j % p)] = 1 + int(rng.uniform(0.0, 2.99));
        if (j % 3 == 2) {
            e[size_t((j + 1) % p)] = 1 + j % 2;
        }
        E.push_back(e);
    }
    std::vector<int64_t> ids(static_cast<size_t>(p));
    for (int k = 0; k < p; ++k) {
        ids[size_t(k)] = k + 1;
    }
    // generators of different lengths, so that some are boxed and some are kept
    std::vector<double> g = rng.uniform(size_t(h * n), -1.0, 1.0);
    for (int j = 0; j < h; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            g[size_t(j * n + i)] *= std::pow(0.6, j);
        }
    }
    return PolyZonotope(Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n}),
                        Tensor::from_data(g, {h, n}),
                        Tensor::from_data(rng.uniform(size_t(q * n), -0.3, 0.3), {q, n}), E, ids);
}

/// The radius of the box of the independent generators, per coordinate.
std::vector<double> independent_radius(const PolyZonotope &Z) {
    const int64_t n = Z.dim(), q = Z.independent_generators().shape()[0];
    const std::vector<double> gi = Z.independent_generators().data();
    std::vector<double> r(size_t(n), 0.0);
    for (int64_t j = 0; j < q; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            r[size_t(i)] += std::abs(gi[size_t(j * n + i)]);
        }
    }
    return r;
}

/// The identifiers of R that Z lacks, in increasing order: the factors that R adds.
std::vector<int64_t> fresh_ids(const PolyZonotope &Z, const PolyZonotope &R) {
    std::vector<int64_t> fresh;
    for (const int64_t id : R.ids()) {
        if (std::find(Z.ids().begin(), Z.ids().end(), id) == Z.ids().end()) {
            fresh.push_back(id);
        }
    }
    std::sort(fresh.begin(), fresh.end());
    return fresh;
}

std::map<int64_t, double> random_factors(const PolyZonotope &Z, Rng &rng) {
    std::map<int64_t, double> alpha;
    for (const int64_t id : Z.ids()) {
        alpha[id] = rng.uniform(-1.0, 1.0);
    }
    return alpha;
}

std::vector<double> random_beta(const PolyZonotope &Z, Rng &rng) {
    return rng.uniform(size_t(Z.independent_generators().shape()[0]), -1.0, 1.0);
}

/// Whether every point of Z at sampled factors is the point of R at the same dependent factors,
/// up to the box of the independent generators of R.
bool reduced_holds_points(const PolyZonotope &Z, const PolyZonotope &R, Rng &rng) {
    bool ok = true;
    const std::vector<double> box = independent_radius(R);
    for (int s = 0; s < 40; ++s) {
        const std::map<int64_t, double> alpha = random_factors(Z, rng);
        const std::vector<double> pz = test::point(Z, alpha, random_beta(Z, rng));
        const std::vector<double> pr = test::point(R, alpha, std::vector<double>{});
        for (size_t i = 0; i < pz.size(); ++i) {
            ok = ok && std::abs(pz[i] - pr[i]) <= box[i] + 1e-9;
        }
    }
    return ok;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 12; ++rep) {
        const int64_t n = 2 + rep % 3;
        const PolyZonotope Z = random_set(rng, n, 5 + rep % 5, 3, 1 + rep % 3);
        const std::string w = "set " + std::to_string(rep) + ": ";
        // 1. the adaptive reduction keeps the factors, and the points up to the independent box
        for (const double share : {0.0, 0.01, 0.1, 0.5, 1.0}) {
            const PolyZonotope R = priv_reduce_adaptive_poly(Z, share);
            check(R.num_dependent() <= Z.num_dependent(),
                  w + "the reduction adds no dependent one");
            check(reduced_holds_points(Z, R, rng), w + "the adaptive reduction holds the points");
        }
        // 2. the reduction of the dependent generators: unchanged below the limit, else boxed
        for (const int order : {1, 2}) {
            const PolyZonotope R = priv_reduce_only_dep(Z, order);
            check(R.num_dependent() <= std::max<int64_t>(Z.num_dependent(), order * n) &&
                      (Z.num_dependent() < (order + 1) * n || R.num_dependent() <= order * n),
                  w + "the dependent reduction leaves at most order * n generators");
            check(reduced_holds_points(Z, R, rng), w + "the dependent reduction holds the points");
        }
        // 3. restructuring: the independent part boxed, one factor per coordinate, made dependent
        const PolyZonotope Rs = priv_restructure(Z);
        check(Rs.independent_generators().shape()[0] == 0,
              w + "restructure has no independent part");
        const std::vector<int64_t> fresh_rs = fresh_ids(Z, Rs);
        const std::vector<double> ind_box = independent_radius(Z);
        bool restructured = int64_t(fresh_rs.size()) >= n;
        for (int s = 0; s < 20 && restructured; ++s) {
            std::map<int64_t, double> alpha = random_factors(Z, rng);
            const std::vector<double> pz = test::point(Z, alpha, random_beta(Z, rng)),
                                      p0 = test::point(
                                          Z, alpha,
                                          std::vector<double>(
                                              size_t(Z.independent_generators().shape()[0]), 0.0));
            std::map<int64_t, double> wide = alpha;
            for (size_t i = 0; i < size_t(n); ++i) {
                // the factor of the coordinate that gives the point back, within [-1, 1]
                const double gamma = ind_box[i] > 0 ? (pz[i] - p0[i]) / ind_box[i] : 0.0;
                restructured = restructured && std::abs(gamma) <= 1 + 1e-9;
                wide[fresh_rs[i]] = gamma;
            }
            const std::vector<double> pr = test::point(Rs, wide, std::vector<double>{});
            for (size_t i = 0; i < pz.size(); ++i) {
                restructured = restructured && std::abs(pz[i] - pr[i]) <= 1e-9;
            }
        }
        check(restructured, w + "restructure gives the points back at the factors of the box");
        // 4. absorbing the independent generators: the points at the factors of the new ones
        const PolyZonotope Ab = priv_absorb_independent(Z);
        const std::vector<int64_t> fresh = fresh_ids(Z, Ab);
        bool absorbed = Ab.independent_generators().shape()[0] == 0 &&
                        int64_t(fresh.size()) >= Z.independent_generators().shape()[0];
        for (int s = 0; s < 20 && absorbed; ++s) {
            std::map<int64_t, double> alpha = random_factors(Z, rng);
            const std::vector<double> beta = random_beta(Z, rng);
            std::map<int64_t, double> wide = alpha;
            for (size_t k = 0; k < beta.size(); ++k) {
                wide[fresh[k]] = beta[k];
            }
            const std::vector<double> a = test::point(Z, alpha, beta),
                                      b = test::point(Ab, wide, std::vector<double>{});
            for (size_t i = 0; i < a.size(); ++i) {
                absorbed = absorbed && std::abs(a[i] - b[i]) <= 1e-9;
            }
        }
        check(absorbed, w + "absorbing the independent generators keeps the points");
        // 5. the sum of equal factors adds the points
        const PolyZonotope Y = random_set(rng, n, 4, 3, 2), S = priv_poly_exact_plus(Z, Y);
        bool sums = true;
        for (int s = 0; s < 20; ++s) {
            const std::map<int64_t, double> alpha = random_factors(Z, rng);
            const std::vector<double> bz = random_beta(Z, rng), by = random_beta(Y, rng);
            std::vector<double> both(bz);
            both.insert(both.end(), by.begin(), by.end());
            const std::vector<double> a = test::point(Z, alpha, bz), b = test::point(Y, alpha, by),
                                      c = test::point(S, alpha, both);
            for (size_t i = 0; i < a.size(); ++i) {
                sums = sums && std::abs(a[i] + b[i] - c[i]) <= 1e-9;
            }
        }
        check(sums, w + "the exact sum adds the points");
        // 6. the radius is the half width of the box, which holds the points
        const std::vector<double> radius = priv_poly_radius(Z);
        const Interval box = Z.zonotope().interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        bool boxed = true;
        for (int s = 0; s < 40; ++s) {
            const std::vector<double> p =
                test::point(Z, random_factors(Z, rng), random_beta(Z, rng));
            for (size_t i = 0; i < p.size(); ++i) {
                boxed = boxed && std::abs(radius[i] - 0.5 * (hi[i] - lo[i])) <= 1e-12 &&
                        p[i] >= lo[i] - 1e-9 && p[i] <= hi[i] + 1e-9;
            }
        }
        check(boxed, w + "the radius is the half width of a box that holds the points");
        // 7. the map by an interval matrix holds the products of sampled matrices
        const int64_t m = 1 + rep % 3;
        const std::vector<double> mid = rng.uniform(size_t(m * n), -1.0, 1.0);
        // the interval matrix: the midpoint widened by random radii
        std::vector<double> rad = rng.uniform(size_t(m * n), 0.0, 0.2), mlo(mid), mhi(mid);
        for (size_t i = 0; i < mid.size(); ++i) {
            mlo[i] -= rad[i];
            mhi[i] += rad[i];
        }
        const Interval M(Tensor::from_data(mlo, {m, n}), Tensor::from_data(mhi, {m, n}));
        // every sampled matrix of the interval maps the points into the image
        const PolyZonotope MZ = priv_poly_interval_map(M, Z);
        const std::vector<double> mbox = independent_radius(MZ);
        bool mapped = true;
        for (int s = 0; s < 40; ++s) {
            std::vector<double> sample(mid);
            for (size_t i = 0; i < sample.size(); ++i) {
                sample[i] = rng.uniform(mlo[i], mhi[i]);
            }
            const std::map<int64_t, double> alpha = random_factors(Z, rng);
            const std::vector<double> p = test::point(Z, alpha, random_beta(Z, rng)),
                                      q = test::point(MZ, alpha, std::vector<double>{});
            for (int64_t r = 0; r < m; ++r) {
                double y = 0;
                for (int64_t i = 0; i < n; ++i) {
                    y += sample[size_t(r * n + i)] * p[size_t(i)];
                }
                mapped = mapped && std::abs(y - q[size_t(r)]) <= mbox[size_t(r)] + 1e-9;
            }
        }
        check(mapped, w + "the interval map holds the products of sampled matrices");
        // 8. the volume ratio is monotone in the ratio
        bool exceeded = true;
        for (const double ratio : {1e-3, 1e-1, 1.0, 10.0, 1e3}) {
            exceeded = exceeded && (!priv_volume_ratio_exceeds(Z, ratio) ||
                                    priv_volume_ratio_exceeds(Z, ratio / 2));
        }
        check(exceeded, w + "a ratio that is exceeded is exceeded by every smaller one");
        check(!priv_volume_ratio_exceeds(priv_reduce_only_dep(Z, 1).no_indep(), 1.0),
              w + "no independent generators, no excess");
    }
    return test::finish("poly_ops property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
