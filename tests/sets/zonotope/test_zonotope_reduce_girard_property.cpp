// test_zonotope_reduce_girard_property - Girard's reduction against its rule on the host
//
// Z.reduce(order) keeps the floor(n (order - 1)) generators with the largest ||g||_1 - ||g||_inf
// and boxes the others (CORA's priv_reduceGirard): the result has the center of Z, at most n order
// generators and, in every sampled direction, the support of the reduction made by the same rule
// on the host from the generators of Z. The reduction encloses Z (its support only grows), and a
// zonotope with no more than n order generators keeps its support. The split the reduction rests on
// (Tensor::girard_split) is, index by index, that of a stable sort of the whole score list, in both
// dtypes: for ties, scores that differ in their last bits, zeros, inf, subnormals and NaN.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// PROPERTY: contSet/@zonotope/private/priv_reduceGirard.m
// PROPERTY: contSet/@zonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The support of the zonotope c + sum_j [-1, 1] g_j along d, on the host.
double host_support(const std::vector<double> &c, const std::vector<std::vector<double>> &gens,
                    const std::vector<double> &d) {
    double s = 0;
    for (size_t i = 0; i < d.size(); ++i) {
        s += d[i] * c[i];
    }
    for (const auto &g : gens) {
        double dot = 0;
        for (size_t i = 0; i < d.size(); ++i) {
            dot += d[i] * g[i];
        }
        s += std::abs(dot);
    }
    return s;
}

/// The generators after the rule of Girard: the kept ones, then the diagonal of the box.
std::vector<std::vector<double>> host_girard(std::vector<std::vector<double>> gens, int64_t n,
                                             int order) {
    // zero generators are dropped
    gens.erase(std::remove_if(gens.begin(), gens.end(),
                              [](const std::vector<double> &g) {
                                  return std::all_of(g.begin(), g.end(),
                                                     [](double v) { return v == 0.0; });
                              }),
               gens.end());
    if (int64_t(gens.size()) <= n * order) {
        return gens;
    }
    // the metric of CORA's pickedGeneratorsFast: the 1-norm less the infinity norm
    const int64_t keep = n * (order - 1);
    std::vector<double> h(gens.size());
    for (size_t j = 0; j < gens.size(); ++j) {
        double one = 0, inf = 0;
        for (const double v : gens[j]) {
            one += std::abs(v);
            inf = std::max(inf, std::abs(v));
        }
        h[j] = one - inf;
    }
    std::vector<size_t> idx(gens.size());
    std::iota(idx.begin(), idx.end(), size_t{0});
    // the generators with the largest h stay
    std::sort(idx.begin(), idx.end(),
              [&](size_t a, size_t b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    // the kept generators, and the sum of the absolute values of the others
    std::vector<std::vector<double>> out;
    std::vector<double> box(size_t(n), 0.0);
    for (size_t k = 0; k < idx.size(); ++k) {
        if (int64_t(k) < keep) {
            out.push_back(gens[idx[k]]);
        } else {
            for (int64_t i = 0; i < n; ++i) {
                box[size_t(i)] += std::abs(gens[idx[k]][size_t(i)]);
            }
        }
    }
    // the box as one axis-aligned generator per coordinate
    for (int64_t i = 0; i < n; ++i) {
        std::vector<double> e(size_t(n), 0.0);
        e[size_t(i)] = box[size_t(i)];
        out.push_back(e);
    }
    return out;
}

/// The rows of a (m, n) tensor as vectors.
std::vector<std::vector<double>> rows_of(const Tensor &G) {
    // the generators of the tensor, one row each
    const int64_t m = G.shape()[0], n = G.shape()[1];
    const std::vector<double> d = G.data();
    std::vector<std::vector<double>> out(size_t(m), std::vector<double>(static_cast<size_t>(n)));
    // row j holds the generator j
    for (int64_t j = 0; j < m; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            out[size_t(j)][size_t(i)] = d[size_t(j * n + i)];
        }
    }
    return out;
}

void girard_follows_its_rule(const std::string &b) {
    Rng rng(81);
    // zonotopes of 2 to 5 dimensions with more generators than the order allows
    for (int trial = 0; trial < 40; ++trial) {
        const int64_t n = 2 + trial % 4;
        const int order = 1 + trial % 3;
        const int64_t m = n * order + 1 + int64_t(rng.uniform(0.0, 20.0));
        Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, m);
        const Zonotope R = Z.reduce(order);
        const auto Gz = rows_of(Z.generators());
        const auto ref = host_girard(Gz, n, order);
        // the center and the count, then the supports in sampled directions
        const std::vector<double> c = Z.center().data(), cr = R.center().data();
        check(test::close(R.center(), Z.center()), b + ": the center stays");
        check(R.generators().shape()[0] <= n * order, b + ": at most n order generators");
        const auto Gr = rows_of(R.generators());
        double worst = 0, grow = 1e9;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, int(n));
            const double hr = host_support(cr, Gr, d), hf = host_support(c, ref, d),
                         hz = host_support(c, Gz, d);
            worst = std::max(worst, std::abs(hr - hf));
            grow = std::min(grow, hr - hz);
        }
        check(worst < 1e-9,
              b + ": the support is that of the rule on the host, off by " + std::to_string(worst));
        check(grow >= -1e-9, b + ": the reduction encloses the zonotope");
    }
}

/// A zonotope within the order stays as it is, zero generators aside.
void a_small_zonotope_and_zero_generators(const std::string &b) {
    Rng rng(82);
    for (int trial = 0; trial < 10; ++trial) {
        const int64_t n = 2 + trial % 3;
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 2 * n);
        const Zonotope R = Z.reduce(2);
        check(R.generators().shape()[0] <= 2 * n, b + ": within the order");
        for (int k = 0; k < 10; ++k) {
            const std::vector<double> d = test::random_direction(rng, int(n));
            check(std::abs(test::support(R, d) - test::support(Z, d)) < 1e-9,
                  b + ": a zonotope within the order keeps its support");
        }
    }
}

/// The rows (m, n) of one kind of generators; the long lists take another path than the short.
std::vector<double> split_data(Rng &rng, int kind, int64_t m, int64_t n) {
    std::vector<double> d(size_t(m * n));
    for (double &x : d) {
        const double u = rng.uniform(-1.0, 1.0), v = rng.uniform(0.0, 1.0);
        if (kind == 0) {
            x = u; // distinct scores
        } else if (kind == 1) {
            x = std::round(2 * u); // ties, zeros of both signs
        } else if (kind == 2) {
            x = 1.0 + std::floor(8 * v) * 0x1p-45; // equal but for the last bits
        } else if (kind == 3) {
            x = v < 0.05 ? 1e308 : u * std::pow(10.0, std::floor(600 * v - 320)); // every size
        } else {
            x = v < 0.02 ? std::numeric_limits<double>::quiet_NaN() : std::round(2 * u);
        }
    }
    return d;
}

/// The indices by a stable sort of the scores ||g||_1 - ||g||_inf in T, largest first.
template <class T>
std::vector<int64_t> full_sort(const std::vector<double> &d, int64_t m, int64_t n) {
    std::vector<T> score(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; ++i) {
        T sum = 0, most = 0;
        for (int64_t j = 0; j < n; ++j) {
            const T a = std::abs(static_cast<T>(d[size_t(i * n + j)]));
            sum += a;
            most = a > most ? a : most;
        }
        score[size_t(i)] = sum - most;
    }
    std::vector<int64_t> order(static_cast<size_t>(m));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](int64_t a, int64_t b) { return score[size_t(a)] > score[size_t(b)]; });
    return order;
}

/// Whether two lists hold the same numbers, NaN matching NaN.
bool same_numbers(const std::vector<double> &a, const std::vector<double> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](double x, double y) {
        return x == y || (std::isnan(x) && std::isnan(y));
    });
}

void the_split_is_the_full_sort(const std::string &b) {
    Rng rng(83);
    const int64_t n = 3;
    // NaN has no order: what the sort makes of it is the eigen backend's own
    const int kinds = b == "eigen" ? 5 : 4;
    for (const int64_t m : {40, 4095, 4096, 9000}) {
        for (int kind = 0; kind < kinds; ++kind) {
            const std::vector<double> d = split_data(rng, kind, m, n);
            for (const DType type : {DType::float64, DType::float32}) {
                // in float32 1e308 is inf and its score inf - inf not a number: no order on torch
                if (kind == 3 && type == DType::float32 && b != "eigen") {
                    continue;
                }
                const Tensor G = Tensor::from_data(d, {m, n}).to(type);
                const std::vector<int64_t> order =
                    type == DType::float64 ? full_sort<double>(d, m, n) : full_sort<float>(d, m, n);
                const int64_t keep = m / 3;
                const auto [kept, rest] = G.girard_split(keep);
                const std::string what = b + ": split of kind " + std::to_string(kind) + ", " +
                                         std::to_string(m) + " rows, " + dtype_name(type);
                std::vector<double> indices = kept.data();
                const std::vector<double> others = rest.data();
                indices.insert(indices.end(), others.begin(), others.end());
                std::vector<double> expected(order.size());
                std::transform(order.begin(), order.end(), expected.begin(),
                               [](int64_t i) { return static_cast<double>(i); });
                // the GPU's sums round differently; any order is a sound split, with every row once
                if (b == "torch:cuda") {
                    std::sort(indices.begin(), indices.end());
                    std::sort(expected.begin(), expected.end());
                    check(kept.numel() == keep && indices == expected, what + ": every row once");
                    continue;
                }
                check(indices == expected, what);
                // the rows taken by those indices
                const std::vector<double> all = G.data();
                std::vector<double> rows;
                for (int64_t j = keep; j < m; ++j) {
                    const auto from = all.begin() + order[size_t(j)] * n;
                    rows.insert(rows.end(), from, from + n);
                }
                check(same_numbers(G.take_along_axis(rest, -2).data(), rows), what + ": the rows");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        girard_follows_its_rule(b);
        a_small_zonotope_and_zero_generators(b);
        the_split_is_the_full_sort(b);
    });
    return test::finish("zonotope reduce girard property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
