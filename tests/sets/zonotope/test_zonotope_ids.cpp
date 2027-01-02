// test_zonotope_ids - the identifiers of the generators of a zonotope

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's zonotopes have no identifiers
// PROPERTY: contSet/@zonotope/exactPlus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A value per factor; a factor that is asked for the first time gets a random one in [-1, 1].
struct Factors {
    Rng rng{7};
    std::map<int64_t, double> at;

    double operator()(int64_t id) {
        const auto found = at.find(id);
        return found != at.end() ? found->second : at[id] = rng.uniform(-1.0, 1.0);
    }
};

/// The point of Z for the factors (by identifier).
std::vector<double> point(const Zonotope &Z, Factors &f) {
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    std::vector<double> p = c;
    for (std::size_t k = 0; k < Z.ids().size(); ++k) {
        const double b = f(Z.ids()[k]);
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] += b * G[k * p.size() + i];
        }
    }
    return p;
}

/// Whether p is a point of S in which the generators of the identifiers `fixed` have the factors f.
bool holds(const Zonotope &S, const std::set<int64_t> &fixed, Factors &f,
           const std::vector<double> &p) {
    const std::vector<double> G = S.generators().data();
    std::vector<double> c = S.center().data(), rest;
    const std::size_t n = c.size();
    for (std::size_t k = 0; k < S.ids().size(); ++k) {
        const bool tied = fixed.contains(S.ids()[k]);
        for (std::size_t i = 0; i < n; ++i) {
            if (tied) {
                c[i] += f(S.ids()[k]) * G[k * n + i];
            } else {
                rest.push_back(G[k * n + i]);
            }
        }
    }
    const Zonotope slice(Tensor::like(S.center(), c, {int64_t(n)}),
                         Tensor::like(S.center(), rest, {int64_t(rest.size() / n), int64_t(n)}));
    const Tensor q = Tensor::like(S.center(), p, {int64_t(n)});
    return slice.contains(q, "exact", 1e-7).all();
}

std::set<int64_t> set_of(const Zonotope &Z) { return {Z.ids().begin(), Z.ids().end()}; }

/// The number of generators of R with an identifier of Z.
int64_t kept(const Zonotope &R, const Zonotope &Z) {
    const std::set<int64_t> old = set_of(Z);
    return std::count_if(R.ids().begin(), R.ids().end(),
                         [&](int64_t id) { return old.contains(id); });
}

/// One identifier per generator, all different.
bool well_formed(const Zonotope &R) {
    return R.has_ids() && int64_t(R.ids().size()) == R.nr_generators() &&
           int64_t(set_of(R).size()) == R.nr_generators();
}

bool near(const std::vector<double> &a, const std::vector<double> &b) {
    bool same = a.size() == b.size();
    for (std::size_t i = 0; same && i < a.size(); ++i) {
        same = std::abs(a[i] - b[i]) <= 1e-9 * (1 + std::abs(b[i]));
    }
    return same;
}

bool same_numbers(const Zonotope &A, const Zonotope &B) {
    return A.center().data() == B.center().data() && A.generators().data() == B.generators().data();
}

bool is_zero(const Zonotope &Z) {
    const std::vector<double> c = Z.center().data(), G = Z.generators().data();
    const auto zero = [](double x) { return std::abs(x) < 1e-12; };
    return std::all_of(c.begin(), c.end(), zero) && std::all_of(G.begin(), G.end(), zero);
}

/// A random zonotope with identifiers, and the same without.
struct Both {
    Zonotope tied, plain;
};

Both random_set(Rng &rng, int64_t n, int64_t h) {
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, h);
    return {Zonotope(Z.center(), Z.generators(), PolyZonotope::fresh_ids(h)), Z};
}

/// The constructor, the accessors and the refused identifiers.
void construction(const std::string &b) {
    const Tensor c = vec({1.0, 2.0}), G({{1.0, 0.0}, {0.0, 1.0}});
    const Zonotope Z(c, G, {41, 7});
    check(Z.has_ids() && Z.ids() == std::vector<int64_t>({41, 7}), b + ": ids as given");
    check(!Zonotope(c, G).has_ids() && Zonotope(c, G).ids().empty(), b + ": none by default");
    check(PolyZonotope::fresh_ids(1)[0] > 41, b + ": the counter counts on above");
    check(test::raises([&] { Zonotope(c, G, {1}); }, Error::wrong_input_in_constructor),
          b + ": one per generator");
    check(test::raises([&] { Zonotope(c, G, {1, 1}); }, Error::wrong_input_in_constructor),
          b + ": all different");
    const Zonotope point(c, Tensor::zeros({0, 2}), std::vector<int64_t>{});
    check(point.has_ids() && point.ids().empty(), b + ": no generators");
    const Zonotope copy = Z; // NOLINT(performance-unnecessary-copy-initialization): the test
    check(copy.ids() == Z.ids(), b + ": a copy");
    const std::string code = print(Z, Format::python);
    check(code.find("id=[41, 7]") != std::string::npos, b + ": printed code");
    check(print(Z, Format::matlab).find("41") == std::string::npos, b + ": MATLAB has none");
    check(to_json(Z.record()).find("\"id\"") != std::string::npos, b + ": JSON");
    check(to_json(Zonotope(c, G).record()).find("\"id\"") == std::string::npos,
          b + ": JSON without");
}

/// Operations that keep every factor: the image of the point is the point of the image.
void kept_operations(const std::string &b) {
    Rng rng(11);
    for (int trial = 0; trial < 3; ++trial) {
        const auto [Z, P] = random_set(rng, 3, 5);
        const Tensor M = Tensor({{1.0, 2.0, 0.0}, {0.0, -1.0, 1.0}});
        const Tensor v = vec({1.0, -2.0, 3.0});
        Factors f;
        const std::vector<double> x = point(Z, f);
        const Tensor p = Tensor::like(v, x, {3});
        const auto same = [&](const Zonotope &R, const Tensor &want, const std::string &name) {
            check(R.ids() == Z.ids(), b + ": " + name + " keeps the ids");
            check(near(point(R, f), want.data()), b + ": " + name + " keeps the factors");
        };
        // linear maps, shifts and rotations
        same(Z.linear_map(M), M.matmul(p.expand_dims(-1)).squeeze(-1), "linear_map");
        same(Z * -2.5, p * -2.5, "scaling");
        same(-Z, p * -1.0, "negation");
        same(Z + v, p + v, "shift");
        const double co = std::cos(0.7), si = std::sin(0.7);
        same(Z.rotate({0, 2}, 0.7),
             Tensor::like(v, {co * x[0] - si * x[2], x[1], si * x[0] + co * x[2]}, {3}), "rotate");
        same(Z.lift(3, {2, 0, 1}), Tensor::like(v, {x[1], x[2], x[0]}, {3}), "lift");
        same(Z.cart_prod(vec({5.0})), Tensor::like(v, {x[0], x[1], x[2], 5.0}, {4}),
             "cart_prod with a point");
        same(Zonotope::cart_prod(vec({5.0}), Z), Tensor::like(v, {5.0, x[0], x[1], x[2]}, {4}),
             "cart_prod of a point");
        // the remaining relabellings
        same(Z.compact(), p, "compact");
        // embeddings, projections and relabellings of matrices
        same(Z.project_high_dim(4, {3, 0, 1}), Tensor::like(v, {x[1], x[2], 0.0, x[0]}, {4}),
             "project_high_dim");
        const Zonotope projected = Z.project({2, 0}).as<Zonotope>();
        same(projected, Tensor::like(v, {x[2], x[0]}, {2}), "project");
        same(Z.mink_diff(vec({1.0, 1.0, 1.0})), p - vec({1.0, 1.0, 1.0}), "minus a point");
        same(Z.mat_zonotope().stacked(), p, "mat_zonotope and stacked");
        same(Z.mat_zonotope().transpose().reshape(3, 1).stacked(), p, "transpose and reshape");

        // exact_plus by identifiers, also after plus, a map and the conversion and back
        const Zonotope W = random_set(rng, 3, 2).tied;
        const Zonotope A = (Z + W).linear_map(M);
        check(is_zero(A.exact_plus(-A)), b + ": A - A is zero");
        const Zonotope back = Z.poly_zonotope().zonotope();
        check(back.ids() == Z.ids() && same_numbers(back, Z), b + ": there and back");
        check(is_zero(Z.exact_plus(-back)), b + ": Z - Z after the conversion");
        const Zonotope back2 = PolyZonotope(A).zonotope().project({1}).as<Zonotope>();
        check(is_zero(A.project({1}).as<Zonotope>().exact_plus(-back2)),
              b + ": after projection and conversion");
        // reordered generators are matched by identifier
        const Zonotope turned(Z.center(), Z.generators().take({4, 3, 2, 1, 0}, -2),
                              {Z.ids().rbegin(), Z.ids().rend()});
        check(is_zero(Z.exact_plus(-turned)), b + ": matched by id, not by position");
        const Zonotope both = Z.exact_plus(W);
        check(well_formed(both) && both.nr_generators() == 7, b + ": other factors are appended");
    }
}

/// plus, cart_prod and the box of an interval give the second operand new factors.
void new_factors(const std::string &b) {
    Rng rng(13);
    const auto [Z, P] = random_set(rng, 2, 3);
    const Zonotope S = Z + Z;
    check(well_formed(S) && kept(S, Z) == 3 && S.ids()[0] == Z.ids()[0] && S.ids()[3] != Z.ids()[0],
          b + ": plus of a set with itself is independent");
    const Zonotope mixed = P + Z;
    check(well_formed(mixed) && kept(mixed, Z) == 0, b + ": the first set had none");
    check(same_numbers(mixed, P + P) && !(P + P).has_ids(), b + ": the numbers as without");
    const Zonotope C = Z.cart_prod(Z);
    check(well_formed(C) && kept(C, Z) == 3, b + ": cart_prod");
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 2.0}));
    for (const Zonotope &R : {Z + I, I + Z,
                              Z.linear_map(Interval::matrix(Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                                                            Tensor({{2.0, 0.0}, {0.0, 1.0}})))}) {
        check(well_formed(R) && kept(R, Z) == 3 && R.ids()[0] == Z.ids()[0], b + ": interval");
    }
    // operations whose generators are all new
    const std::vector<Tensor> Q{Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{0.0, 1.0}, {1.0, 0.0}})};
    for (const Zonotope &R :
         {Z.box(), Z.abs(), Z.quad_map(Q), Z.quad_map(Z, Q), Z.mink_diff(Z * 0.1), Z.intersect(Z),
          Z.unite(Z * 2.0), Z.unite(vec({0.0, 0.0})),
          Z.intersect_strip(Tensor({{1.0, 0.0}}), vec({10.0}), vec({0.0}))}) {
        check(well_formed(R) && kept(R, Z) == 0, b + ": new factors only");
    }
}

/// exact_plus: the mixed cases.
void exact_plus_rules(const std::string &b) {
    const Tensor c = vec({0.0, 0.0});
    const Zonotope Z(c, Tensor({{1.0, 0.0}, {0.0, 1.0}}), {101, 102});
    const Zonotope plain(c, Tensor({{2.0, 0.0}, {0.0, 2.0}, {1.0, 1.0}}));
    check(test::raises([&] { Z.exact_plus(plain); }, Error::wrong_value), b + ": one without");
    check(test::raises([&] { plain.exact_plus(Z); }, Error::wrong_value), b + ": one without, 2");
    const Zonotope S = Z.exact_plus(plain, 1);
    check(well_formed(S) && S.nr_generators() == 4 && S.ids()[1] == 102 && S.ids()[0] != 101,
          b + ": by position a pair of different factors is a new one");
    const Zonotope T = Z.exact_plus(Z, 1);
    check(well_formed(T) && T.ids()[0] == 101 && T.ids()[1] == 102 && T.ids()[2] != 102,
          b + ": by position a repeated factor is used once");
    check(!plain.exact_plus(plain).has_ids(), b + ": none");
    ChecksScope off(false);
    check(Z.exact_plus(plain).nr_generators() == 3, b + ": checks off, by position");
}

/// After a reduction, and for enclosures of two sets, consistently sampled points are enclosed.
void reductions(const std::string &b) {
    Rng rng(17);
    const std::vector<std::string> methods{
        "girard",         "pca",        "scott",        "combastel", "valero",
        "constOpt",       "sadraddini", "scale",        "methA",     "methB",
        "methC",          "cluster",    "redistribute", "methF",     "scaleHausdorff",
        "adaptive",       "minVolume",  "VSF",          "TSF",       "shortestGenVol",
        "shortestGenTSF", "scalingDet"};
    std::map<std::string, int64_t> tied;
    // the reduced set plus a second one with the same factors
    for (int trial = 0; trial < 3; ++trial) {
        const auto [Z, P] = random_set(rng, 2, 7);
        const Zonotope W = Z.linear_map(Tensor({{0.5, 1.0}, {-1.0, 0.25}}));
        for (const std::string &method : methods) {
            const double order = method == "adaptive" ? 0.1 : 2.0;
            const Zonotope R = Z.reduce(method, order);
            check(well_formed(R), b + ": " + method + ", ids");
            check(same_numbers(R, P.reduce(method, order)) && !P.reduce(method, order).has_ids(),
                  b + ": " + method + ", the numbers as without");
            tied[method] += kept(R, Z);
            // for sampled factors the sum lies in the slice of S at Z's factors
            const Zonotope S = R.exact_plus(W);
            Factors f;
            bool inside = true;
            for (int k = 0; k < 20; ++k) {
                f.at.clear();
                std::vector<double> x = point(Z, f);
                const std::vector<double> y = point(W, f);
                for (std::size_t i = 0; i < x.size(); ++i) {
                    x[i] += y[i];
                }
                inside = inside && holds(S, set_of(Z), f, x);
            }
            check(inside, b + ": " + method + ", the sum with the same factors is enclosed");
        }
    }
    // the methods that keep generators really do
    for (const std::string method :
         {"girard", "pca", "combastel", "valero", "scott", "methA", "cluster", "adaptive",
          "constOpt", "minVolume", "shortestGenTSF"}) {
        check(tied[method] > 0, b + ": " + method + " keeps some generators");
    }
    // counts of kept generators, and the cases without a reduction
    const auto [Z, P] = random_set(rng, 2, 7);
    check(kept(Z.reduce(2), Z) == 2 && kept(Z.reduce_idx({0, 3}), Z) == 5, b + ": the counts");
    for (const Zonotope &R : Z.reduce_meth_e(2)) {
        check(well_formed(R) && kept(R, Z) == 0, b + ": methE");
    }
    check(Z.reduce(5).ids() == Z.ids(), b + ": nothing to reduce");
    const Zonotope none(vec({1.0, 2.0}), Tensor::zeros({0, 2}), std::vector<int64_t>{});
    for (const std::string &method : methods) {
        if (method != "constOpt") {
            const Zonotope R = none.reduce(method, method == "adaptive" ? 0.1 : 1.0);
            check(well_formed(R) && R.generators().abs().sum(0).sum(0).item() == 0,
                  b + ": " + method + " of a point");
        }
    }
}

/// A zonotope inside: its points are points of the set with the same kept factors.
void under_approximations(const std::string &b) {
    Rng rng(19);
    for (const std::string method : {"yang", "raghuraman", "kochdumper"}) {
        const auto [Z, P] = random_set(rng, 2, 7);
        const Zonotope R = Z.reduce_under_approx(method, 2.0);
        check(well_formed(R), b + ": " + method + ", ids");
        check(same_numbers(R, P.reduce_under_approx(method, 2.0)), b + ": " + method + ", numbers");
        check(method == "raghuraman" || kept(R, Z) > 0, b + ": " + method + " keeps some");
        std::set<int64_t> fixed;
        for (const int64_t id : R.ids()) {
            if (set_of(Z).contains(id)) {
                fixed.insert(id);
            }
        }
        Factors f;
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            f.at.clear();
            const std::vector<double> x = point(R, f);
            inside = inside && holds(Z, fixed, f, x);
        }
        check(inside, b + ": " + method + " lies inside with the same factors");
    }
}

/// enclose, convex_hull, linear_combination, split, compact "all" and the polynomial zonotope.
void enclosures(const std::string &b) {
    Rng rng(23);
    for (int trial = 0; trial < 3; ++trial) {
        const auto [Z, P] = random_set(rng, 2, 4);
        const Zonotope Z2 = Z.linear_map(Tensor({{0.0, -1.0}, {1.0, 0.5}})) + vec({1.0, 2.0});
        const Zonotope more = Z2 + random_set(rng, 2, 2).tied;
        const auto between = [&](const Zonotope &R, const Zonotope &second,
                                 const std::string &name) {
            check(well_formed(R), b + ": " + name + ", ids");
            Factors f;
            // a point between one of each set, both at the same factors
            bool inside = true;
            std::set<int64_t> fixed = set_of(Z);
            for (int k = 0; k < 20; ++k) {
                f.at.clear();
                const std::vector<double> x = point(Z, f), y = point(second, f);
                const double l = rng.uniform(0.0, 1.0);
                std::vector<double> z(x.size());
                for (std::size_t i = 0; i < x.size(); ++i) {
                    z[i] = l * x[i] + (1 - l) * y[i];
                }
                inside = inside && holds(R, fixed, f, z);
            }
            check(inside, b + ": " + name + " with the same factors");
        };
        // enclosures of two sets with shared factors
        between(Z.enclose(Z2), Z2, "enclose");
        between(Z.enclose(more), more, "enclose a longer set");
        between(more.enclose(Z), more, "enclose a shorter set");
        // a point and equal generator counts
        between(Z.convex_hull(vec({3.0, 3.0})),
                Zonotope(vec({3.0, 3.0}), Tensor::zeros({0, 2}), std::vector<int64_t>{}),
                "convex_hull with a point");
        between(Z.linear_combination(Z2), Z2, "linear_combination");
        check(kept(Z.enclose(Z2), Z) == 4 && kept(Z.linear_combination(Z2), Z) == 4,
              b + ": shared factors stay");

        // halves: every point of Z is in one of them with the other factors as they were
        const auto halves = [&](const std::pair<Zonotope, Zonotope> &pieces, const std::string &s) {
            check(well_formed(pieces.first) && well_formed(pieces.second), b + ": " + s);
            Factors f;
            bool inside = true;
            for (int k = 0; k < 20; ++k) {
                f.at.clear();
                const std::vector<double> x = point(Z, f);
                inside = inside && (holds(pieces.first, set_of(Z), f, x) ||
                                    holds(pieces.second, set_of(Z), f, x));
            }
            check(inside, b + ": " + s + " with the same factors");
        };
        // every kind of split
        halves(Z.split_first_gen(), "split_first_gen");
        halves(Z.split_longest_gen(), "split_longest_gen");
        halves(Z.split(vec({1.0, 1.0})), "split by a direction");
        halves(Z.split(0), "split of the box");
        check(kept(Z.split_longest_gen().first, Z) == 3, b + ": the halved one is new");

        // parallel generators: the merged ones are new, the others stay
        const Tensor G =
            Tensor::concat({Z.generators(), Z.generators().slice(-2, 0, 2) * -0.5}, -2);
        const Zonotope doubled(Z.center(), G, PolyZonotope::fresh_ids(6));
        const Zonotope merged = doubled.compact("all");
        check(well_formed(merged) && merged.nr_generators() == 4 && kept(merged, doubled) == 2,
              b + ": compact all");

        // a polynomial zonotope: factors a, b; the generators a, b, a^2 and a b
        const std::vector<int64_t> id = PolyZonotope::fresh_ids(2);
        const PolyZonotope poly(Z.center(), Z.generators().slice(-2, 0, 4), Tensor::zeros({0, 2}),
                                {{1, 0}, {0, 1}, {2, 0}, {1, 1}}, id);
        const Zonotope E = poly.zonotope();
        check(well_formed(E) && std::count(E.ids().begin(), E.ids().end(), id[0]) == 1 &&
                  std::count(E.ids().begin(), E.ids().end(), id[1]) == 1,
              b + ": one factor of exponent 1 keeps its id");
        // its points, with the polynomial evaluated by hand
        Factors f;
        bool inside = true;
        const std::vector<double> c = Z.center().data(), g = Z.generators().data();
        for (int k = 0; k < 20; ++k) {
            f.at.clear();
            const double x = f(id[0]), y = f(id[1]);
            std::vector<double> z(2);
            for (std::size_t i = 0; i < 2; ++i) {
                z[i] = c[i] + g[i] * x + g[2 + i] * y + g[4 + i] * x * x + g[6 + i] * x * y;
            }
            inside = inside && holds(E, {id[0], id[1]}, f, z);
        }
        check(inside, b + ": the zonotope of a polynomial zonotope with the same factors");
    }
}

/// Batches, matrix zonotopes, an own reduction and tensors keep or drop as they should.
void shapes(const std::string &b) {
    const Tensor c = vec({0.0, 0.0});
    const Zonotope A(c, Tensor({{3.0, 0.0}, {0.0, 2.0}}), {201, 202});
    const Zonotope B(c, Tensor({{1.0, 0.0}}), {201});
    const Zonotope stacked = Zonotope::stack({A, B});
    check(stacked.ids() == A.ids(), b + ": a batch with common ids");
    const Zonotope other(c, Tensor({{1.0, 0.0}, {1.0, 1.0}}), {201, 203});
    const Zonotope differ = Zonotope::stack({A, other});
    check(well_formed(differ) && differ.ids()[0] == 201 && differ.ids()[1] != 202 &&
              differ.ids()[1] != 203,
          b + ": ids that are not common are new");
    check(!Zonotope::stack({Zonotope(c, A.generators()), Zonotope(c, A.generators())}).has_ids(),
          b + ": a batch without");
    check((stacked + vec({1.0, 1.0})).ids() == A.ids(), b + ": a shifted batch");
    check(is_zero(stacked.exact_plus(-stacked)), b + ": a batch minus itself");

    // tensors, and the reduction of a scope
    const Zonotope image = Zonotope::tensor(Tensor::zeros({2, 1, 2}), Tensor::zeros({3, 2, 1, 2}),
                                            {2, 1, 2}, {1, 2, 3});
    check(image.ids() == std::vector<int64_t>({1, 2, 3}), b + ": tensors");
    check((image * 2.0).ids() == image.ids() && (image + image).nr_generators() == 6 &&
              well_formed(image + image),
          b + ": operations on tensors");
    check(test::raises(
              [&] {
                  Zonotope::tensor(Tensor::zeros({2, 2}), Tensor::zeros({1, 2, 2}), {2, 2}, {1, 2});
              },
              Error::wrong_input_in_constructor),
          b + ": tensor, one per generator");

    const ReductionScope scope("own box",
                               [](const Zonotope &Z, int) { return Z.interval().zonotope(); });
    const Zonotope reduced =
        Zonotope(c, Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}), {1, 2, 3}).reduce(1);
    check(well_formed(reduced), b + ": the result of an own reduction has new ids");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        construction(b);
        kept_operations(b);
        new_factors(b);
        exact_plus_rules(b);
        reductions(b);
        under_approximations(b);
        enclosures(b);
        shapes(b);
    });
    return test::finish("zonotope ids");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
