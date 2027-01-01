// level_set - a level set that encloses a polynomial zonotope
//
// The intersection of 2 min(n, factors) polynomial constraints and the box of the set. For every
// face a_k = -1 or 1 of the factors, a polynomial of degree at most order is fitted by linear
// programs to the sampled face (below 0, as close as possible) and samples of the set (below 0);
// its level is raised to the upper bound of the polynomial over the whole set, taken with Taylor
// models ("bnbAdv"), so that the constraint holds the set. The samples only choose the
// polynomial.
//
// Syntax:
//           LevelSet ls = pZ.level_set();
//           LevelSet ls = pZ.level_set(order);
//
// Inputs:
//           pZ - a polynomial zonotope
//           order - the degree of the polynomials, at least 1; optional, default 2
//
// Outputs:
//           ls - a level set that contains pZ
//
// Guarantee: outer
//
// See also: LevelSet::enclose_points, Taylm::evaluate

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/levelSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/level_set/private/priv_fit.h"

#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Samples -----------------------------------------------------------------------------------------

/// The part that is sampled: f(a) = c + sum_j G_j a^E_j over at most n factors.
struct Sampled {
    std::vector<double> c;
    std::vector<std::vector<double>> G;
    Exponents E;
    std::size_t factors = 0;
};

/// The rows of a tensor (h, n).
std::vector<std::vector<double>> aux_rows(const Tensor &T, std::size_t n) {
    const std::vector<double> v = T.data();
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; k + n <= v.size(); k += n) {
        rows.emplace_back(v.begin() + std::ptrdiff_t(k), v.begin() + std::ptrdiff_t(k + n));
    }
    return rows;
}

/// The indices of the values, the largest first, equal ones in their order.
std::vector<std::size_t> aux_descending(const std::vector<double> &value) {
    std::vector<std::size_t> order(value.size());
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return value[a] > value[b] || (value[a] == value[b] && a < b);
    });
    return order;
}

/// The squared length of a generator; a generator of even exponents only counts half as long.
double aux_length(const std::vector<double> &g, const std::vector<int> &e) {
    const bool even = std::all_of(e.begin(), e.end(), [](int x) { return x % 2 == 0; });
    double sum = 0;
    for (const double x : g) {
        sum += x * x * (even ? 0.25 : 1.0);
    }
    return sum;
}

/// The factors by the length of their generators, the longest first.
std::vector<std::size_t> aux_important(const Sampled &s) {
    std::vector<double> len(s.factors, 0.0);
    for (std::size_t j = 0; j < s.G.size(); ++j) {
        const double g = aux_length(s.G[j], s.E[j]);
        for (std::size_t k = 0; k < s.factors; ++k) {
            len[k] += s.E[j][k] > 0 ? g : 0.0;
        }
    }
    return aux_descending(len);
}

/// s with the factors picked, in that order.
Sampled aux_picked(const Sampled &s, const std::vector<std::size_t> &pick) {
    Sampled out{s.c, s.G, {}, pick.size()};
    for (const std::vector<int> &e : s.E) {
        std::vector<int> col;
        col.reserve(pick.size());
        for (const std::size_t k : pick) {
            col.push_back(e[k]);
        }
        out.E.push_back(col);
    }
    return out;
}

/// The longest independent generators as factors of their own, up to n factors.
void aux_add_independent(Sampled &s, const std::vector<std::vector<double>> &GI, std::size_t n) {
    std::vector<double> len;
    len.reserve(GI.size());
    for (const std::vector<double> &g : GI) {
        len.push_back(aux_length(g, {1}));
    }
    const std::vector<std::size_t> order = aux_descending(len);
    const std::size_t extra = std::min(order.size(), n - s.factors), before = s.factors;
    s.factors += extra;
    for (std::vector<int> &e : s.E) {
        e.resize(s.factors, 0);
    }
    for (std::size_t i = 0; i < extra; ++i) {
        s.G.push_back(GI[order[i]]);
        s.E.emplace_back(s.factors, 0);
        s.E.back()[before + i] = 1;
    }
}

/// The sampled part of pZ: its n most important factors, or all and then independent generators.
Sampled aux_sampled(const PolyZonotope &pz) {
    const auto n = std::size_t(pz.dim());
    Sampled s{pz.center().data(), aux_rows(pz.generators(), n), pz.exponents(),
              std::size_t(pz.num_factors())};
    std::vector<std::size_t> order = aux_important(s);
    order.resize(std::min(order.size(), n));
    const bool fewer = s.factors < n;
    s = aux_picked(s, order);
    if (fewer) {
        aux_add_independent(s, aux_rows(pz.independent_generators(), n), n);
    }
    return s;
}

/// The points of a grid over [-1, 1]^dims with at least 1000 points, the first axis fastest.
std::vector<std::vector<double>> aux_grid(std::size_t dims) {
    std::vector<int> num(dims, 1);
    std::size_t total = 1;
    for (std::size_t k = 1; total < 1000; ++k) {
        total = total / std::size_t(num[k % dims]) * std::size_t(num[k % dims] + 1);
        ++num[k % dims];
    }
    std::vector<std::vector<double>> points(1);
    for (std::size_t d = 0; d < dims; ++d) {
        std::vector<std::vector<double>> next;
        for (int i = 0; i < num[d]; ++i) {
            const double x = num[d] == 1 ? 0.0 : -1.0 + 2.0 * i / (num[d] - 1);
            for (std::vector<double> p : points) {
                p.push_back(x);
                next.push_back(p);
            }
        }
        points = next;
    }
    return points;
}

/// f at every factor point, appended to the flat points.
void aux_evaluate(const Sampled &s, const std::vector<std::vector<double>> &factors,
                  std::vector<double> &out) {
    for (const std::vector<double> &a : factors) {
        std::vector<double> x = s.c;
        for (std::size_t j = 0; j < s.G.size(); ++j) {
            double m = 1;
            for (std::size_t k = 0; k < a.size(); ++k) {
                m *= std::pow(a[k], s.E[j][k]);
            }
            for (std::size_t d = 0; d < x.size(); ++d) {
                x[d] += m * s.G[j][d];
            }
        }
        out.insert(out.end(), x.begin(), x.end());
    }
}

/// The factor points of the face a_k = sign, the other factors on a grid.
std::vector<std::vector<double>> aux_face(std::size_t factors, std::size_t k, double sign) {
    if (factors == 1) {
        return aux_grid(1);
    }
    std::vector<std::vector<double>> out = aux_grid(factors - 1);
    for (std::vector<double> &a : out) {
        a.insert(a.begin() + std::ptrdiff_t(k), sign);
    }
    return out;
}


// Constraints -------------------------------------------------------------------------------------

/// A polynomial f - level <= 0 and the sum of its distances to the samples of the face.
struct Constraint {
    tensor::Expr f = 0.0;
    double distance = INFINITY;
};

/// The center of the first `rows` points (n each).
std::vector<double> aux_mean(const std::vector<double> &points, std::size_t n, std::size_t rows) {
    std::vector<double> c(n, 0.0);
    for (std::size_t i = 0; i < rows * n; ++i) {
        c[i % n] += points[i] / double(rows);
    }
    return c;
}

/// The constraint of one degree for the points, the first `face` of them of the face.
Constraint aux_constraint(const PolyZonotope &pz, const std::vector<double> &points,
                          std::size_t face, int order) {
    const auto n = std::size_t(pz.dim());
    const std::vector<double> center = aux_mean(points, n, face);
    const std::vector<std::vector<int>> E = priv_exponents(int(n), order);
    const std::vector<double> D = priv_monomials(points, center, E);
    const std::vector<double> coeff = priv_fit_normalized(D, E.size(), face);
    const tensor::Expr f = priv_polynomial(coeff, E, center);
    const std::vector<Taylm> x = Taylm::from_poly_zonotope(pz);
    const double level = Taylm::evaluate(f, x).interval("bnbAdv").sup().data()[0];
    double distance = 0;
    for (std::size_t i = 0; i < face; ++i) {
        double value = -level;
        for (std::size_t j = 0; j < coeff.size(); ++j) {
            value += D[i * coeff.size() + j] * coeff[j];
        }
        distance += std::fabs(value);
    }
    return {f - level, distance};
}

/// The best constraint of the face over the degrees 1..order.
tensor::Expr aux_best(const PolyZonotope &pz, const std::vector<double> &points, std::size_t face,
                      int order) {
    Constraint best;
    for (int o = 1; o <= order; ++o) {
        const Constraint c = aux_constraint(pz, points, face, o);
        best = o == 1 || c.distance < best.distance ? c : best;
    }
    return best.f;
}

/// The constraints of all faces.
std::vector<tensor::Expr> aux_faces(const PolyZonotope &pz, int order) {
    const Sampled s = aux_sampled(pz);
    std::vector<tensor::Expr> eq;
    if (s.factors == 0) {
        return eq;
    }
    std::vector<double> inside;
    aux_evaluate(s, aux_grid(s.factors), inside);
    for (std::size_t i = 0; i < 2 * s.factors; ++i) {
        const std::vector<std::vector<double>> face =
            aux_face(s.factors, i / 2, i % 2 == 0 ? 1.0 : -1.0);
        std::vector<double> points;
        aux_evaluate(s, face, points);
        points.insert(points.end(), inside.begin(), inside.end());
        eq.push_back(aux_best(pz, points, face.size(), order));
    }
    return eq;
}

/// The two constraints of every side of the box of pZ.
void aux_add_box(std::vector<tensor::Expr> &eq, const PolyZonotope &pz) {
    const Interval box = priv_zonotope(pz).interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    for (std::size_t d = 0; d < lo.size(); ++d) {
        const tensor::Expr x = tensor::Expr::var(int(d));
        eq.push_back(x - hi[d]);
        eq.push_back(lo[d] - x);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::level_set are wrong.
void aux_check_inputs(int order) {
    if (order < 1) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet PolyZonotope::level_set(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order);
    }

    // 1. a constraint per face of the factors
    std::vector<tensor::Expr> eq = aux_faces(*this, order);
    // 2. and the box of the set
    aux_add_box(eq, *this);
    // 3. all together
    const std::vector<CompOp> ops(eq.size(), CompOp::le);
    return {eq, dim(), ops};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
