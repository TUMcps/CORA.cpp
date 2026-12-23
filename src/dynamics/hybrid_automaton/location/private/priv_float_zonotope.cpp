// priv_float_zonotope - a zonotope with an error box in doubles, as the proven hybrid reach has it
//
// The sets of the proven hybrid reach are zonotopes <c, G> plus a box e that holds every rounding
// error, on the host. The operations are a proven definition at nearest rounding, bit for bit: a
// sum over an index runs from the last index down, a fold over a list from its first element, and
// the difference of the two roundings of a number x is written x - x (0, but NaN for an overflow,
// so that the box shows it). A bundle is the intersection of its members.
//
// Syntax:
//           FloatZono Y = priv_float_plus(priv_float_map(M, rows, Z), V);
//           Box I = priv_float_box(Z);
//           double h = priv_float_support(Z, a);
//           Set S = priv_float_set(bundle, like);
//
// See also: priv_float_con_zonotope, priv_sound_visit

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the host sets of the proven hybrid reach
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: ContSet/Zonotope/Float/Operations/Basic.lean
// CORALean: ContSet/Zonotope/Float/Operations/ReduceGirard.lean
// CORALean: ContSet/ZonoBundle/Float/Operations/BoxMeet.lean
// CORALean: ContSet/ContSet/Operations/ProjectOnHyperplaneFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum of |g_i| over the generators, per coordinate (radius).
HostVec aux_radius(const std::vector<HostVec> &G, std::size_t n) {
    HostVec r(n, 0.0);
    for (std::size_t g = G.size(); g-- > 0;) {
        for (std::size_t i = 0; i < n; ++i) {
            r[i] = lean_absolute(G[g][i]) + r[i];
        }
    }
    return r;
}

/// Whether some value is not finite: its two roundings then differ by NaN.
bool aux_overflows(const HostVec &v) {
    return std::any_of(v.begin(), v.end(), [](double x) { return !std::isfinite(x); });
}

/// The error of the values c and G of a sum or a product, 0 at nearest and NaN on an overflow,
/// added to the box e.
void aux_add_rounding(Box &e, const HostVec &c, const std::vector<HostVec> &G) {
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double r = lean_sum(int64_t(G.size()), [&](int64_t g) {
            const double x = G[std::size_t(g)][i];
            return lean_absolute(x - x);
        });
        e.first[i] = e.first[i] + ((c[i] - c[i]) + -r);
        e.second[i] = e.second[i] + ((c[i] - c[i]) + r);
    }
}

/// The box I under M: the smaller and the larger product per entry, summed (Interval.mtimes).
Box aux_map_box(const HostVec &M, const Box &I) {
    const std::size_t n = I.first.size(), rows = M.size() / n;
    Box out{HostVec(rows, 0.0), HostVec(rows, 0.0)};
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = n; k-- > 0;) {
            const double a = M[i * n + k] * I.first[k], b = M[i * n + k] * I.second[k];
            out.first[i] = lean_minimum(a, b) + out.first[i];
            out.second[i] = lean_maximum(a, b) + out.second[i];
        }
    }
    return out;
}

/// The generators with the entries of r on a diagonal behind them.
void aux_append_diagonal(std::vector<HostVec> &G, const HostVec &r) {
    for (std::size_t i = 0; i < r.size(); ++i) {
        HostVec g(r.size(), 0.0);
        g[i] = r[i];
        G.push_back(std::move(g));
    }
}

/// Girard's metric of a generator: its 1-norm less its largest entry, summed from the last.
double aux_metric(const HostVec &g) {
    const auto n = int64_t(g.size());
    const double sum = lean_sum(n, [&](int64_t i) { return lean_absolute(g[std::size_t(i)]); });
    return sum - lean_max_over(n, [&](int64_t i) { return lean_absolute(g[std::size_t(i)]); });
}

/// Whether the box is the point 0.
bool aux_zero(const Box &e) {
    for (std::size_t i = 0; i < e.first.size(); ++i) {
        if (!(e.second[i] <= 0.0 && 0.0 <= e.first[i])) {
            return false;
        }
    }
    return true;
}


// The parts of the operations ---------------------------------------------------------------------

/// The projector I - c c' (n, n), and how far its halved sum of two roundings is off them: 0, or
/// NaN where the half of a subnormal is.
struct Projector {
    HostVec P, gap;
};

Projector aux_projector(const HostVec &c) {
    const std::size_t n = c.size();
    Projector out{HostVec(n * n), HostVec(n * n)};
    for (std::size_t i = 0; i < n * n; ++i) {
        const double x = (i / n == i % n ? 1.0 : 0.0) - c[i / n] * c[i % n];
        out.P[i] = lean_half(x + x);
        out.gap[i] = lean_maximum(lean_absolute(x - out.P[i]), lean_absolute(x - out.P[i]));
    }
    return out;
}

/// gap x for the (n, n) matrix, each row summed from the last index.
HostVec aux_gap_times(const HostVec &gap, const HostVec &x) {
    const std::size_t n = x.size();
    HostVec out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = lean_sum(
            int64_t(n), [&](int64_t j) { return gap[i * n + std::size_t(j)] * x[std::size_t(j)]; });
    }
    return out;
}

/// The largest absolute value over each side of the box.
HostVec aux_magnitude(const Box &e) {
    HostVec r(e.first.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = lean_maximum(lean_absolute(e.first[i]), lean_absolute(e.second[i]));
    }
    return r;
}

/// The largest absolute value |c| + sum |g_i| of the zonotope <c, G> per coordinate.
HostVec aux_magnitude(const FloatZono &Z) {
    HostVec r = aux_radius(Z.G, Z.c.size());
    for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = lean_absolute(Z.c[i]) + r[i];
    }
    return r;
}

/// The indices of the generators by decreasing metric, equal ones in their order.
std::vector<std::size_t> aux_ranked(const std::vector<HostVec> &G) {
    HostVec metric(G.size());
    std::transform(G.begin(), G.end(), metric.begin(), aux_metric);
    std::vector<std::size_t> rank(G.size());
    std::iota(rank.begin(), rank.end(), std::size_t{0});
    std::stable_sort(rank.begin(), rank.end(),
                     [&](std::size_t i, std::size_t j) { return metric[j] < metric[i]; });
    return rank;
}

/// The zonotope of the library, the error box, if there is one, as generators.
Zonotope aux_library(const FloatZono &Z, const Tensor &like) {
    const FloatZono Y = priv_float_absorbed(Z);
    const auto n = int64_t(Y.c.size()), h = int64_t(Y.G.size());
    HostVec rows;
    rows.reserve(std::size_t(n * h));
    for (const HostVec &g : Y.G) {
        rows.insert(rows.end(), g.begin(), g.end());
    }
    return Zonotope(Tensor::like(like, Y.c, {n}), Tensor::like(like, rows, {h, n}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Vectors and matrices ----------------------------------------------------------------------------

double priv_float_dot(const HostVec &a, const HostVec &b) {
    // 1. each product and each sum rounded, from the last index
    return lean_sum(int64_t(a.size()),
                    [&](int64_t i) { return a[std::size_t(i)] * b[std::size_t(i)]; });
}

HostVec priv_float_negated(const HostVec &a) {
    // 1. the signs changed
    HostVec out(a.size());
    std::transform(a.begin(), a.end(), out.begin(), [](double x) { return -x; });
    return out;
}

HostVec priv_float_times(const HostVec &M, const HostVec &x) {
    // 1. the number of rows
    const std::size_t n = x.size(), rows = M.size() / n;
    HostVec y(rows, 0.0);
    // 2. each row times x, summed from the last index
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = n; k-- > 0;) {
            y[i] = M[i * n + k] * x[k] + y[i];
        }
    }
    // 3. the product
    return y;
}

HostVec priv_float_transposed(const HostVec &M, std::size_t cols) {
    // 1. the number of rows
    const std::size_t rows = M.size() / cols;
    HostVec out(M.size());
    // 2. the entries with their indices exchanged
    for (std::size_t i = 0; i < M.size(); ++i) {
        out[(i % cols) * rows + i / cols] = M[i];
    }
    // 3. the transpose
    return out;
}


// The operations ----------------------------------------------------------------------------------

FloatZono priv_float_map(const HostVec &M, const FloatZono &Z) {
    // 1. the center and each generator under M
    FloatZono out = priv_float_point(priv_float_times(M, Z.c));
    std::transform(Z.G.begin(), Z.G.end(), std::back_inserter(out.G),
                   [&](const HostVec &g) { return priv_float_times(M, g); });
    // 2. the error box under M, and the rounding of the products
    out.e = aux_map_box(M, Z.e);
    aux_add_rounding(out.e, out.c, out.G);
    // 3. the image
    return out;
}

FloatZono priv_float_plus(const FloatZono &Y, const FloatZono &Z) {
    // 1. the generators of both
    FloatZono out = Y;
    out.G.insert(out.G.end(), Z.G.begin(), Z.G.end());
    // 2. the centers and the error boxes added, and the rounding of the centers
    for (std::size_t i = 0; i < out.c.size(); ++i) {
        out.c[i] = Y.c[i] + Z.c[i];
        out.e.first[i] = (Y.e.first[i] + Z.e.first[i]) + (out.c[i] - out.c[i]);
        out.e.second[i] = (Y.e.second[i] + Z.e.second[i]) + (out.c[i] - out.c[i]);
    }
    // 3. the sum
    return out;
}

FloatZono priv_float_point(const HostVec &w) {
    // 1. no generators and no error
    return {w, {}, {HostVec(w.size(), 0.0), HostVec(w.size(), 0.0)}};
}

FloatZono priv_float_project(const FloatZono &Z, const HostVec &c, double d) {
    // 1. the projector I - c c'
    const Projector I = aux_projector(c);
    // 2. the image under it, the gap to the halved sum over <c, G> as n generators
    FloatZono out = priv_float_map(I.P, Z);
    aux_append_diagonal(out.G, aux_gap_times(I.gap, aux_magnitude(Z)));
    // 3. and over the error box into the box
    const HostVec r = aux_gap_times(I.gap, aux_magnitude(Z.e)), l = priv_float_negated(r);
    std::transform(out.e.first.begin(), out.e.first.end(), l.begin(), out.e.first.begin(),
                   std::plus<>());
    std::transform(out.e.second.begin(), out.e.second.end(), r.begin(), out.e.second.begin(),
                   std::plus<>());
    // 4. the offset d c as the zonotope of a point box
    HostVec offset(c.size());
    std::transform(c.begin(), c.end(), offset.begin(), [&](double x) { return d * x; });
    return priv_float_plus(out, priv_float_of_box({offset, offset}));
}

Box priv_float_box(const FloatZono &Z) {
    // 1. the sum of the absolute generators
    const std::size_t n = Z.c.size();
    const HostVec r = aux_radius(Z.G, n);
    Box I{HostVec(n), HostVec(n)};
    // 2. the center less and plus it, then the error box
    for (std::size_t i = 0; i < n; ++i) {
        I.first[i] = (Z.c[i] - r[i]) + Z.e.first[i];
        I.second[i] = (Z.c[i] + r[i]) + Z.e.second[i];
    }
    // 3. the box
    return I;
}

double priv_float_support(const FloatZono &Z, const HostVec &a) {
    // 1. the bound over <c, G>
    const double spread = lean_sum(int64_t(Z.G.size()), [&](int64_t g) {
        const double x = priv_float_dot(a, Z.G[std::size_t(g)]);
        return lean_maximum(x, -x);
    });
    const double nominal = priv_float_dot(a, Z.c) + spread;
    // 2. the bound over the error box
    const double error = lean_sum(int64_t(a.size()), [&](int64_t j) {
        const std::size_t k = std::size_t(j);
        return lean_maximum(a[k] * Z.e.second[k], a[k] * Z.e.first[k]);
    });
    // 3. their sum
    return nominal + error;
}

double priv_float_support(const FloatBundle &B, const HostVec &a) {
    // 1. the bound of the first member
    double least = priv_float_support(B.front(), a);
    // 2. the least of all, folded from the last member
    for (std::size_t i = B.size(); i-- > 0;) {
        least = lean_minimum(priv_float_support(B[i], a), least);
    }
    // 3. the bound
    return least;
}

FloatZono priv_float_of_box(const Box &I) {
    // 1. the center, and the radii that reach both ends
    FloatZono Z = priv_float_point(HostVec(I.first.size()));
    HostVec r(I.first.size());
    // 2. half a subnormal is NaN: the product instead
    for (std::size_t i = 0; i < r.size(); ++i) {
        const double sum = I.first[i] + I.second[i], half = lean_half(sum);
        Z.c[i] = half <= half ? half : sum * 0.5;
        r[i] = lean_maximum(I.second[i] - Z.c[i], Z.c[i] - I.first[i]);
    }
    // 3. a generator per axis
    aux_append_diagonal(Z.G, r);
    return Z;
}

FloatZono priv_float_reduce(const FloatZono &Z, int order) {
    // 1. the generators that stay: (order - 1) n of the largest metric
    const std::size_t n = Z.c.size(), h = Z.G.size(), o = std::size_t(std::max(order, 0));
    const std::size_t keep = (o > 0 ? o - 1 : 0) * n;
    // 2. nothing to reduce
    if (!(o * n < h)) {
        return Z;
    }
    // 3. the generators by decreasing metric, the first ones apart from the rest
    FloatZono out{Z.c, {}, Z.e};
    std::vector<HostVec> rest;
    // 4. one after the other
    for (const std::size_t g : aux_ranked(Z.G)) {
        (out.G.size() < keep ? out.G : rest).push_back(Z.G[g]);
    }
    // 5. the rest becomes a box
    aux_append_diagonal(out.G, aux_radius(rest, n));
    return out;
}

FloatZono priv_float_absorbed(const FloatZono &Z) {
    // 1. nothing to absorb
    if (aux_zero(Z.e)) {
        return Z;
    }
    // 2. the larger end of each side as a generator
    FloatZono out = priv_float_point(Z.c);
    out.G = Z.G;
    aux_append_diagonal(out.G, aux_magnitude(Z.e));
    // 3. the zonotope without an error box
    return out;
}

bool priv_float_finite(const FloatBundle &B) {
    // 1. every entry of every member
    return std::none_of(B.begin(), B.end(), [](const FloatZono &Z) {
        return aux_overflows(Z.c) || aux_overflows(Z.e.first) || aux_overflows(Z.e.second) ||
               std::any_of(Z.G.begin(), Z.G.end(), aux_overflows);
    });
}


// Boxes -------------------------------------------------------------------------------------------

Box priv_float_meet(const FloatBundle &B, const std::function<Box(const FloatZono &)> &f) {
    // 1. the box of the first member
    Box I = f(B.front());
    // 2. met with that of each other
    for (std::size_t m = 1; m < B.size(); ++m) {
        const Box J = f(B[m]);
        for (std::size_t i = 0; i < I.first.size(); ++i) {
            I.first[i] = lean_maximum(I.first[i], J.first[i]);
            I.second[i] = lean_minimum(I.second[i], J.second[i]);
        }
    }
    // 3. the box of the bundle
    return I;
}

Box priv_float_bundle_box(const FloatBundle &B) {
    // 1. the box of each member
    return priv_float_meet(B, [](const FloatZono &Z) { return priv_float_box(Z); });
}

void priv_float_join(Box &I, const Box &J) {
    // 1. the outer end of the two on each side
    for (std::size_t i = 0; i < I.first.size(); ++i) {
        I.first[i] = lean_minimum(I.first[i], J.first[i]);
        I.second[i] = lean_maximum(I.second[i], J.second[i]);
    }
}

bool priv_float_empty(const Box &I) {
    // 1. an axis whose ends are inverted
    for (std::size_t i = 0; i < I.first.size(); ++i) {
        if (I.second[i] < I.first[i]) {
            return true;
        }
    }
    // 2. none
    return false;
}


// The sets of the library -------------------------------------------------------------------------

FloatZono priv_float_from(const Zonotope &Z) {
    // 1. the center, no error
    FloatZono out = priv_float_point(Z.center().data());
    // 2. the rows of G
    const HostVec G = Z.nr_generators() > 0 ? Z.generators().data() : HostVec{};
    const auto n = std::ptrdiff_t(out.c.size());
    // 3. each one a generator
    for (std::ptrdiff_t g = 0; g < Z.nr_generators(); ++g) {
        out.G.emplace_back(G.begin() + g * n, G.begin() + (g + 1) * n);
    }
    // 4. the zonotope on the host
    return out;
}

Set priv_float_set(const FloatBundle &B, const Tensor &like) {
    // 1. the members as zonotopes
    std::vector<Zonotope> parts;
    std::transform(B.begin(), B.end(), std::back_inserter(parts),
                   [&](const FloatZono &Z) { return aux_library(Z, like); });
    // 2. one zonotope, or the bundle
    return priv_bundle(std::move(parts));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
