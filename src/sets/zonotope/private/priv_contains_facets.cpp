// priv_contains_facets - zonotope in zonotope, decided exactly at tolerance 0
//
// A box (every generator on one axis) holds c1 + G1 [-1, 1] iff in every coordinate i
// |c1_i - c_i| + sum_j |G1_ij| <= sum_k |G_ik|. Any zonotope whose generators span the space holds
// it iff the same holds for a' x along the normal a of every facet, the cross product of n - 1 of
// its generators. A flat one holds it iff the center shift and G1 lie in the span of its
// generators, exactly, and the facets hold on r pivot coordinates of that span. All is decided as
// in exact arithmetic: a value in doubles beyond its rounding error decides, else the sum is taken
// exactly. A true proves containment.
//
// Syntax:
//           res = priv_is_axis_box(Z);
//           flags = priv_contains_in_box(outer, inners);
//           flags = priv_contains_in_facets(outer, inners);
//
// Inputs:
//           Z - a zonotope of dimension n, finite
//           outer - the zonotope that should hold the others, of dimension n, finite
//           inners - zonotopes of dimension n, finite; a point has no generators
//
// Outputs:
//           res - whether every generator of Z has at most one nonzero entry
//           flags - 1 per inner zonotope proved to lie in outer, else 0
//
// Guarantee: exact
//
// See also: Zonotope::contains, priv_contains_rounded
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems, 2010.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg
// CORA: contSet/@zonotope/contains_.m
// CORALean: ContSet/Zonotope/Float/Operations/ContainsZonotopeBox, ContainsZonotopeFacets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "global/exact_rational.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Boxes -------------------------------------------------------------------------------------------

/// Whether |c1 - c| + sum_j |g1_j| <= sum_k |g_k| in coordinate i, exactly.
bool aux_row_in_box(const HostZonotope &outer, const HostZonotope &inner, int64_t i,
                    ExactSum &sum) {
    sum.clear();
    for (int64_t k = 0; k < outer.m; ++k) {
        sum.add(std::abs(outer.G[std::size_t(i * outer.m + k)]));
    }
    for (int64_t j = 0; j < inner.m; ++j) {
        sum.add(-std::abs(inner.G[std::size_t(i * inner.m + j)]));
    }
    const double a = inner.c[std::size_t(i)], b = outer.c[std::size_t(i)];
    sum.add(a >= b ? -a : a);
    sum.add(a >= b ? b : -b);
    return sum.sign() >= 0;
}


// Normals -----------------------------------------------------------------------------------------

/// A facet normal: its entries in doubles, within a few units in the last place, and for n >= 3 the
/// exact ones (below, the doubles are the normal itself).
struct Normal {
    std::vector<double> a;
    std::vector<ExactRational> exact;
};

/// The determinant of the square matrix M, by the first row.
ExactRational aux_det(const std::vector<std::vector<ExactRational>> &M) {
    if (M.empty()) {
        return ExactRational(std::int64_t(1));
    }
    ExactRational det;
    for (std::size_t j = 0; j < M.size(); ++j) {
        if (M[0][j].is_zero()) {
            continue;
        }
        std::vector<std::vector<ExactRational>> minor;
        minor.reserve(M.size() - 1);
        for (std::size_t i = 1; i < M.size(); ++i) {
            std::vector<ExactRational> row = M[i];
            row.erase(row.begin() + std::ptrdiff_t(j));
            minor.push_back(std::move(row));
        }
        const ExactRational term = M[0][j] * aux_det(minor);
        det = j % 2 == 0 ? det + term : det - term;
    }
    return det;
}

/// The cross product of the n - 1 generators `chosen` of Z, up to its sign: 1 in one dimension.
Normal aux_normal(const HostZonotope &Z, const std::vector<int64_t> &chosen) {
    const auto g = [&Z](int64_t i, int64_t k) { return Z.G[std::size_t(i * Z.m + k)]; };
    if (Z.n == 1) {
        return {{1.0}, {}};
    }
    if (Z.n == 2) {
        return {{g(1, chosen[0]), -g(0, chosen[0])}, {}};
    }
    Normal out;
    for (int64_t i = 0; i < Z.n; ++i) {
        std::vector<std::vector<ExactRational>> minor;
        minor.reserve(std::size_t(Z.n - 1));
        for (int64_t r = 0; r < Z.n; ++r) {
            if (r == i) {
                continue;
            }
            std::vector<ExactRational> row;
            row.reserve(chosen.size());
            for (const int64_t k : chosen) {
                row.push_back(ExactRational::from_double(g(r, k)));
            }
            minor.push_back(std::move(row));
        }
        const ExactRational det = aux_det(minor);
        out.exact.push_back(i % 2 == 0 ? det : -det);
        // (rat_up takes a negative numerator as 0: the magnitude, then the sign)
        const ExactRational &x = out.exact.back();
        out.a.push_back(x.sign() < 0 ? -(-x).rat_up() : x.rat_up());
    }
    return out;
}


// The test of one normal --------------------------------------------------------------------------

/// The value sum_k |a' g_k| - sum_j |a' g1_j| - |a' (c1 - c)| in doubles, and the sum of the
/// magnitudes of its products.
std::pair<double, double> aux_rounded(const Normal &N, const HostZonotope &outer,
                                      const HostZonotope &inner) {
    double value = 0.0, size = 0.0;
    const auto term = [&](const std::vector<double> &G, int64_t m, int64_t k) {
        double t = 0.0;
        for (std::size_t i = 0; i < N.a.size(); ++i) {
            const double p = N.a[i] * G[i * std::size_t(m) + std::size_t(k)];
            t += p;
            size += std::abs(p);
        }
        return std::abs(t);
    };
    for (int64_t k = 0; k < outer.m; ++k) {
        value += term(outer.G, outer.m, k);
    }
    for (int64_t j = 0; j < inner.m; ++j) {
        value -= term(inner.G, inner.m, j);
    }
    double shift = 0.0;
    for (std::size_t i = 0; i < N.a.size(); ++i) {
        const double p = N.a[i] * inner.c[i], q = N.a[i] * outer.c[i];
        shift += p - q;
        size += std::abs(p) + std::abs(q);
    }
    return {value - std::abs(shift), size};
}

/// The sign of that value for a normal in doubles (n <= 2), by exact sums.
int aux_sign_exact_doubles(const Normal &N, const HostZonotope &outer, const HostZonotope &inner) {
    ExactSum total, t;
    // total += factor |sum of t|
    const auto add_abs = [&](double factor) {
        const int s = t.sign();
        if (s != 0) {
            total.add_scaled(t, factor * s);
        }
        t.clear();
    };
    for (const auto &[Z, factor] : {std::pair{&outer, 1.0}, std::pair{&inner, -1.0}}) {
        for (int64_t k = 0; k < Z->m; ++k) {
            for (std::size_t i = 0; i < N.a.size(); ++i) {
                t.add_product(N.a[i], Z->G[i * std::size_t(Z->m) + std::size_t(k)]);
            }
            add_abs(factor);
        }
    }
    for (std::size_t i = 0; i < N.a.size(); ++i) {
        t.add_product(N.a[i], inner.c[i]);
        t.add_product(-N.a[i], outer.c[i]);
    }
    add_abs(-1.0);
    return total.sign();
}

/// The sign of that value for a normal of rationals.
int aux_sign_exact(const Normal &N, const HostZonotope &outer, const HostZonotope &inner) {
    const auto abs = [](const ExactRational &x) { return x.sign() < 0 ? -x : x; };
    const auto dot = [&N](const std::vector<double> &G, int64_t m, int64_t k) {
        ExactRational t;
        for (std::size_t i = 0; i < N.exact.size(); ++i) {
            const double g = G[i * std::size_t(m) + std::size_t(k)];
            t = t + N.exact[i] * ExactRational::from_double(g);
        }
        return t;
    };
    ExactRational value;
    for (int64_t k = 0; k < outer.m; ++k) {
        value = value + abs(dot(outer.G, outer.m, k));
    }
    for (int64_t j = 0; j < inner.m; ++j) {
        value = value - abs(dot(inner.G, inner.m, j));
    }
    ExactRational shift;
    for (std::size_t i = 0; i < N.exact.size(); ++i) {
        shift = shift + N.exact[i] * (ExactRational::from_double(inner.c[i]) -
                                      ExactRational::from_double(outer.c[i]));
    }
    return (value - abs(shift)).sign();
}

/// Whether the inner zonotope lies within the two facets of the normal N, as in exact arithmetic.
bool aux_within(const Normal &N, const HostZonotope &outer, const HostZonotope &inner) {
    const auto [value, size] = aux_rounded(N, outer, inner);
    // the sum of K rounded terms is off by at most K units of the magnitudes, the normal by three
    const double K = double((outer.m + inner.m + 2) * 2 * outer.n + 8);
    const double bound = K * 0x1p-52 * size + 0x1p-1000;
    // (a tiny entry of a rounded normal may have lost its digits)
    const bool digits = N.exact.empty() || std::all_of(N.a.begin(), N.a.end(), [](double x) {
                            return x == 0.0 || std::abs(x) > 0x1p-960;
                        });
    if (digits && std::abs(value) > bound) {
        return value > 0;
    }
    return (N.exact.empty() ? aux_sign_exact_doubles(N, outer, inner)
                            : aux_sign_exact(N, outer, inner)) >= 0;
}


// The span of the generators ----------------------------------------------------------------------

/// A basis of the span of the generators: every vector is one at its own pivot coordinate and zero
/// at the pivots of the others, so a point of the span is given by its entries at the pivots.
struct Span {
    std::vector<std::vector<ExactRational>> basis;
    std::vector<std::size_t> pivots;
};

/// The vector v less its combination of the basis with its own entries at the pivots: zero exactly
/// if v lies in the span.
std::vector<ExactRational> aux_beside(const Span &span, const std::vector<ExactRational> &v) {
    std::vector<ExactRational> rest = v;
    for (std::size_t b = 0; b < span.basis.size(); ++b) {
        for (std::size_t i = 0; i < rest.size(); ++i) {
            rest[i] = rest[i] - v[span.pivots[b]] * span.basis[b][i];
        }
    }
    return rest;
}

/// One vector more: what is beside the span, divided by its first nonzero entry, the pivot, and
/// that coordinate cleared in the others.
void aux_eliminate(Span &span, const std::vector<ExactRational> &g) {
    std::vector<ExactRational> w = aux_beside(span, g);
    const auto first = std::find_if(w.begin(), w.end(), [](const auto &x) { return !x.is_zero(); });
    if (first == w.end()) {
        return;
    }
    const std::size_t p = std::size_t(first - w.begin());
    const ExactRational lead = w[p];
    for (ExactRational &x : w) {
        x = x / lead;
    }
    for (std::vector<ExactRational> &b : span.basis) {
        const ExactRational f = b[p];
        for (std::size_t i = 0; i < b.size(); ++i) {
            b[i] = b[i] - f * w[i];
        }
    }
    span.pivots.push_back(p);
    span.basis.push_back(std::move(w));
}

/// Column k of the generators of Z, exactly.
std::vector<ExactRational> aux_column(const HostZonotope &Z, int64_t k) {
    std::vector<ExactRational> v;
    v.reserve(std::size_t(Z.n));
    for (int64_t i = 0; i < Z.n; ++i) {
        v.push_back(ExactRational::from_double(Z.G[std::size_t(i * Z.m + k)]));
    }
    return v;
}

/// The span of the generators of Z, taken in their order until it is the whole space.
Span aux_span(const HostZonotope &Z) {
    Span span;
    for (int64_t k = 0; k < Z.m && int64_t(span.basis.size()) < Z.n; ++k) {
        aux_eliminate(span, aux_column(Z, k));
    }
    return span;
}

/// Whether the center shift and every generator of the inner zonotope lie in the span.
bool aux_in_span(const Span &span, const HostZonotope &outer, const HostZonotope &inner) {
    const auto within = [&span](const std::vector<ExactRational> &v) {
        const std::vector<ExactRational> rest = aux_beside(span, v);
        return std::all_of(rest.begin(), rest.end(), [](const auto &x) { return x.is_zero(); });
    };
    std::vector<ExactRational> shift;
    shift.reserve(inner.c.size());
    for (std::size_t i = 0; i < inner.c.size(); ++i) {
        shift.push_back(ExactRational::from_double(inner.c[i]) -
                        ExactRational::from_double(outer.c[i]));
    }
    bool inside = within(shift);
    for (int64_t j = 0; j < inner.m && inside; ++j) {
        inside = within(aux_column(inner, j));
    }
    return inside;
}

/// The zonotope on the coordinates `rows`.
HostZonotope aux_at(const HostZonotope &Z, const std::vector<std::size_t> &rows) {
    HostZonotope P{int64_t(rows.size()), Z.m, {}, {}};
    P.c.reserve(rows.size());
    P.G.reserve(rows.size() * std::size_t(Z.m));
    for (const std::size_t i : rows) {
        P.c.push_back(Z.c[i]);
        const auto row = Z.G.begin() + std::ptrdiff_t(i) * std::ptrdiff_t(Z.m);
        P.G.insert(P.G.end(), row, row + std::ptrdiff_t(Z.m));
    }
    return P;
}


// The choices of generators -----------------------------------------------------------------------

/// The next choice of r = chosen.size() of m indices in ascending order; false after the last.
bool aux_next(std::vector<int64_t> &chosen, int64_t m) {
    const int64_t r = int64_t(chosen.size());
    for (int64_t i = r - 1; i >= 0; --i) {
        if (chosen[std::size_t(i)] < m - r + i) {
            ++chosen[std::size_t(i)];
            for (int64_t j = i + 1; j < r; ++j) {
                chosen[std::size_t(j)] = chosen[std::size_t(j - 1)] + 1;
            }
            return true;
        }
    }
    return false;
}


// Facets ------------------------------------------------------------------------------------------

/// The first choice of the n - 1 generators of a facet: 0, 1, ..., n - 2.
std::vector<int64_t> aux_first_facet(int64_t n) {
    std::vector<int64_t> chosen(std::size_t(n - 1));
    std::iota(chosen.begin(), chosen.end(), int64_t(0));
    return chosen;
}

/// Clears the flag of every inner zonotope that a facet of outer cuts off, facet by facet, until
/// the facets or the flags run out.
void aux_cut_by_facets(const HostZonotope &outer, const std::vector<HostZonotope> &inners,
                       std::vector<double> &flags) {
    std::vector<int64_t> chosen = aux_first_facet(outer.n);
    std::size_t open = std::size_t(std::count(flags.begin(), flags.end(), 1.0));
    do {
        const Normal N = aux_normal(outer, chosen);
        for (std::size_t k = 0; k < inners.size(); ++k) {
            if (flags[k] != 0 && !aux_within(N, outer, inners[k])) {
                flags[k] = 0.0;
                --open;
            }
        }
    } while (open > 0 && aux_next(chosen, outer.m));
}

/// A flat outer zonotope: an inner one has to lie in its affine hull, and is then decided by the
/// facets on the pivot coordinates, which are one to one on that hull. A point (no pivot) holds
/// itself only.
std::vector<double> aux_contains_flat(const HostZonotope &outer,
                                      const std::vector<HostZonotope> &inners, const Span &span) {
    std::vector<double> flags;
    std::vector<HostZonotope> at;
    flags.reserve(inners.size());
    at.reserve(inners.size());
    for (const HostZonotope &inner : inners) {
        flags.push_back(aux_in_span(span, outer, inner) ? 1.0 : 0.0);
        at.push_back(aux_at(inner, span.pivots));
    }
    if (!span.pivots.empty()) {
        aux_cut_by_facets(aux_at(outer, span.pivots), at, flags);
    }
    return flags;
}


// Host --------------------------------------------------------------------------------------------

/// The zonotope without its zero generators, on the host.
HostZonotope aux_host(const Zonotope &Z) { return priv_host_zonotope(Z.compact("zeros", 0.0)); }

/// The entry x of row i moved to the nearest double within the box's row.
double aux_into_row(const HostZonotope &Z, int64_t i, double x) {
    const double c = Z.c[std::size_t(i)];
    ExactRational lo = ExactRational::from_double(c), hi = lo;
    for (int64_t k = 0; k < Z.m; ++k) {
        const double g = std::abs(Z.G[std::size_t(i * Z.m + k)]);
        lo = lo + ExactRational::from_double(-g);
        hi = hi + ExactRational::from_double(g);
    }
    // the center is a double inside, so both loops end
    while (hi < ExactRational::from_double(x)) {
        x = std::nextafter(x, -std::numeric_limits<double>::infinity());
    }
    while (ExactRational::from_double(x) < lo) {
        x = std::nextafter(x, std::numeric_limits<double>::infinity());
    }
    return x;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_is_axis_box(const HostZonotope &Z) {
    // 1. at most one nonzero entry per generator
    for (int64_t k = 0; k < Z.m; ++k) {
        int64_t nonzero = 0;
        for (int64_t i = 0; i < Z.n; ++i) {
            nonzero += Z.G[std::size_t(i * Z.m + k)] != 0 ? 1 : 0;
        }
        if (nonzero > 1) {
            return false;
        }
    }
    // 2. no generator has two
    return true;
}

void priv_into_box(const HostZonotope &Z, std::vector<double> &x) {
    // 1. each coordinate on its own
    for (int64_t i = 0; i < Z.n; ++i) {
        x[std::size_t(i)] = aux_into_row(Z, i, x[std::size_t(i)]);
    }
}

std::vector<double> priv_contains_in_box(const HostZonotope &outer,
                                         const std::vector<HostZonotope> &inners) {
    // 1. one exact sum, cleared per row
    ExactSum sum;
    // 2. a flag per inner zonotope
    std::vector<double> flags;
    flags.reserve(inners.size());
    // 3. decided row by row
    for (const HostZonotope &inner : inners) {
        bool inside = true;
        for (int64_t i = 0; i < outer.n && inside; ++i) {
            inside = aux_row_in_box(outer, inner, i, sum);
        }
        flags.push_back(inside ? 1.0 : 0.0);
    }
    // 4. the flags
    return flags;
}

std::vector<double> priv_contains_in_facets(const HostZonotope &outer,
                                            const std::vector<HostZonotope> &inners) {
    // 1. the span of the generators of outer
    const Span span = aux_span(outer);
    // 2. flat: the equations of the span, then the facets within it
    if (int64_t(span.basis.size()) < outer.n) {
        return aux_contains_flat(outer, inners, span);
    }
    // 3. else every inner zonotope is inside until a facet cuts it off
    std::vector<double> flags(inners.size(), 1.0);
    // 4. the facets: the normals of every n - 1 generators
    aux_cut_by_facets(outer, inners, flags);
    // 5. the flags
    return flags;
}

/// Whether the zonotope holds each inner zonotope by an exact test (flags); nothing where the route
/// has none for Z.
std::optional<std::vector<double>> priv_contains_exactly(const Zonotope &Z,
                                                         const std::vector<HostZonotope> &inners,
                                                         ContainsRoute route) {
    // 1. Z on the host, without zero generators
    const HostZonotope outer = aux_host(Z);
    // 2. is it a box, its rows decide
    if (priv_is_axis_box(outer)) {
        return priv_contains_in_box(outer, inners);
    }
    // 3. else the facets: polymax on request, and where Z spans less than 4 dimensions
    const bool exact = route == ContainsRoute::exact;
    // 4. (the span is needed from dimension 4 on only)
    if (route == ContainsRoute::polymax ||
        (exact && (outer.n < 4 || aux_span(outer).basis.size() < 4))) {
        return priv_contains_in_facets(outer, inners);
    }
    // 5. no exact test
    return std::nullopt;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
