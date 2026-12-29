// priv_image - a proof that a box lies in the image of a polynomial map, by the Krawczyk operator
//
// A point x0 with f(x0) near the centre of the box is found by damped Gauss-Newton steps from
// several starts. n factors whose columns of the Jacobian are independent are kept variable, the
// others fixed at x0, and g(u) = f(u) is treated as a square map. For a box U of these factors
// inside [-1, 1]^n the Krawczyk operator
//    K(U) = u0 - C (g(u0) - Y) + (I - C J(U)) (U - u0),  C the inverse of the Jacobian at u0,
// lies strictly inside U only if every y of Y has a root of g - y in U (Brouwer). U grows toward
// K(U) until this holds or it leaves [-1, 1]. The inclusion needs a margin of 1e-9 of the width,
// which covers the rounding of the interval operations at ordinary magnitudes.
//
// Syntax:
//           bool proven = priv_image_contains(f, lower, upper);
//           std::vector<ImageHint> hints = priv_image_hints(f, y);
//           auto [first, second] = priv_halves(pZ);
//
// Inputs:
//           f - the map
//           lower - the lower corner of the box (n)
//           upper - its upper corner (n)
//           y - a point (n)
//
// Outputs:
//           proven - true only with a proof; false says nothing
//           hints - candidates for x with f(x) = y, for priv_image_proved
//
// See also: priv_image.h
//
// References:
//    [1] R. Krawczyk, "Newton-Algorithmen zur Bestimmung von Nullstellen mit Fehlerschranken",
//        Computing 4, 1969

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m
// CORA: contSet/@polyZonotope/containsPointSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/poly_zonotope/private/priv_image.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/scalar_interval.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The map and its derivative ----------------------------------------------------------------------

using Iv = cora::detail::ScalarInterval;

/// The values of f at x.
Eigen::VectorXd aux_value(const PolyMap &f, const Eigen::VectorXd &x) {
    Eigen::VectorXd out = Eigen::Map<const Eigen::VectorXd>(f.c.data(), f.n);
    for (std::size_t i = 0; i < f.E.size(); ++i) {
        double m = 1;
        for (int64_t k = 0; k < f.p; ++k) {
            m *= std::pow(x(k), f.E[i][std::size_t(k)]);
        }
        out += m * Eigen::Map<const Eigen::VectorXd>(f.G[i].data(), f.n);
    }
    return out;
}

/// The enclosure of the Jacobian (n, p) over the box x.
std::vector<Iv> aux_jacobian(const PolyMap &f, const std::vector<Iv> &x) {
    std::vector<Iv> J(std::size_t(f.n * f.p), Iv{0, 0});
    for (std::size_t i = 0; i < f.E.size(); ++i) {
        for (int64_t k = 0; k < f.p; ++k) {
            const int e = f.E[i][std::size_t(k)];
            if (e == 0) {
                continue;
            }
            Iv d = cora::detail::times({double(e), double(e)},
                                       cora::detail::power(x[std::size_t(k)], e - 1));
            for (int64_t l = 0; l < f.p; ++l) {
                if (l != k && f.E[i][std::size_t(l)] != 0) {
                    d = cora::detail::times(
                        d, cora::detail::power(x[std::size_t(l)], f.E[i][std::size_t(l)]));
                }
            }
            for (int64_t r = 0; r < f.n; ++r) {
                const double g = f.G[i][std::size_t(r)];
                Iv &out = J[std::size_t(r * f.p + k)];
                out = out + cora::detail::times({g, g}, d);
            }
        }
    }
    return J;
}

/// The Jacobian at the point x.
Eigen::MatrixXd aux_point_jacobian(const PolyMap &f, const Eigen::VectorXd &x) {
    std::vector<Iv> at;
    at.reserve(f.p);
    for (int64_t k = 0; k < f.p; ++k) {
        at.push_back({x(k), x(k)});
    }
    const std::vector<Iv> J = aux_jacobian(f, at);
    Eigen::MatrixXd out(f.n, f.p);
    for (int64_t r = 0; r < f.n; ++r) {
        for (int64_t k = 0; k < f.p; ++k) {
            out(r, k) = J[std::size_t(r * f.p + k)].center();
        }
    }
    return out;
}


// The point and the proof -------------------------------------------------------------------------

/// A point of [-1, 1]^p with f(x) = y, by damped least-norm Gauss-Newton steps from x.
std::optional<Eigen::VectorXd> aux_solve(const PolyMap &f, const Eigen::VectorXd &y,
                                         Eigen::VectorXd x) {
    const double scale = 1 + y.cwiseAbs().maxCoeff();
    double error = (aux_value(f, x) - y).norm();
    for (int i = 0; i < 60 && error > numerics::kPreimage * scale; ++i) {
        const Eigen::MatrixXd J = aux_point_jacobian(f, x);
        const Eigen::VectorXd step = J.completeOrthogonalDecomposition().solve(y - aux_value(f, x));
        // halve the step until the error falls
        double s = 1;
        for (int h = 0; h < 20; ++h, s *= 0.5) {
            const Eigen::VectorXd next = (x + s * step).cwiseMax(-1.0).cwiseMin(1.0);
            const double e = (aux_value(f, next) - y).norm();
            if (e < error) {
                x = next;
                error = e;
                break;
            }
        }
        if (s < numerics::kPreimageStep) {
            break;
        }
    }
    return error <= numerics::kProofMargin * scale ? std::optional<Eigen::VectorXd>(x)
                                                   : std::nullopt;
}

/// The factors to keep variable at x: independent columns, those far from the bounds first.
std::optional<std::vector<int64_t>> aux_pivots(const PolyMap &f, const Eigen::VectorXd &x) {
    Eigen::MatrixXd J = aux_point_jacobian(f, x);
    for (int64_t k = 0; k < f.p; ++k) {
        J.col(k) *= std::max(1 - std::abs(x(k)), 0.0);
    }
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(J);
    if (qr.rank() < f.n) {
        return std::nullopt;
    }
    std::vector<int64_t> ind;
    ind.reserve(f.n);
    for (int64_t j = 0; j < f.n; ++j) {
        ind.push_back(qr.colsPermutation().indices()(j));
    }
    return ind;
}

/// Whether the Krawczyk operator proves that every point of the box lies in the image of a
/// neighbourhood of x in the factors ind.
bool aux_krawczyk(const PolyMap &f, const std::vector<double> &lower,
                  const std::vector<double> &upper, const Eigen::VectorXd &x,
                  const std::vector<int64_t> &ind) {
    const int64_t n = f.n;
    const Eigen::MatrixXd J0 = aux_point_jacobian(f, x);
    Eigen::MatrixXd S(n, n);
    for (int64_t j = 0; j < n; ++j) {
        S.col(j) = J0.col(ind[std::size_t(j)]);
    }
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(S);
    if (!lu.isInvertible()) {
        return false;
    }
    const Eigen::MatrixXd C = lu.inverse();
    // the residual of the box at x, C (f(x) - Y)
    const Eigen::VectorXd v = aux_value(f, x);
    std::vector<Iv> residual(std::size_t(n), Iv{0, 0});
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t r = 0; r < n; ++r) {
            const Iv diff = Iv{v(r), v(r)} - Iv{lower[std::size_t(r)], upper[std::size_t(r)]};
            residual[std::size_t(j)] =
                residual[std::size_t(j)] + cora::detail::times({C(j, r), C(j, r)}, diff);
        }
    }
    // the first box: around the linear solution
    std::vector<double> centre, radius;
    for (int64_t j = 0; j < n; ++j) {
        centre.push_back(x(ind[std::size_t(j)]));
        const Iv &q = residual[std::size_t(j)];
        radius.push_back(1.5 * std::max(std::abs(q.lo), std::abs(q.hi)) + numerics::kProofRadius);
    }
    for (int step = 0; step < 30; ++step) {
        std::vector<Iv> at;
        at.reserve(f.p);
        for (int64_t k = 0; k < f.p; ++k) {
            at.push_back({x(k), x(k)});
        }
        for (int64_t j = 0; j < n; ++j) {
            const double c = centre[std::size_t(j)], r = radius[std::size_t(j)];
            if (!(c - r >= -1 && c + r <= 1)) {
                return false;
            }
            at[std::size_t(ind[std::size_t(j)])] = {c - r, c + r};
        }
        const std::vector<Iv> J = aux_jacobian(f, at);
        // K = x - C (f(x) - Y) + (I - C J(U)) (U - x)
        bool inside = true;
        std::vector<double> grown = radius;
        for (int64_t j = 0; j < n; ++j) {
            Iv k = Iv{centre[std::size_t(j)], centre[std::size_t(j)]} - residual[std::size_t(j)];
            for (int64_t l = 0; l < n; ++l) {
                Iv m = {j == l ? 1.0 : 0.0, j == l ? 1.0 : 0.0};
                for (int64_t r = 0; r < n; ++r) {
                    m = m - cora::detail::times({C(j, r), C(j, r)},
                                                J[std::size_t(r * f.p + ind[std::size_t(l)])]);
                }
                k = k + cora::detail::times(m, {-radius[std::size_t(l)], radius[std::size_t(l)]});
            }
            const double reach =
                std::max(centre[std::size_t(j)] - k.lo, k.hi - centre[std::size_t(j)]);
            inside = inside && reach <= (1 - numerics::kProofMargin) * radius[std::size_t(j)];
            grown[std::size_t(j)] = 1.2 * std::max(reach, radius[std::size_t(j)]);
        }
        if (inside) {
            return true;
        }
        radius = std::move(grown);
    }
    return false;
}

} // namespace


// The Work ----------------------------------------------------------------------------------------

namespace {

/// The starts of the search for a preimage: the given one, the origin, then random ones.
std::vector<Eigen::VectorXd> aux_starts(const PolyMap &f, const std::vector<double> &start) {
    std::vector<Eigen::VectorXd> out;
    if (!start.empty()) {
        out.emplace_back(Eigen::Map<const Eigen::VectorXd>(start.data(), f.p));
    }
    out.emplace_back(Eigen::VectorXd::Zero(f.p));
    Rng rng(kSeed);
    for (int k = 1; k < 8; ++k) {
        const std::vector<double> u = rng.uniform(std::size_t(f.p), -0.9, 0.9);
        out.emplace_back(Eigen::Map<const Eigen::VectorXd>(u.data(), f.p));
    }
    return out;
}

/// A preimage of the centre from several starts, then the Krawczyk test.
bool aux_image_contains(const PolyMap &f, const std::vector<double> &lower,
                        const std::vector<double> &upper, const std::vector<double> &start) {
    // 1. fewer factors than values fill no box
    if (f.p < f.n) {
        return false;
    }
    // 2. the centre of the box
    Eigen::VectorXd y(f.n);
    for (int64_t i = 0; i < f.n; ++i) {
        y(i) = 0.5 * (lower[std::size_t(i)] + upper[std::size_t(i)]);
    }
    // 3. from every start a preimage and the proof around it
    for (const Eigen::VectorXd &x : aux_starts(f, start)) {
        const std::optional<Eigen::VectorXd> solution = aux_solve(f, y, x);
        if (!solution) {
            continue;
        }
        const std::optional<std::vector<int64_t>> ind = aux_pivots(f, *solution);
        if (ind && aux_krawczyk(f, lower, upper, *solution, *ind)) {
            return true;
        }
    }
    return false;
}

/// The candidate at a preimage: its pivots and the inverse of their slopes.
ImageHint aux_hint(const PolyMap &f, const Eigen::VectorXd &x) {
    ImageHint out{{x.data(), x.data() + x.size()}, {}, {}};
    const std::optional<std::vector<int64_t>> ind = aux_pivots(f, x);
    if (!ind) {
        return out;
    }
    const Eigen::MatrixXd J = aux_point_jacobian(f, x);
    Eigen::MatrixXd S(f.n, f.n);
    for (int64_t j = 0; j < f.n; ++j) {
        S.col(j) = J.col((*ind)[std::size_t(j)]);
    }
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(S);
    if (!lu.isInvertible()) {
        return out;
    }
    // row by row
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> C = lu.inverse();
    out.ind = *ind;
    out.C.assign(C.data(), C.data() + C.size());
    return out;
}


// The Sets ----------------------------------------------------------------------------------------

/// The halves along the longest dependent, else independent, generator.
std::pair<PolyZonotope, PolyZonotope> aux_halves(const PolyZonotope &S) {
    // a dependent generator is split first
    if (S.num_dependent() > 0) {
        return S.split_longest_gen();
    }
    // the longest independent generator g, halved in place, and the centers c -+ g/2
    const auto n = std::size_t(S.dim());
    std::vector<double> GI = S.independent_generators().data();
    if (GI.empty()) {
        return {S, S};
    }
    // the index k of the longest row
    std::size_t k = 0;
    double longest = -1.0;
    for (std::size_t l = 0; l * n < GI.size(); ++l) {
        double len = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            len += GI[l * n + i] * GI[l * n + i];
        }
        if (len > longest) {
            longest = len;
            k = l;
        }
    }
    std::vector<double> g(GI.begin() + std::ptrdiff_t(k * n),
                          GI.begin() + std::ptrdiff_t(k * n + n));
    for (std::size_t i = 0; i < n; ++i) {
        g[i] *= 0.5;
        GI[k * n + i] = g[i];
    }
    const Tensor shift = Tensor::like(S.center(), g, {S.dim()});
    const Tensor GIh = Tensor::like(S.center(), GI, S.independent_generators().shape());
    return {PolyZonotope(S.center() + shift, S.generators(), GIh, S.exponents(), S.ids()),
            PolyZonotope(S.center() - shift, S.generators(), GIh, S.exponents(), S.ids())};
}

/// The natural interval extension met with the mean value form.
std::pair<std::vector<double>, std::vector<double>>
aux_image_bounds(const PolyMap &f, const std::vector<double> &lower,
                 const std::vector<double> &upper) {
    std::vector<Iv> box, mid;
    for (int64_t k = 0; k < f.p; ++k) {
        box.push_back({lower[std::size_t(k)], upper[std::size_t(k)]});
        mid.push_back({box.back().center(), box.back().center()});
    }
    // 1. the natural extension, and the value at the centre
    std::vector<Iv> natural, centre;
    for (int64_t r = 0; r < f.n; ++r) {
        natural.push_back({f.c[std::size_t(r)], f.c[std::size_t(r)]});
        centre.push_back(natural.back());
    }
    for (std::size_t i = 0; i < f.E.size(); ++i) {
        Iv a = {1, 1}, b = {1, 1};
        for (int64_t k = 0; k < f.p; ++k) {
            const int e = f.E[i][std::size_t(k)];
            if (e != 0) {
                a = cora::detail::times(a, cora::detail::power(box[std::size_t(k)], e));
                b = cora::detail::times(b, cora::detail::power(mid[std::size_t(k)], e));
            }
        }
        for (int64_t r = 0; r < f.n; ++r) {
            const Iv g = {f.G[i][std::size_t(r)], f.G[i][std::size_t(r)]};
            natural[std::size_t(r)] = natural[std::size_t(r)] + cora::detail::times(g, a);
            centre[std::size_t(r)] = centre[std::size_t(r)] + cora::detail::times(g, b);
        }
    }
    // 2. met with the mean value form f(c) + J(X) (X - c)
    const std::vector<Iv> J = aux_jacobian(f, box);
    std::pair<std::vector<double>, std::vector<double>> out;
    for (int64_t r = 0; r < f.n; ++r) {
        Iv v = centre[std::size_t(r)];
        for (int64_t k = 0; k < f.p; ++k) {
            v = v + cora::detail::times(J[std::size_t(r * f.p + k)],
                                        box[std::size_t(k)] - mid[std::size_t(k)]);
        }
        const Iv both = cora::detail::meet(v, natural[std::size_t(r)]);
        out.first.push_back(both.lo);
        out.second.push_back(both.hi);
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_image_contains(const PolyMap &f, const std::vector<double> &lower,
                         const std::vector<double> &upper, const std::vector<double> &start) {
    // 1. a preimage of the centre from several starts, then the Krawczyk test
    return aux_image_contains(f, lower, upper, start);
}

std::vector<ImageHint> priv_image_hints(const PolyMap &f, const std::vector<double> &y) {
    // 1. zero, a candidate without a search
    std::vector<ImageHint> hints{{std::vector<double>(std::size_t(f.p), 0.0), {}, {}}};
    // 2. fewer factors than values: nothing to search
    if (f.p < f.n) {
        return hints;
    }
    // 3. the point
    const Eigen::VectorXd at = Eigen::Map<const Eigen::VectorXd>(y.data(), f.n);
    // 4. a preimage from every start that converges
    for (const Eigen::VectorXd &x : aux_starts(f, {})) {
        if (const std::optional<Eigen::VectorXd> solution = aux_solve(f, at, x)) {
            hints.push_back(aux_hint(f, *solution));
        }
    }
    // 5. all of them
    return hints;
}

std::pair<PolyZonotope, PolyZonotope> priv_halves(const PolyZonotope &S) {
    // 1. the halves along the longest dependent, else independent, generator
    return aux_halves(S);
}

std::pair<std::vector<double>, std::vector<double>>
priv_image_bounds(const PolyMap &f, const std::vector<double> &lower,
                  const std::vector<double> &upper) {
    // 1. the natural interval extension met with the mean value form
    return aux_image_bounds(f, lower, upper);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
