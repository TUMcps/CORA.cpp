// splits - a set plotted as the zonotopes of its split pieces
//
// The set is split `splits` times and the zonotopes of the pieces are drawn as one layer: a
// polynomial zonotope by its longest generator, a constrained polynomial zonotope likewise, without
// the pieces whose constraints no zonotope point meets, a constrained zonotope along the widest
// dimension. splits = 0 is the plot of the zonotope of the whole set. In three dimensions the faces
// of the convex hull of every piece are drawn.
//
// Syntax:
//           plot_splits(fig, S, splits, dims, options);
//
// Inputs:
//           S - a polynomial zonotope, a constrained one or a constrained zonotope
//           splits - how often each piece is halved, at least 0
//           dims - two or three dimensions
//
// Outputs:
//           fig - the figure with one layer
//
// Guarantee: outer
//
// See also: plot

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/plot3D.m
// CORA: contSet/@conPolyZono/plot3D.m
// CORA: contSet/@conZonotope/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/plot/private/priv_plot.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::sets::ConPolyZono;
using cora::sets::ConZonotope;
using cora::sets::PolyZonotope;
using cora::sets::Zonotope;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pieces of pZ after `splits` rounds of halving along the longest generator.
std::vector<PolyZonotope> aux_split(const PolyZonotope &pz, int splits) {
    std::vector<PolyZonotope> pieces = {pz};
    for (int round = 0; round < splits; ++round) {
        std::vector<PolyZonotope> next;
        for (const PolyZonotope &p : pieces) {
            auto [a, b] = p.split_longest_gen();
            next.push_back(std::move(a));
            next.push_back(std::move(b));
        }
        pieces = std::move(next);
    }
    return pieces;
}

/// Whether the zonotope of pZ can meet 0 in the coordinates from `first` on.
bool aux_meets_zero(const PolyZonotope &pz, std::size_t first) {
    const sets::Interval box = pz.zonotope().interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    for (std::size_t i = first; i < lo.size(); ++i) {
        if (lo[i] > 0 || hi[i] < 0) {
            return false;
        }
    }
    return true;
}

/// The zonotopes of the pieces of a constrained polynomial zonotope: split as the polynomial
/// zonotope of (x, h(a) - b), the pieces that miss h(a) = b dropped.
std::vector<Zonotope> aux_constrained(const ConPolyZono &S, int splits) {
    // A (m, q) has one column per constraint monomial: as generators, one row each
    const Tensor A = S.A().matrix_transpose();
    const int64_t h = S.generators().size(0), p = A.size(0), m = S.b().size(0), n = S.dim();
    const Tensor G = Tensor::concat({Tensor::concat({S.generators(), A.zeros_like({h, m})}, -1),
                                     Tensor::concat({A.zeros_like({p, n}), A}, -1)},
                                    0);
    sets::Exponents E = S.exponents();
    E.insert(E.end(), S.constraint_exponents().begin(), S.constraint_exponents().end());
    const PolyZonotope lifted(Tensor::concat({S.c(), -S.b()}, 0), G, A.zeros_like({0, n + m}), E,
                              S.ids());
    // the lifted set, then halved and filtered
    std::vector<int64_t> dims(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        dims[std::size_t(i)] = i;
    }
    std::vector<PolyZonotope> pieces = {lifted};
    for (int round = 0; round < splits; ++round) {
        std::vector<PolyZonotope> next;
        for (const PolyZonotope &piece : pieces) {
            auto [a, b] = piece.split_longest_gen();
            if (aux_meets_zero(a, std::size_t(n))) {
                next.push_back(std::move(a));
            }
            if (aux_meets_zero(b, std::size_t(n))) {
                next.push_back(std::move(b));
            }
        }
        pieces = std::move(next);
    }
    std::vector<Zonotope> out;
    for (const PolyZonotope &piece : pieces) {
        const Zonotope Z = piece.zonotope();
        out.emplace_back(
            Z.center().take(dims, -1),
            Tensor::concat({Z.generators().take(dims, -1), S.independent_generators()}, 0));
    }
    return out;
}

/// The pieces of a constrained zonotope, halved along the widest dimension.
std::vector<Zonotope> aux_halved(const ConZonotope &cz, int splits) {
    std::vector<ConZonotope> pieces = {cz};
    for (int round = 0; round < splits; ++round) {
        std::vector<ConZonotope> next;
        for (const ConZonotope &piece : pieces) {
            const sets::Interval box = piece.interval();
            const std::vector<double> r = (box.sup() - box.inf()).data();
            const auto widest = std::max_element(r.begin(), r.end()) - r.begin();
            auto [a, b] = piece.split(widest);
            next.push_back(std::move(a));
            next.push_back(std::move(b));
        }
        pieces = std::move(next);
    }
    std::vector<Zonotope> out;
    out.reserve(pieces.size());
    for (const ConZonotope &piece : pieces) {
        out.push_back(piece.zonotope());
    }
    return out;
}


// Drawing -----------------------------------------------------------------------------------------

/// The pieces drawn as one layer.
void aux_draw(Figure &fig, const std::vector<Zonotope> &pieces, const PlotDims &dims,
              const PlotOptions &options) {
    if (dims.size() != 2 && dims.size() != 3) {
        CORA_FAIL(Error::wrong_value, std::string("two or three dimensions are needed"));
    }
    const int dimension = int(dims.size());
    if (fig.dimension != dimension && !fig.layers().empty()) {
        CORA_FAIL(Error::wrong_value, std::string("this figure has the other dimension"));
    }
    fig.dimension = dimension;
    // the shapes of every piece
    std::vector<Outline> polygons;
    std::vector<std::vector<Point3>> faces;
    for (const Zonotope &Z : pieces) {
        if (dimension == 3) {
            for (std::vector<Point3> &face : priv_faces(Z, dims)) {
                faces.push_back(std::move(face));
            }
        } else {
            const std::vector<Outline> more = priv_polygons(Z, dims);
            polygons.insert(polygons.end(), more.begin(), more.end());
        }
    }
    // one layer of the shapes, in the colors of the options
    priv_check_band(polygons, options);
    const SetColors colors = priv_set_colors(fig, options);
    const std::optional<Color> fill =
        options.filled ? std::optional<Color>(colors.face) : std::nullopt;
    const double width = options.line_width.value_or(1.0);
    if (dimension == 3) {
        fig.add_surface(std::move(faces), colors.edge, fill, width, options.label).face_alpha =
            colors.alpha;
    } else {
        Figure::Layer &layer = fig.add_polygons(std::move(polygons), colors.edge, fill, width,
                                                options.label, options.unify);
        layer.face_alpha = colors.alpha;
        layer.band_width = options.band_width;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless splits is nonnegative.
void aux_check_inputs(int splits) {
    if (splits < 0) {
        CORA_FAIL(Error::wrong_value, std::string("splits must be nonnegative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void plot_splits(Figure &fig, const PolyZonotope &pz, int splits, const PlotDims &dims,
                 const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(splits);
    }

    // 1. the zonotopes of the pieces
    std::vector<Zonotope> pieces;
    // 2. one per piece
    for (const PolyZonotope &p : aux_split(pz, splits)) {
        pieces.push_back(p.zonotope());
    }
    // 3. as one layer
    aux_draw(fig, pieces, dims, options);
}

void plot_splits(Figure &fig, const ConPolyZono &cpz, int splits, const PlotDims &dims,
                 const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(splits);
    }

    // 1. the zonotopes of the pieces that can hold points
    const std::vector<Zonotope> pieces = aux_constrained(cpz, splits);
    // 2. none left: the set is empty
    if (pieces.empty()) {
        CORA_FAIL(Error::empty_set, std::string("no piece meets the constraints"));
    }
    // 3. as one layer
    aux_draw(fig, pieces, dims, options);
}

void plot_splits(Figure &fig, const ConZonotope &cz, int splits, const PlotDims &dims,
                 const PlotOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(splits);
    }

    // 1. the zonotopes of the pieces
    const std::vector<Zonotope> pieces = aux_halved(cz, splits);
    // 2. as one layer
    aux_draw(fig, pieces, dims, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
