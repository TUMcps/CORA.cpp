// level_set - the plot of a level set of the plane, by contours on a grid
//
// The box is that of fig.xlim and fig.ylim, [-10, 10] where unset (and set then). It is cut into
// 100 x 100 cells; a cell whose corners do not agree is cut into 4 x 4. In every small cell the
// region max_i f_i <= 0 is the polygon of the corners inside and the crossing points found by
// linear interpolation (marching squares). With one equality the zero line of it is drawn where the
// inequalities hold. A part smaller than a cell can be missed.
//
// Refused (Error::not_supported): a level set of another dimension than 2 (3-D plots and
// projections), and more than one equality.
//
// Syntax:
//           plot(fig, L, dims, options);
//
// Inputs:
//           L - a level set of dimension 2
//           dims - {0, 1} or {1, 0}
//
// Outputs:
//           fig - the figure with the layer of the region or of the line
//
// See also: plot.cpp

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@levelSet/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/level_set/level_set.h"
#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/tensor/tensor.h"
#include "global/plot/private/priv_plot.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::sets::CompOp;
using cora::sets::LevelSet;

namespace cora::plotting {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The values --------------------------------------------------------------------------------------

/// The cells per axis, and the parts per axis of a cell that is cut.
constexpr int kCells = 100, kParts = 4;

/// The level set, the dimensions drawn and the functions of its inequalities and its equality.
struct Field {
    std::vector<std::size_t> inequalities;
    std::optional<std::size_t> equality;
};

/// The largest inequality and the equality at every point, in the order of the points.
struct Values {
    std::vector<double> inside, line;
};

/// The values at the points, their coordinates in the order of dims.
CORA_FROM_NUMBERS Values aux_values(const LevelSet &L, const Field &field, const PlotDims &dims,
                                    const std::vector<Point> &points) {
    std::vector<double> x;
    x.reserve(2 * points.size());
    for (const Point &p : points) {
        Point q{};
        q[std::size_t(dims[0])] = p[0];
        q[std::size_t(dims[1])] = p[1];
        x.insert(x.end(), q.begin(), q.end());
    }
    const auto N = int64_t(points.size()), m = L.num_equations();
    const std::vector<double> f = L.fun_han(Tensor::from_data(x, Shape{N, 2})).data();
    Values v{std::vector<double>(points.size(), -1.0), std::vector<double>(points.size(), 0.0)};
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (const std::size_t k : field.inequalities) {
            const double y = f[i * std::size_t(m) + k];
            v.inside[i] = std::isnan(y) ? INFINITY : std::max(v.inside[i], y);
        }
        v.line[i] = field.equality ? f[i * std::size_t(m) + *field.equality] : 0.0;
    }
    return v;
}


// Cells -------------------------------------------------------------------------------------------

/// A square cell: the corner of least coordinates and the side lengths.
struct Cell {
    Point low, size;
};

/// The corners of the cell, counter-clockwise.
std::array<Point, 4> aux_corners(const Cell &c) {
    const double x = c.low[0], y = c.low[1], w = c.size[0], h = c.size[1];
    return {Point{x, y}, Point{x + w, y}, Point{x + w, y + h}, Point{x, y + h}};
}

/// The corners of every cell, four a cell.
std::vector<Point> aux_all_corners(const std::vector<Cell> &cells) {
    std::vector<Point> points;
    points.reserve(4 * cells.size());
    for (const Cell &c : cells) {
        const std::array<Point, 4> k = aux_corners(c);
        points.insert(points.end(), k.begin(), k.end());
    }
    return points;
}

/// Where the value crosses 0 on the edge from a to b.
Point aux_crossing(const Point &a, const Point &b, double fa, double fb) {
    const double t = std::isfinite(fa) && std::isfinite(fb) ? fa / (fa - fb) : 0.5;
    return {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])};
}

/// Whether the corner values of the cell lie on both sides of 0.
bool aux_mixed(const double *f) {
    const auto below = [](double v) { return v <= 0; };
    const bool any = std::any_of(f, f + 4, below), all = std::all_of(f, f + 4, below);
    return any && !all;
}

/// The cells of the box, a cell with mixed values of either kind cut into kParts x kParts.
std::vector<Cell> aux_cells(const LevelSet &L, const Field &field, const PlotDims &dims,
                            const Cell &box) {
    std::vector<Cell> coarse;
    const Point size = {box.size[0] / kCells, box.size[1] / kCells};
    coarse.reserve(kCells * kCells);
    for (int i = 0; i < kCells * kCells; ++i) {
        const int column = i % kCells, row = i / kCells;
        coarse.push_back({{box.low[0] + column * size[0], box.low[1] + row * size[1]}, size});
    }
    const Values v = aux_values(L, field, dims, aux_all_corners(coarse));
    std::vector<Cell> cells;
    for (std::size_t i = 0; i < coarse.size(); ++i) {
        if (!aux_mixed(&v.inside[4 * i]) && !(field.equality && aux_mixed(&v.line[4 * i]))) {
            cells.push_back(coarse[i]);
            continue;
        }
        const Point part = {size[0] / kParts, size[1] / kParts};
        for (int k = 0; k < kParts * kParts; ++k) {
            const int column = k % kParts, row = k / kParts;
            cells.push_back(
                {{coarse[i].low[0] + column * part[0], coarse[i].low[1] + row * part[1]}, part});
        }
    }
    return cells;
}


// Shapes ------------------------------------------------------------------------------------------

/// The part of the cell where the value is at most 0.
Outline aux_region(const std::array<Point, 4> &k, const double *f) {
    Outline out;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::size_t j = (i + 1) % 4;
        if (f[i] <= 0) {
            out.push_back(k[i]);
        }
        if ((f[i] <= 0) != (f[j] <= 0)) {
            out.push_back(aux_crossing(k[i], k[j], f[i], f[j]));
        }
    }
    return out;
}

/// The pieces of the zero line in the cell.
std::vector<Outline> aux_segments(const std::array<Point, 4> &k, const double *f) {
    std::vector<Point> at;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::size_t j = (i + 1) % 4;
        if ((f[i] <= 0) != (f[j] <= 0)) {
            at.push_back(aux_crossing(k[i], k[j], f[i], f[j]));
        }
    }
    std::vector<Outline> out;
    for (std::size_t i = 0; i + 1 < at.size(); i += 2) {
        out.push_back({at[i], at[i + 1]});
    }
    return out;
}

/// The full cells of a row next to each other joined into one rectangle.
void aux_add_full(std::vector<Outline> &polygons, const std::array<Point, 4> &k) {
    if (!polygons.empty()) {
        Outline &last = polygons.back();
        if (last.size() == 4 && last[1] == k[0] && last[2] == k[3]) {
            last[1] = k[1];
            last[2] = k[2];
            return;
        }
    }
    polygons.emplace_back(k.begin(), k.end());
}

/// The region of the inequalities, cell by cell.
std::vector<Outline> aux_polygons_of(const std::vector<Cell> &cells, const Values &v) {
    std::vector<Outline> polygons;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::array<Point, 4> k = aux_corners(cells[i]);
        const Outline part = aux_region(k, &v.inside[4 * i]);
        if (part.size() == 4 && part[0] == k[0] && part[2] == k[2]) {
            aux_add_full(polygons, k);
        } else if (part.size() >= 3) {
            polygons.push_back(part);
        }
    }
    return polygons;
}

/// The zero line of the equality, the pieces whose middle satisfies the inequalities.
std::vector<Outline> aux_lines(const LevelSet &L, const Field &field, const PlotDims &dims,
                               const std::vector<Cell> &cells, const Values &v) {
    std::vector<Outline> segments;
    std::vector<Point> middles;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        for (Outline &s : aux_segments(aux_corners(cells[i]), &v.line[4 * i])) {
            middles.push_back({(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2});
            segments.push_back(std::move(s));
        }
    }
    const Values at = aux_values(L, field, dims, middles);
    std::vector<Outline> out;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (at.inside[i] <= 0) {
            out.push_back(std::move(segments[i]));
        }
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// The constraints by kind; refused where the plot cannot draw them.
Field aux_field(const LevelSet &L, const PlotDims &dims) {
    if (L.dim() != 2 || dims.size() != 2 || dims[0] + dims[1] != 1 || dims[0] * dims[1] != 0) {
        CORA_FAIL(Error::not_supported, std::string("plot of a level set: only a level set of "
                                                    "dimension 2, in the dimensions {0, 1}"));
    }
    Field field;
    for (std::size_t k = 0; k < L.comp_ops().size(); ++k) {
        if (L.comp_ops()[k] != CompOp::eq) {
            field.inequalities.push_back(k);
        } else if (field.equality) {
            CORA_FAIL(Error::not_supported,
                      std::string("plot of a level set: more than one equality"));
        } else {
            field.equality = k;
        }
    }
    return field;
}

/// The box of the figure, [-10, 10] on an axis without limits.
Cell aux_box(const Figure &fig) {
    const std::array<double, 2> open = {-10.0, 10.0};
    const std::array<double, 2> x = fig.xlim.value_or(open), y = fig.ylim.value_or(open);
    return {{x[0], y[0]}, {x[1] - x[0], y[1] - y[0]}};
}

/// The box as limits of the figure, where it has none.
void aux_set_limits(Figure &fig, const Cell &box) {
    if (!fig.xlim) {
        fig.xlim = std::array<double, 2>{box.low[0], box.low[0] + box.size[0]};
    }
    if (!fig.ylim) {
        fig.ylim = std::array<double, 2>{box.low[1], box.low[1] + box.size[1]};
    }
}


// Layers ------------------------------------------------------------------------------------------

/// The region of the inequalities as a layer, with the band of the options.
void aux_add_area(Figure &fig, std::vector<Outline> polygons, const Cell &box,
                  const SetColors &colors, const PlotOptions &options) {
    if (options.filled && !std::isinf(options.band_width) && !options.unify) {
        CORA_FAIL(Error::wrong_value, std::string("band_width needs unify=true for a level set: "
                                                  "its cells are not sets of their own"));
    }
    priv_check_band(polygons, options);
    aux_set_limits(fig, box);
    const std::optional<Color> fill =
        options.filled ? std::optional<Color>(colors.face) : std::nullopt;
    Figure::Layer &layer =
        fig.add_polygons(std::move(polygons), colors.edge, fill, options.line_width.value_or(1.0),
                         options.label, options.unify);
    layer.face_alpha = colors.alpha;
    layer.band_width = options.band_width;
    // the edges on the box are not edges of the set
    layer.cut = {box.low[0], box.low[0] + box.size[0], box.low[1], box.low[1] + box.size[1]};
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_add_level_set(Figure &fig, const LevelSet &L, const PlotDims &dims,
                        const SetColors &colors, const PlotOptions &options) {
    // 1. what to draw and where
    const Field field = aux_field(L, dims);
    const Cell box = aux_box(fig);
    const std::vector<Cell> cells = aux_cells(L, field, dims, box);
    // 2. the values at the corners
    const Values v = aux_values(L, field, dims, aux_all_corners(cells));
    // 3. an equality: its line
    if (field.equality) {
        aux_set_limits(fig, box);
        fig.add_polygons(aux_lines(L, field, dims, cells, v), colors.edge, std::nullopt,
                         options.line_width.value_or(1.0), options.label, false);
        return;
    }
    // 4. else the region
    aux_add_area(fig, aux_polygons_of(cells, v), box, colors, options);
}

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
