// figure - one pair of axes: the layers plot() has drawn, written as SVG or TikZ or handed on
//
// plot() puts layers into a figure with every choice made (colors, widths, order, the union of
// overlapping sets); the figure writes them as SVG or pgfplots code, or a wrapper takes them out
// with layers() and draws them itself (the Python plot draws them with matplotlib). Nothing is
// computed until then, so the order of the plot calls does not matter: layers are stacked by
// their zorder, the limits come from everything drawn, and the regions of a specification reach
// to the limits. A region is one layer with one edge and one face: renderers draw its face cut to
// the axes without an edge, and its edge only along the rows of the set, never on the axes. With
// the plot option edge_overlay, each set or region also gets a dashed copy of its edge as a layer
// above every other layer, without a legend entry. A FigureGrid is several figures in rows and
// columns (a pgfplots groupplot). A zoom is an inset that draws the layers a second time within
// other limits.
//
// Syntax:
//           plot(R, {0, 1});
//           figure().save("reach.svg");
//           figure().save_tikz("reach.tikz");
//           Figure f;
//           plot(f, R, {0, 1});
//           f.zoom({.x = {7, 10}, .y = {-0.0015, 0.0015}, .at = Corner::lower_right});
//           FigureGrid g(2, 2);
//           plot(g.at(0, 1), R);
//
// See also: cora/global/plot/plot.h, plot/color.h, plot/tikz.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   11-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/tikz.h"

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::plotting {

/// Where the inset of a zoom stands in the axes; `best` is the corner that covers the least data.
enum class Corner {
    /// The corner that covers the least of the drawn sets.
    best,
    /// The upper left corner of the axes.
    upper_left,
    /// The upper right corner of the axes.
    upper_right,
    /// The lower left corner of the axes.
    lower_left,
    /// The lower right corner of the axes.
    lower_right,
};


// One Axes ----------------------------------------------------------------------------------------

/// One pair of axes: the layers that plot() has drawn, written as SVG or TikZ or handed on.
class Figure {
  public:
    /// A row a'x <= b of a region: the halfspace on the side of -a.
    struct Row {
        /// The normal a.
        Point a;
        /// The offset b.
        double b;
    };

    /// What a layer draws.
    enum class Kind {
        /// Filled polygons.
        polygons,
        /// A polyline.
        polyline,
        /// Points.
        points,
        /// The face of a region.
        region,
        /// The outline of a region, a layer of its own on top of every other layer.
        region_edge,
        /// A surface.
        surface,
    };

    /// One thing drawn. `zorder` stacks layers: the higher ones lie on top (regions 0, reachable
    /// sets 1, their time points 2, sets 3, lines and points 4, edges on top 5).
    struct Layer {
        /// What the layer draws.
        Kind kind;
        /// The polygons of Polygons; of Polyline and Points one, the points.
        std::vector<Outline> polygons;
        /// The faces of a polytope, for Surface.
        std::vector<std::vector<Point3>> faces;
        /// The color of the edge.
        Color edge;
        /// The color of the face.
        Color face;
        /// Whether the layer is filled.
        bool filled = false;
        /// Whether the polygons are united into one.
        bool unify = true;
        /// Whether the line is dashed.
        bool dashed = false;
        /// The opacity of the fill; the outline is opaque.
        double face_alpha = 1;
        /// The width of the line.
        double line_width = 1;
        /// The radius of a point.
        double radius = 2;
        /// A region: the rows a'x <= b of the set that it shades.
        std::vector<Row> rows = {};
        /// A region, or filled convex polygons: how far inwards from the edge the fill goes, in
        /// fractions of the axes; infinity fills all.
        double band_width = std::numeric_limits<double>::infinity();
        /// The widths {x, y} that band_width is a fraction of, if not those of the box drawn in.
        std::optional<std::array<double, 2>> band_box = std::nullopt;
        /// Polygons cut off at this box {x0, x1, y0, y1}: edges on it have no band.
        std::optional<std::array<double, 4>> cut = std::nullopt;
        /// An unbounded set: points that the limits show if no other data give them.
        Outline anchors = {};
        /// The name of the style of a region in TikZ, to which a number is appended ("unsafe").
        std::string style = "region";
        /// The label in the legend.
        std::string label = "";
        /// The order in which the layers are drawn.
        int zorder = 3;

        /// Whether these are filled polygons with a band, which are drawn like a region.
        bool banded() const {
            return kind == Kind::polygons && filled &&
                   band_width < std::numeric_limits<double>::infinity();
        }
    };

    /// Text of the figure, as LaTeX where it is written as TikZ; empty axis labels are set by
    /// plot() from the dimensions shown.
    std::string title, xlabel, ylabel, zlabel;

    /// Whether one unit is as long on both axes.
    bool equal_axes = false;


    // Zoom ---------------------------------------------------------------------------------------

    /// A zoomed copy of a region: the inset's limits `x` and `y`, where it stands (`at`, or `box`
    /// in axes fractions {x0, y0, x1, y1}, y up), its `size` in fractions of the axes, and
    /// whether its ticks carry numbers.
    struct Zoom {
        /// The limits of the zoomed region on the x axis.
        std::array<double, 2> x;
        /// The limits of the zoomed region on the y axis.
        std::array<double, 2> y;
        /// The corner of the axes where the inset stands.
        Corner at = Corner::best;
        /// The width and height of the inset in fractions of the axes.
        std::array<double, 2> size = {0.35, 0.3};
        /// The inset as {x0, y0, x1, y1} in fractions of the axes; replaces `at` and `size`.
        std::optional<std::array<double, 4>> box = std::nullopt;
        /// Whether the ticks of the inset carry numbers.
        bool tick_labels = false;
        /// Whether a band covers the same data range as in the axes (a magnification), else the
        /// same fraction of the inset as of the axes.
        bool scale_bands = true;
        /// The positions of the inset's ticks, if they are not chosen from its limits.
        std::optional<std::vector<double>> xticks = std::nullopt, yticks = std::nullopt;
    };

    /// Where a zoom is drawn, in fractions of the axes (y up): the marked region, the inset, and
    /// the connector lines as pairs (corner of the region, corner of the inset). The corners
    /// count 0 lower left, 1 lower right, 2 upper right, 3 upper left.
    struct ZoomLayout {
        /// The region as {x0, y0, x1, y1}.
        std::array<double, 4> rect;
        /// The inset as {x0, y0, x1, y1}.
        std::array<double, 4> inset;
        /// The two lines that join the nearest corners (none if the two overlap).
        std::vector<std::array<int, 2>> links;
    };

    /// Whether the labelled layers get a legend: off until legend() is called, as matplotlib's.
    bool legend_on = false;

    /// Shows the legend of the labelled layers (matplotlib's plt.legend()).
    void legend(bool on = true) { legend_on = on; }

    /// 2, or 3 once a surface is drawn (plot of three dimensions); the two cannot be mixed.
    int dimension = 2;

    /// The view of a three-dimensional figure in degrees, as MATLAB's view(azimuth, elevation).
    double azimuth = -35, elevation = 30;

    /// The axis limits, if they are not those of the data (with a margin).
    std::optional<std::array<double, 2>> xlim, ylim, zlim;

    /// The positions of the ticks, if they are not chosen from the limits.
    std::optional<std::vector<double>> xticks, yticks;

    /// The size of the drawing in pixels.
    double width = 640, height = 480;

    /// Polygons: with `face` set they are filled. With `unify` they are replaced by their union
    /// (union_polygons), so that overlaps neither darken nor show inner edges.
    Layer &add_polygons(std::vector<Outline> polygons, Color edge, std::optional<Color> face,
                        double line_width, const std::string &label, bool unify = true);

    /// A line through the points.
    Layer &add_polyline(std::vector<Point> points, Color color, double line_width,
                        const std::string &label);

    /// Dots at the points.
    Layer &add_points(std::vector<Point> points, Color color, double radius,
                      const std::string &label);

    /// The faces of a polytope in space, filled if `face` is set.
    Layer &add_surface(std::vector<std::vector<Point3>> faces, Color edge,
                       std::optional<Color> face, double line_width, const std::string &label);

    /// The region {x | a'x <= b for all rows}, shaded up to the limits of the figure; its edge
    /// lies on the rows. `style` names it in TikZ.
    Layer &add_region(std::vector<Row> rows, Color edge, Color face, const std::string &label,
                      const std::string &style = "region");

    /// Adds, for each polygon layer and region from index `first` on, a copy of its edge as a
    /// layer of its own: dashed, above all other layers, with no legend entry. The layers
    /// themselves stay as they are; copies of one call keep their relative order.
    void edge_overlay_layers(std::size_t first);

    /// The next color of the default order (blue, red, yellow, ...): each call gives the next
    /// one, so successive plots differ. clear() starts again with the first.
    Color next_color();

    /// The part of the polygon where sign * (a'x - b) >= 0, cut edge by edge: how a region
    /// is limited to the axes.
    static Outline clip_region(const Outline &polygon, Point a, double b, double sign);

    /// What a region draws in a box: the face (layer region), and the edge (layer region_edge),
    /// which lies on the rows only.
    struct RegionShape {
        /// The face: outer boundaries counter-clockwise, holes clockwise; cut to the box. With a
        /// band_width the points within it of the edge, else the whole set.
        std::vector<Outline> faces;
        /// The pieces of the edge that are open: parts of the rows' lines within the box.
        std::vector<Outline> lines;
        /// The pieces of the edge that are closed (the set lies inside the box); the first
        /// point is not repeated.
        std::vector<Outline> loops;
    };

    /// The shape of a region (or of its edge layer, or of banded polygons) in the box x0..x1
    /// times y0..y1. The edge of a region is the part of the boundary of the set that lies on a
    /// row; where the set only meets the box there is none. Polygons keep their outlines.
    static RegionShape region_shape(const Layer &region, double x0, double x1, double y0,
                                    double y1);

    /// The layers, in the order they were added; take_layers hands them on and empties the figure
    /// of them (its texts and its color counter stay).
    const std::vector<Layer> &layers() const { return layers_; }

    /// Hands over the layers, and leaves the figure without any.
    std::vector<Layer> take_layers();

    /// The layer at index `i` (in the order added), to change how it looks.
    Layer &layer(std::size_t i) { return layers_.at(i); }

    /// The limits of the axes: `xlim` and so on, else the extent of the layers with a margin; with
    /// `equal_axes` and a drawing area of pw x ph (pw > 0), widened so that one unit is as long
    /// on both axes. The third pair is that of the z axis.
    struct Limits {
        /// The lower bound of the x axis.
        double x0;
        /// The upper bound of the x axis.
        double x1;
        /// The lower bound of the y axis.
        double y0;
        /// The upper bound of the y axis.
        double y1;
        /// The lower bound of the z axis.
        double z0;
        /// The upper bound of the z axis.
        double z1;
    };

    /// The limits of the axes, with the padding pw and ph of the plot.
    Limits limits(double pw = 0, double ph = 0) const;

    /// A point of space in the picture plane of the view (azimuth, elevation), and its depth:
    /// the larger, the closer to the viewer.
    Point view(const Point3 &p, double *depth = nullptr) const;

    /// Adds a zoomed inset of the region x times y: the layers drawn again within those limits,
    /// the region marked by a rectangle in the axes and joined to the inset by two lines. A
    /// second call replaces the first.
    void zoom(const Zoom &z);

    /// The zoom of the figure, if it has one.
    const std::optional<Zoom> &zoomed() const { return zoom_; }

    /// Where the zoom stands in axes with the limits `lim` (the figure must be zoomed).
    ZoomLayout zoom_layout(const Limits &lim) const;

    /// The area of the inset as a rectangle in data coordinates of `lim`, so that a legend keeps
    /// off it; empty if the figure is not zoomed.
    std::vector<Outline> zoom_area(const Limits &lim) const;

    /// A corner of a box {x0, y0, x1, y1} by its number: 0 lower left, 1 lower right, 2 upper
    /// right, 3 upper left.
    static Point box_corner(const std::array<double, 4> &box, int corner);

    /// Removes everything.
    void clear();


    // Output --------------------------------------------------------------------------------------

    /// The figure as SVG text, and written to `path`.
    std::string svg() const;

    /// Writes the figure as SVG to a file.
    void save(const std::string &path) const;

    /// The figure as pgfplots code (see TikzOptions), and written to `path`.
    std::string tikz(const TikzOptions &options = {}) const;

    /// Writes the figure as TikZ to a file.
    void save_tikz(const std::string &path, const TikzOptions &options = {}) const;

  private:
    std::vector<Layer> layers_;
    int colors_given_ = 0;
    std::optional<Zoom> zoom_;
};


// Several Axes ------------------------------------------------------------------------------------

/// Figures in `rows` x `cols` cells, drawn as one picture: SVG cells, or one pgfplots groupplot.
class FigureGrid {
  public:
    /// The grid of rows times cols figures.
    FigureGrid(int rows, int cols);

    /// With `share_x` all cells have the same x limits (the union of theirs), and the x axis is
    /// labeled under the last row only; `share_y` likewise for y and the first column.
    bool share_x = false, share_y = false;

    /// With `joint_legend` (the default) the cells whose legend is on share one legend, centred
    /// below the grid in TikZ and in the Python plot: the labels of all cells, each once, in the
    /// order they appear. Without it every cell has its own legend. (SVG: always per cell.)
    bool joint_legend = true;

    /// The size of the whole drawing in pixels.
    double width = 640, height = 480;

    /// The labelled layers of the joint legend, none unless it is shown (`joint_legend`, several
    /// cells, a legend on). Cell by cell, by zorder, one per label and look; a label with two
    /// looks is warned about once. TikZ, SVG and the Python plot list the same.
    std::vector<const Figure::Layer *> joint_legend_layers() const;

    /// The columns of a joint legend of `labels` in a group `width_cm` wide: as many as fit, 1 to
    /// 4 (an entry takes about 1.2 cm and 0.17 cm per character); TikZ, SVG and Python use it.
    static int legend_columns(const std::vector<std::string> &labels, double width_cm);

    /// The columns of the joint legend, filled row by row; 0 takes as many as fit
    /// (legend_columns).
    int legend_ncols = 0;

    /// The number of rows.
    int rows() const { return rows_; }

    /// The number of columns.
    int cols() const { return cols_; }

    /// The figure in cell (row, col), 0-based.
    Figure &at(int row, int col);

    /// The figure at a row and a column.
    const Figure &at(int row, int col) const;

    /// The grid as SVG text, written to `path`, as pgfplots code, and written to `path`.
    std::string svg() const;

    /// Writes the grid as SVG to a file.
    void save(const std::string &path) const;

    /// The grid as TikZ.
    std::string tikz(const TikzOptions &options = {}) const;

    /// Writes the grid as TikZ to a file.
    void save_tikz(const std::string &path, const TikzOptions &options = {}) const;

  private:
    int rows_, cols_;
    std::vector<Figure> cells_;
};

/// The current figure, which plot() draws into.
Figure &figure();

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
