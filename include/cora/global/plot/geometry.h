// geometry - union and thinning of polygons, faces of a convex hull, and the corner of a legend
//
// union_polygons unites polygons into closed loops, thin_polygon drops the vertices of a polygon
// that are within a resolution of the line through their neighbors, hull_faces gives the faces of
// the convex hull of points in space, and unit_boxes and legend_corner choose the corner of a
// figure in which a legend covers the least of the drawn sets.
//
// Syntax:
//           loops = union_polygons(polygons);
//           loops = union_polygons(polygons, resolution);
//           p = thin_polygon(polygon, resolution);
//           p = thin_polygon(polygon, resolution, closed);
//           faces = hull_faces(points);
//           boxes = unit_boxes(layers, x0, x1, y0, y1);
//           corner = legend_corner(boxes, w, h);
//
// Inputs:
//           polygons - polygons that may overlap, each a list of plane points
//           polygon - the vertices of one polygon, plane points
//           resolution - the distance below which corners are dropped, per axis for thin_polygon
//           closed - whether the polygon is closed (default true)
//           points - points in space
//           layers - the polygons of each layer of a figure
//           x0 - the lower limit of the x axis
//           x1 - the upper limit of the x axis
//           y0 - the lower limit of the y axis
//           y1 - the upper limit of the y axis
//           boxes - the intervals {x0, x1, y0, y1} of the drawn polygons in the unit square of the
//             axes
//           w - the width of the legend in the unit square
//           h - the height of the legend in the unit square
//
// Outputs:
//           loops - outer boundaries counter-clockwise, holes clockwise
//           p - the polygon without the dropped vertices; a closed one keeps at least three
//             vertices if it had them
//           faces - the faces of the hull, each a polygon seen counter-clockwise from outside,
//             coplanar triangles merged; a point is one face of one point, a segment a face of two
//           boxes - the interval {x0, x1, y0, y1} of every non-empty polygon, in units of the axes
//           corner - 0 upper right, 1 upper left, 2 lower left, 3 lower right
//
// See also: cora/global/plot/figure.h, cora/global/plot/plot.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   03-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/global/tensor/tolerance.h"


#include <array>
#include <vector>

namespace cora::plotting {

/// The union of the polygons as closed loops: outer boundaries counter-clockwise, holes
/// clockwise; corners within `resolution` of the extent are dropped first.
std::vector<sets::Outline> union_polygons(const std::vector<sets::Outline> &polygons,
                                          double resolution = numerics::kPlotResolution);

/// The polygon without the vertices that lie within resolution (per axis) of the line through their
/// neighbors, which also removes repeated points (Douglas-Peucker). A closed polygon keeps at
/// least three vertices if it had them.
sets::Outline thin_polygon(const sets::Outline &polygon, sets::Point resolution,
                           bool closed = true);

/// The faces of the convex hull of the points, each a polygon seen counter-clockwise from
/// outside, coplanar triangles merged. A flat point set gives one face, a segment a face of two
/// points, and a single point a face of one.
std::vector<std::vector<sets::Point3>> hull_faces(const std::vector<sets::Point3> &points);

/// The corner for a legend of size w x h in the unit square of the axes (y up) that covers the
/// least of the intervals {x0, x1, y0, y1} of the drawn sets: 0 upper right, 1 upper left, 2 lower
/// left, 3 lower right, the first on a tie (as matplotlib's and pgfplots' default order).
int legend_corner(const std::vector<std::array<double, 4>> &boxes, double w, double h);

/// The intervals {x0, x1, y0, y1} of the polygons of a figure's layers in the unit square of the
/// limits, for legend_corner.
std::vector<std::array<double, 4>> unit_boxes(const std::vector<std::vector<sets::Outline>> &layers,
                                              double x0, double x1, double y0, double y1);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
