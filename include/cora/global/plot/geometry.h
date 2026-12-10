// geometry - faces of a convex hull, and the corner of a legend
//
// hull_faces gives the faces of the convex hull of points in space, and unit_boxes and
// legend_corner choose the corner of a figure in which a legend covers the least of the drawn sets.
// The union and thinning of polygons (union_polygons, thin_polygon) are host geometry, in
// cora/global/geometry.h.
//
// Syntax:
//           faces = hull_faces(points);
//           boxes = unit_boxes(layers, x0, x1, y0, y1);
//           corner = legend_corner(boxes, w, h);
//
// Inputs:
//           points - points in space
//           layers - the polygons of each layer of a figure
//           x0 - the lower limit of the x axis
//           x1 - the upper limit of the x axis
//           y0 - the lower limit of the y axis
//           y1 - the upper limit of the y axis
//           boxes - the boxes {x0, x1, y0, y1} of the drawn polygons in the unit square of the
//             axes
//           w - the width of the legend in the unit square
//           h - the height of the legend in the unit square
//
// Outputs:
//           faces - the faces of the hull, each a polygon seen counter-clockwise from outside,
//             coplanar triangles merged; a point is one face of one point, a segment a face of two
//           boxes - the box {x0, x1, y0, y1} of every non-empty polygon, in units of the axes
//           corner - 0 upper right, 1 upper left, 2 lower left, 3 lower right
//
// See also: cora/global/geometry.h, cora/global/plot/figure.h, cora/global/plot/plot.h

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"

#include <array>
#include <vector>

namespace cora::plotting {

/// The faces of the convex hull of the points, each a polygon seen counter-clockwise from
/// outside, coplanar triangles merged. A flat point set gives one face, a segment a face of two
/// points, and a single point a face of one.
std::vector<std::vector<Point3>> hull_faces(const std::vector<Point3> &points);

/// The corner for a legend of size w x h in the unit square of the axes (y up) that covers the
/// least of the boxes {x0, x1, y0, y1} of the drawn sets: 0 upper right, 1 upper left, 2 lower
/// left, 3 lower right, the first on a tie (as matplotlib's and pgfplots' default order).
int legend_corner(const std::vector<std::array<double, 4>> &boxes, double w, double h);

/// The boxes {x0, x1, y0, y1} of the polygons of a figure's layers in the unit square of the
/// limits, for legend_corner.
std::vector<std::array<double, 4>> unit_boxes(const std::vector<std::vector<Outline>> &layers,
                                              double x0, double x1, double y0, double y1);

} // namespace cora::plotting

// ---------------------------------------  END OF CODE  ---------------------------------------- //
