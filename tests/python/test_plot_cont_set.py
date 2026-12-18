"""test_plot_cont_set - plot of a set of any class on one, two and three dimensions, in Python

The outline of two dimensions lies in the projection of the set, one dimension draws its interval,
three the faces of its hull, and random points are one layer of dots; sets of several classes.
"""

# Authors:       Claude Sonnet 5.5
# Written:       17-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Tobias Ladner, Niklas Kochdumper, Mark Wetzlinger
# CORA: contSet/@contSet/plot.m
# CORA: contSet/@contSet/plot1D.m
# CORA: contSet/@contSet/plot2D.m
# CORA: contSet/@contSet/plot3D.m
# CORA: contSet/@contSet/plotRandPoint.m
# CORA: contSet/@contSet/projVertices.m
# PROPERTY: contSet/@contSet/plot.m
# PROPERTY: contSet/@contSet/plot1D.m
# PROPERTY: contSet/@contSet/plot2D.m
# PROPERTY: contSet/@contSet/plot3D.m
# PROPERTY: contSet/@contSet/plotRandPoint.m
# PROPERTY: contSet/@contSet/projVertices.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import matplotlib


# the Agg backend draws without a display; it is chosen before pyplot is imported
matplotlib.use("Agg")

import cora
import matplotlib.pyplot as plt
import numpy as np
from cora.sets import Capsule, Ellipsoid, Interval, Polygon, Polytope, Zonotope
from matplotlib.patches import PathPatch


# the sets of three dimensions of several classes
def aux_sets():
    Z = Zonotope(
        np.array([1.0, 0.0, 2.0]),
        np.array([[1.0, 0.3, 0.0], [0.2, 0.8, 0.1], [0.0, 0.2, 0.9], [0.4, -0.3, 0.5]]),
    )
    return [
        Z,
        Z.interval(),
        Polytope(Z),
        Capsule(np.zeros(3), np.array([1.0, 0.5, 0.0]), 0.4),
        Ellipsoid(np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 1.5]])),
    ]


# the plots of sets
class PlotSets(unittest.TestCase):
    def setUp(self):
        cora.plotting.use_cora_colors("CORA:default")
        self.fig, self.ax = plt.subplots()

    def tearDown(self):
        plt.close(self.fig)

    def test_the_outline_lies_in_the_projection(self):
        for S in aux_sets():
            fig, ax = plt.subplots()
            cora.plotting.plot(S, dims=(0, 2), ax=ax)
            patch = next(p for p in ax.patches if isinstance(p, PathPatch))
            points = np.vstack(patch.get_path().to_polygons(closed_only=False))
            P = S.project([0, 2])
            if isinstance(S, (Zonotope, Interval, Polytope)):
                # a polytopic set is drawn by its own vertices
                self.assertTrue(np.all(P.contains(points, "exact", 1e-6)), S.class_name)
            else:
                # a round one by a polygon that holds it
                outline = Polygon(points)
                rng = np.random.default_rng(4)
                for d in rng.standard_normal((12, 2)):
                    self.assertGreaterEqual(
                        float(np.squeeze(outline.support_function(d))),
                        float(np.squeeze(P.support_function(d))) - 1e-9,
                    )
            plt.close(fig)

    def test_one_dimension_is_the_interval(self):
        for S in aux_sets():
            fig, ax = plt.subplots()
            cora.plotting.plot(S, dims=(1,), ax=ax)
            I = S.project([1]).interval()
            xs = np.concatenate([np.ravel(p.get_path().vertices[:, 0]) for p in ax.patches] +
                                [np.ravel(line.get_xdata()) for line in ax.lines])  # fmt: skip
            # the bar runs from the lower to the upper bound
            self.assertAlmostEqual(float(xs.min()), float(np.squeeze(I.inf)), places=6)
            self.assertAlmostEqual(float(xs.max()), float(np.squeeze(I.sup)), places=6)
            plt.close(fig)

    def test_three_dimensions_are_faces(self):
        # a 3-D axes takes the faces of the hull as collections
        for S in aux_sets():
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
            cora.plotting.plot(S, dims=(0, 1, 2), ax=ax)
            self.assertGreater(len(ax.collections), 0, S.class_name)
            plt.close(fig)

    def test_random_points_are_dots(self):
        # fifteen random points are fifteen dots
        rng = cora.Rng(4)
        for S in aux_sets():
            fig, ax = plt.subplots()
            cora.plotting.plot_rand_point(S, dims=(0, 1), num_points=15, rng=rng, ax=ax)
            dots = sum(len(c.get_offsets()) for c in ax.collections)
            n = dots + sum(len(line.get_xdata()) for line in ax.lines)
            self.assertEqual(n, 15, S.class_name)
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
