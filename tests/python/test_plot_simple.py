"""test_plot_simple - the plots of level sets, halfspaces, splits and densities

Each plot once from Python: the layers it adds.
"""

# Authors:       Claude Sonnet 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Tobias Ladner, Matthias Althoff
# CORA: contSet/@levelSet/plot.m
# CORA: contSet/@polytope/plotHalfspaces.m
# CORA: contSet/@conZonotope/plotZono.m
# CORA: contSet/@conZonotope/plot.m
# CORA: contSet/@polyZonotope/plot3D.m
# CORA: contSet/@conPolyZono/plot3D.m
# CORA: contSet/@probZonotope/plot.m
# CORA: contSet/@probZonotope/singleGenPlot.m
# CORA: contSet/@taylm/plot.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import matplotlib


# the Agg backend draws without a display; it is chosen before pyplot is imported
matplotlib.use("Agg")

import cora
import matplotlib.pyplot as plt
import numpy as np


class Plots(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    # the plots of sets that need their own drawing
    def test_plots(self):
        _, ax = plt.subplots()
        x = cora.tensor.Expr.var(0)
        cora.plotting.plot(cora.sets.LevelSet(x * x - 1.0, 2, "<="), ax=ax)
        cora.plotting.plot_halfspaces(cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([1.0])), ax=ax)
        constrained = cora.sets.ConZonotope(cora.sets.Zonotope(np.zeros(2), np.eye(2)))
        cora.plotting.plot_zono(constrained, ax=ax)
        cora.plotting.plot(constrained, ax=ax)
        cora.plotting.plot_splits(constrained, 1, ax=ax)
        cora.plotting.plot(cora.sets.Taylm.generate_random(cora.Rng(1), 2), ax=ax)
        self.assertEqual(len(ax._cora_figure.layers()), 7)

    # the plots in space
    def test_space(self):
        box = cora.sets.PolyZonotope(cora.sets.Zonotope(np.zeros(3), np.eye(3)))
        ax = plt.figure().add_subplot(projection="3d")
        cora.plotting.plot_splits(box, 1, (0, 1, 2), ax=ax)
        cora.plotting.plot_splits(cora.sets.ConPolyZono(box), 1, (0, 1, 2), ax=ax)
        self.assertEqual(len(ax._cora_figure.layers()), 2)
        law = cora.sets.ProbZonotope(cora.sets.Zonotope(np.zeros(2), np.zeros((0, 2))), np.eye(2))
        density = plt.figure().add_subplot(projection="3d")
        cora.plotting.plot(law, ax=density)
        cora.plotting.plot_single_gen(law, ax=density)
        self.assertEqual(len(density._cora_figure.layers()), 3)


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
