"""test_figure - cora.plotting.subplots: a figure of several axes that remembers what CORA drew on each
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import tempfile
import unittest

import matplotlib


# the Agg backend draws without a display; it is chosen before pyplot is imported
matplotlib.use("Agg")

import cora
import matplotlib.pyplot as plt
from cora.errors import WrongValue


class Subplots(unittest.TestCase):
    def setUp(self):
        # the CORA colors make the color checks independent of matplotlib's cycle
        cora.plotting.use_cora_colors("CORA:default")
        self.X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))
        self.sys = cora.dynamics.LinearSys(cora.Tensor([[-0.1, 1.0], [-1.0, -0.1]]))

    def tearDown(self):
        plt.close("all")

    def test_it_wraps_the_axes_in_rows_and_columns(self):
        fig = cora.plotting.subplots(2, 3)
        self.assertEqual((fig.rows, fig.cols, len(fig)), (2, 3, 6))
        self.assertIs(fig[1, 2], fig.axes[5])
        self.assertIs(fig[4], fig.axes[4])
        self.assertEqual(list(fig), fig.axes)
        self.assertIsInstance(fig.mpl, matplotlib.figure.Figure)
        self.assertEqual(len(fig.mpl.axes), 6)

    def test_what_is_drawn_stays_with_its_axes(self):
        fig = cora.plotting.subplots(1, 2)
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        cora.plotting.plot(self.X0, ax=fig[0, 1])
        # cells hold the patches
        self.assertEqual(len(fig[0, 0].patches), 2)
        grid = fig.core()
        self.assertEqual([len(grid.at(0, c).layers()) for c in range(2)], [2, 1])

    def test_axes_without_a_figure_are_drawn_in_cora_colors_too(self):
        _, ax = plt.subplots()
        cora.plotting.plot(self.X0, ax=ax)
        self.assertEqual(ax._cora_figure.layers()[0]["face"], cora.plotting.cora_color("CORA:blue"))

    def test_sharing_is_for_matplotlib_and_the_core(self):
        fig = cora.plotting.subplots(2, 1, sharex=True)
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        cora.plotting.plot(self.X0, ax=fig[1, 0])
        self.assertIs(fig[0, 0].get_shared_x_axes().joined(fig[0, 0], fig[1, 0]), True)
        self.assertTrue(fig.core().share_x)
        self.assertFalse(fig.core().share_y)

    def test_a_cell_can_be_three_dimensional(self):
        fig = cora.plotting.subplots(1, 2, projection={(0, 1): "3d"})
        self.assertNotEqual(fig[0, 0].name, "3d")
        self.assertEqual(fig[0, 1].name, "3d")
        Z = cora.sets.Zonotope(cora.Tensor.zeros(3), cora.Tensor.eye(3))
        cora.plotting.plot(Z, dims=(0, 1, 2), ax=fig[0, 1])
        # a 3-D cell
        self.assertEqual(fig.core().at(0, 1).dimension, 3)
        self.assertEqual(cora.plotting.subplots(1, 1, projection="3d")[0, 0].name, "3d")

    def test_the_figure_is_svg_in_a_notebook(self):
        fig = cora.plotting.subplots(1, 2)
        cora.plotting.plot(self.X0, ax=fig[0, 0], label="initial set")
        # a legend only after ax.legend(), as in matplotlib
        fig[0, 0].legend()
        svg = fig._repr_svg_()
        self.assertTrue(svg.startswith("<svg"))
        self.assertEqual(svg, fig.svg())
        self.assertIn("initial set", svg)

    def test_the_texts_and_limits_of_matplotlib_are_taken_over(self):
        fig = cora.plotting.subplots(1, 2)
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        fig[0, 0].set_title("phase")
        fig[0, 0].set_xlabel("$x_1$")
        fig[0, 0].set_xlim(-1, 3)
        grid = fig.core()
        cell = grid.at(0, 0)
        self.assertEqual((cell.title, cell.xlabel), ("phase", "$x_1$"))
        self.assertEqual(tuple(cell.xlim), (-1.0, 3.0))
        self.assertIsNone(grid.at(0, 1).xlim)

    # a matplotlib figure becomes a CORA figure
    def test_a_matplotlib_figure_becomes_a_cora_figure(self):
        mpl_figure, axes = plt.subplots(2, 2)
        cora.plotting.plot(self.X0, ax=axes[1, 0])
        fig = cora.plotting.Figure.of(mpl_figure)
        self.assertEqual((fig.rows, fig.cols), (2, 2))
        self.assertEqual(len(fig.core().at(1, 0).layers()), 1)
        text = fig.tikz()
        self.assertIn("group size=2 by 2", text)

    def test_the_figure_is_saved_like_a_matplotlib_one(self):
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "figure.png")
            fig.savefig(path)
            self.assertGreater(os.path.getsize(path), 0)
            fig.save_tikz(os.path.join(folder, "figure.tikz"))
            self.assertTrue(os.path.exists(os.path.join(folder, "figure.tikz")))


class Zoom(unittest.TestCase):
    """A zoomed inset: matplotlib's inset axes, and the core's TikZ and SVG of the same."""

    def setUp(self):
        cora.plotting.use_cora_colors("CORA:default")
        self.Z = cora.sets.Zonotope(cora.Tensor([8.5, 0.0]), cora.Tensor([[1.0, 0.0], [0.0, 0.001]]))
        # a decaying sequence in a tall box, so that the region lies above the inset
        self.points = [[float(i), 2.0 ** -i] for i in range(11)] + [[0.0, -2.0], [0.0, 2.0]]

    def tearDown(self):
        plt.close("all")

    def zoomed(self, **kwargs):
        fig = cora.plotting.subplots()
        cora.plotting.plot(self.points, ax=fig[0, 0], label="curve")
        cora.plotting.plot(self.Z, ax=fig[0, 0], label="box")
        inset = fig.zoom(x=(7, 10), y=(-0.0015, 0.0015), **kwargs)
        return fig, inset

    def test_the_inset_has_the_limits_of_the_region_and_the_layers(self):
        fig, inset = self.zoomed(at="lower right")
        self.assertEqual((inset.get_xlim(), inset.get_ylim()), ((7, 10), (-0.0015, 0.0015)))
        # the layers are drawn again in the inset, without legend entries
        self.assertEqual(len(inset.patches), 1)
        self.assertEqual(len(inset.lines), 1)
        self.assertEqual(inset.get_legend_handles_labels(), ([], []))
        # the rectangle and the lines of indicate_inset_zoom
        self.assertIsNotNone(fig[0, 0]._cora_indicator)

    def test_the_inset_stands_where_it_is_told(self):
        # the corners: the centre of the inset lies on that side of the centre of the axes
        for at, left, lower in (("upper left", True, False), ("lower right", False, True),
                                ("lower_left", True, True), ("upper right", False, False)):
            _, inset = self.zoomed(at=at)
            bounds = inset.get_position()
            main = inset.get_figure().axes[0].get_position()
            centre_x = (bounds.x0 + bounds.x1) / 2 < (main.x0 + main.x1) / 2
            centre_y = (bounds.y0 + bounds.y1) / 2 < (main.y0 + main.y1) / 2
            self.assertEqual((centre_x, centre_y), (left, lower), at)
            plt.close("all")
        # a box in fractions of the axes
        _, inset = self.zoomed(box=(0.1, 0.5, 0.4, 0.8))
        main = inset.get_figure().axes[0].get_position()
        self.assertAlmostEqual(inset.get_position().width / main.width, 0.3)

    def test_layers_drawn_after_the_zoom_appear_in_the_inset(self):
        fig, inset = self.zoomed(at="lower right")
        cora.plotting.plot(self.Z, ax=fig[0, 0], label="again")
        self.assertEqual(len(inset.patches), 2)

    def test_ticks_carry_numbers_only_on_request(self):
        _, plain = self.zoomed()
        _, labelled = self.zoomed(tick_labels=True)
        self.assertFalse(plain.xaxis.get_tick_params()["labelbottom"])
        self.assertTrue(labelled.xaxis.get_tick_params()["labelbottom"])

    def test_the_inset_has_its_ticks_where_it_is_told(self):
        fig, inset = self.zoomed(at="lower right", xticks=[8, 9], yticks=[-0.001, 0.001])
        self.assertEqual(list(inset.get_xticks()), [8, 9])
        self.assertEqual(list(inset.get_yticks()), [-0.001, 0.001])
        self.assertIn("xtick={8, 9}, ytick={-0.001, 0.001}", fig.tikz())

    def test_tikz_and_svg_draw_the_inset_too(self):
        fig, _ = self.zoomed(at="lower right")
        # the rectangle, a second axes and the two lines in the text
        text = fig.tikz()
        self.assertIn("\\draw[black, very thin] (axis cs:7,-0.0015) rectangle (axis cs:10,0.0015);", text)
        self.assertEqual(text.count("\\begin{axis}"), 2)
        self.assertEqual(text.count("\\draw[black, very thin] (zoom"), 2)
        # SVG cuts the layers of the inset at its frame
        self.assertIn("<clipPath id=\"zoom0_0\">", fig.svg())
        # the same text as the C++ core writes for the figure of the axes
        self.assertEqual(text, fig.core().at(0, 0).tikz())

    def test_the_function_zooms_the_current_axes(self):
        # the function draws on the axes it is given, like plot
        ax = plt.figure().gca()
        cora.plotting.plot(self.points, ax=ax)
        inset = cora.plotting.zoom((7, 10), (0, 0.01), ax=ax, size=(0.3, 0.2))
        # the axes keep the inset, and the core the zoom, for the TikZ and SVG export
        self.assertIs(ax._cora_inset, inset)
        self.assertEqual(ax._cora_figure.zoom_limits, (7, 10, 0, 0.01))

    def test_a_second_zoom_replaces_the_first(self):
        # one inset per axes
        fig, first = self.zoomed()
        second = fig.zoom(x=(1, 2), y=(0, 1))
        self.assertIsNot(first, second)
        self.assertEqual(len(fig[0, 0].child_axes), 1)

    def test_wrong_arguments_are_refused(self):
        fig = cora.plotting.subplots()
        cora.plotting.plot(self.points, ax=fig[0, 0])
        with self.assertRaises(WrongValue):
            fig.zoom(x=(3, 3), y=(0, 1))
        with self.assertRaises(WrongValue):
            fig.zoom(x=(0, 1), y=(0, 1), at="middle")
        with self.assertRaises(WrongValue):
            fig.zoom(x=(0, 1), y=(0, 1), size=(0, 0.3))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
