"""test_tikz - the TikZ export the C++ core writes for Python figures, and that LaTeX reads it
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import os
import shutil
import subprocess
import tempfile
import unittest

import matplotlib


matplotlib.use("Agg")

import cora
import matplotlib.pyplot as plt
import numpy as np


def latex():
    """The pdflatex that has pgfplots, or None."""
    extra = os.path.expanduser("~/.TinyTeX/bin/x86_64-linux")
    path = shutil.which("pdflatex") or shutil.which("pdflatex", path=extra)
    if path is None:
        return None
    env = dict(os.environ, PATH=os.path.dirname(path) + os.pathsep + os.environ["PATH"])
    found = subprocess.run(["kpsewhich", "pgfplots.sty"], capture_output=True, text=True, env=env)
    return path if found.returncode == 0 and found.stdout.strip() else None


class Tikz(unittest.TestCase):
    def setUp(self):
        # every test starts from the same colors, set and reachable set
        cora.plotting.use_cora_colors("CORA:default")
        self.X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))
        self.sys = cora.dynamics.LinearSys(cora.Tensor([[-0.1, 1.0], [-1.0, -0.1]]))
        self.R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)

    def tearDown(self):
        cora.plotting.use_cora_colors("CORA:default")
        plt.close("all")

    def one(self):
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(self.X0, ax=fig[0, 0], label="$X_0$")
        fig[0, 0].set_xlabel("$x_1$")
        fig[0, 0].set_ylabel("$x_2$")
        fig[0, 0].legend()
        return fig

    def group(self):
        cora.plotting.use_cora_colors("CORA:contDynamics")
        fig = cora.plotting.subplots(2, 2, sharex=True, projection={(1, 1): "3d"})
        cora.plotting.plot(self.R, ax=fig[0, 0], label="reachable set")
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        # a grid of figures
        cora.plotting.plot_over_time(self.R, 0, ax=fig[0, 1])
        cora.plotting.plot_over_time(self.R, 1, ax=fig[1, 0])
        fig[1, 0].set_xlabel("$t$")
        cora.plotting.plot(
            cora.sets.Zonotope(cora.Tensor.zeros(3), cora.Tensor.eye(3)), (0, 1, 2), ax=fig[1, 1]
        )
        return fig

    def test_one_axes_is_one_picture_with_an_addplot_per_set(self):
        # the text of one axes: an addplot per set, with its labels
        text = self.one().tikz()
        self.assertIn("\\begin{axis}", text)
        self.assertNotIn("groupplot", text)
        self.assertEqual(text.count("\\addplot"), 1)
        self.assertIn("xlabel={$x_1$}", text)
        self.assertIn("\\addlegendentry{$X_0$}", text)
        self.assertIn("plot filled=CORAcolorBlue", text)

    def test_several_axes_are_one_group_plot_with_shared_axes(self):
        text = self.group().tikz()
        self.assertIn("group size=2 by 2", text)
        self.assertEqual(text.count("\\nextgroupplot"), 4)
        self.assertIn("x descriptions at=edge bottom", text)
        self.assertNotIn("y descriptions", text)
        self.assertIn("\\addplot3", text)
        # labels of the cells
        self.assertIn("view={-35}{30}", text)
        xlabels = [line for line in text.splitlines() if line.strip().startswith("xlabel")]
        self.assertEqual(xlabels, ["  xlabel={$t$},", "  xlabel={x[0]},"])  # the bottom row only

    def test_the_text_is_the_same_every_time(self):
        fig = self.group()
        self.assertEqual(fig.tikz(), fig.tikz())

    def test_cora_colors_are_named_or_written_out(self):
        fig = self.group()
        named = fig.tikz()
        self.assertIn("CORAcolorReachSet", named)
        self.assertNotIn("rgb,1", named)
        explicit = fig.tikz(coramacs=False)
        self.assertNotIn("CORAcolor", explicit)
        self.assertIn("fill={rgb,1:red,0.2706;green,0.5882;blue,1}", explicit)
        standalone = fig.tikz(standalone=True)
        self.assertIn("\\definecolor{CORAcolorReachSet}{rgb}{0.2706,0.5882,1}", standalone)
        self.assertIn("plot filled/.style", self.one().tikz(standalone=True))
        self.assertNotIn("plot filled/.style", self.one().tikz(standalone=True, coramacs=False))

    def test_standalone_is_a_document_and_the_default_is_not(self):
        fig = self.one()
        self.assertTrue(fig.tikz(standalone=True).startswith("\\documentclass"))
        self.assertTrue(fig.tikz(standalone=True).rstrip().endswith("\\end{document}"))
        self.assertTrue(fig.tikz().startswith("%"))
        # groupplots
        self.assertIn("groupplots", self.group().tikz(standalone=True))

    def test_collinear_points_are_thinned_within_a_tolerance(self):
        fig = cora.plotting.subplots(1, 1)
        cora.plotting.plot(Square(), ax=fig[0, 0])
        thin, full = fig.tikz(), fig.tikz(thin=False)
        self.assertLess(thin.count("("), 10)
        self.assertGreater(full.count("("), 400)
        self.assertLess(fig.tikz(thin_tolerance=0.5).count("("), 10)

    def test_the_coordinates_can_go_to_tables_next_to_the_file(self):
        # one axes: a table per plot
        fig = self.one()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "reach.tikz")
            fig.save_tikz(path, external_data=True)
            text = read(path)
            tables = sorted(f for f in os.listdir(folder) if f.endswith(".dat"))
            self.assertEqual(len(tables), text.count("table[x=x"))
            self.assertIn(os.path.join(folder, "reach_1.dat"), text)
            self.assertTrue(read(os.path.join(folder, tables[0])).startswith("x y\n"))
            with self.assertRaises(ValueError):
                fig.tikz(external_data=True)

    def test_a_group_has_a_file_per_axes_that_the_general_file_inputs(self):
        fig = self.group()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "reach.tikz")
            fig.save_tikz(path, external_data=True)
            text = read(path)
            # one file per axes, which the general file inputs
            cells = sorted(f for f in os.listdir(folder) if f.endswith(".tex"))
            self.assertEqual(cells, ["reach_0_0.tex", "reach_0_1.tex", "reach_1_0.tex", "reach_1_1.tex"])
            for cell in cells:
                self.assertIn("\\input{" + os.path.join(folder, cell) + "}", text)
                self.assertIn("\\addplot", read(os.path.join(folder, cell)))
            self.assertNotIn("\\addplot", text)
            self.assertIn("\\nextgroupplot", text)

    def test_a_specification_has_one_style_in_one_block_before_the_axes(self):
        # an unsafe halfspace with a label in one axes, a safe one in the other
        fig = cora.plotting.subplots(1, 2)
        wall = cora.sets.Polytope(cora.Tensor([[1.0, 0.0]]), cora.Tensor([1.0]))
        cora.plotting.plot(self.X0, ax=fig[0, 0])
        cora.plotting.plot(cora.specification.Specification.unsafe_set(wall), ax=fig[0, 0], label="wall")
        cora.plotting.plot(cora.specification.Specification.safe_set(wall), ax=fig[0, 1])
        # the second axes shows a safe set
        fig[0, 0].legend()
        text = fig.tikz()
        self.assertEqual(text.count("\\pgfplotsset{"), 1)
        self.assertLess(text.index("unsafe1/.style"), text.index("\\begin{groupplot}"))
        self.assertIn("safe1/.style", text)
        self.assertIn("\\addplot[unsafe1, draw=none", text)
        self.assertIn("\\addplot[unsafe1, fill=none", text)
        self.assertIn("\\addlegendimage{unsafe1, area legend}", text)

    def two_walls(self, second_unsafe=True):
        fig = cora.plotting.subplots(1, 2)
        wall = cora.sets.Polytope(cora.Tensor([[1.0, 0.0]]), cora.Tensor([1.0]))
        spec = cora.specification.Specification
        cora.plotting.plot(spec.unsafe_set(wall), ax=fig[0, 0], label="wall")
        cora.plotting.plot(spec.unsafe_set(wall) if second_unsafe else spec.safe_set(wall),
                           ax=fig[0, 1], label="wall")
        return fig

    def test_a_group_has_one_joint_legend_below_it(self):
        # the label of both axes once, in one legend of the figure, none in the axes
        fig = self.two_walls()
        legend = fig.legend()
        self.assertEqual([t.get_text() for t in legend.get_texts()], ["wall"])
        self.assertEqual(fig.mpl.legends, [legend])
        self.assertTrue(all(ax.get_legend() is None for ax in fig))
        # TikZ: the entry in the general file, a node with its reference below the group
        text = fig.tikz()
        self.assertEqual(text.count("\\addlegendentry"), 1)
        self.assertIn("legend to name=legend, legend columns=1", text)
        self.assertGreater(text.index("\\pgfplotslegendfromname{legend}"), text.index("\\end{groupplot}"))
        self.assertNotIn("legend pos", text)

    def test_the_joint_legend_reads_by_rows_in_the_order_of_tikz_and_uses_its_columns(self):
        fig = cora.plotting.subplots(1, 2, figsize=(4, 3))
        sets = [cora.sets.Zonotope(cora.Tensor([float(k), 0.0]), 0.1 * cora.Tensor.eye(2))
                for k in range(5)]
        names = [f"label {k}" for k in range(5)]
        for k, (Z, name) in enumerate(zip(sets, names, strict=True)):
            cora.plotting.plot(Z, ax=fig[0, k % 2], label=name)
        legend = fig.legend()
        columns = cora._cora.FigureGrid.legend_columns(names, 4 * 2.54)
        self.assertEqual(legend._ncols, columns)
        # matplotlib fills columns first: the texts, put back by rows, are the labels in order
        texts = [t.get_text() for t in legend.get_texts()]
        rows = -(-len(names) // columns)
        by_rows = [texts[c * rows + r] for r in range(rows) for c in range(columns)]
        # first appearance by cell row-major: the first cell's labels, then the second's
        self.assertEqual(by_rows[:5], ["label 0", "label 2", "label 4", "label 1", "label 3"])
        # the TikZ legend lists the same
        tikz = fig.tikz()
        order = [tikz.index("\\addlegendentry{" + n + "}") for n in by_rows[:5]]
        self.assertEqual(order, sorted(order))
        self.assertIn(f"legend columns={columns}", tikz)

    def test_legends_of_each_axes_can_be_kept(self):
        fig = self.two_walls()
        fig.legend(each=True)
        self.assertTrue(all(ax.get_legend() is not None for ax in fig))
        text = fig.tikz()
        self.assertNotIn("legend to name", text)
        self.assertEqual(text.count("\\addlegendentry"), 2)

    def test_a_label_with_two_looks_keeps_both_entries_and_warns(self):
        fig = self.two_walls(second_unsafe=False)
        with self.assertWarns(UserWarning) as caught:
            legend = fig.legend()
        self.assertIn("'wall' stands for different looks", str(caught.warning))
        self.assertEqual(len(legend.get_texts()), 2)
        self.assertEqual(fig.tikz().count("\\addlegendentry"), 2)

    def test_the_keys_of_a_paper_ticks_and_legend_columns_pass_through(self):
        # two panels, ticks set in matplotlib, a one-column legend, and the keys of a paper
        fig = cora.plotting.subplots(1, 2)
        for ax in fig:
            cora.plotting.plot(self.X0, ax=ax, label="$X_0$")
        fig[0, 0].set_yticks([-0.1, 0.0, 0.1])
        fig.legend(ncol=1)
        text = fig.tikz(horizontal_sep="1.45cm", font="\\scriptsize", axis_options="rounded axis",
                        legend_options="inner sep=1pt", legend_at="group c2r1.outer south",
                        axis_on_top=False, clip=True)
        self.assertIn("horizontal sep=1.45cm", text)
        self.assertIn("\\begin{tikzpicture}\n\\scriptsize\n", text)
        self.assertIn("  rounded axis,\n", text)
        self.assertIn("legend columns=1", text)
        self.assertIn("legend style={inner sep=1pt}", text)
        self.assertNotIn("axis on top", text)
        self.assertIn("\\coordinate (jointlegend) at (group c2r1.outer south);", text)
        # only the ticks set with set_yticks are written; matplotlib's own are not
        self.assertEqual(text.count("ytick="), 1)
        self.assertIn("ytick={-0.1, 0, 0.1}", text)
        self.assertEqual(len(fig.mpl.legends[0].get_texts()), 1)

    # a wrong option is described
    def test_a_wrong_option_is_described(self):
        with self.assertRaises(TypeError) as caught:
            self.one().tikz(standalon=True)
        self.assertIn("standalone", str(caught.exception))

    def test_the_figure_of_the_current_axes_is_written_with_save_tikz(self):
        cora.plotting.plot(self.X0)
        with tempfile.TemporaryDirectory() as folder:
            cora.plotting.save_tikz(os.path.join(folder, "a.tikz"))
            self.assertIn("\\addplot", read(os.path.join(folder, "a.tikz")))

    @unittest.skipIf(latex() is None, "pdflatex with pgfplots is not installed")
    def test_latex_compiles_the_standalone_files(self):
        pdflatex = latex()
        env = dict(os.environ, PATH=os.path.dirname(pdflatex) + os.pathsep + os.environ["PATH"])
        figures = {"one": self.one(), "group": self.group()}
        with tempfile.TemporaryDirectory() as folder:
            for name, fig in figures.items():
                for coramacs in (True, False):
                    base = os.path.join(folder, f"{name}_{coramacs}")
                    fig.save_tikz(base + ".tex", standalone=True, coramacs=coramacs)
                    # compile the output if pdflatex is there
                    done = subprocess.run(
                        [pdflatex, "-interaction=nonstopmode", "-halt-on-error",
                         "-output-directory", folder, base + ".tex"],
                        capture_output=True, text=True, env=env, timeout=300)
                    self.assertEqual(done.returncode, 0, done.stdout[-2000:])
                    self.assertTrue(os.path.exists(base + ".pdf"))
            # the tables are read from where they were written
            base = os.path.join(folder, "tables")
            figures["group"].save_tikz(base + ".tex", standalone=True, external_data=True)
            done = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "-output-directory", folder,
                 base + ".tex"], capture_output=True, text=True, env=env, timeout=300)
            self.assertEqual(done.returncode, 0, done.stdout[-2000:])


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def read(path):
    with open(path) as f:
        return f.read()


class Square(cora.sets.ContSet):
    """A square with many almost collinear points on each edge (bulging out by 1e-7, so that the
    hull of the plot keeps them), for the thinning."""

    def _dim(self): return 2
    def _center(self): return cora.Tensor([0.0, 0.0])
    def _interval(self): return cora.sets.Interval(cora.Tensor([0.0, 0.0]), cora.Tensor([1.0, 1.0]))
    def _project(self, dims): return self
    def _vertices(self):
        t = np.linspace(0, 1, 100, endpoint=False)
        z, o = -1e-7 * t * (1 - t), 1 + 1e-7 * t * (1 - t)
        return np.concatenate([np.stack([t, z], 1), np.stack([o, t], 1), np.stack([1 - t, o], 1),
                               np.stack([1 - o, 1 - t], 1)])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
