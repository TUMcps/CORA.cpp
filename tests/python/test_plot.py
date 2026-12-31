"""test_plot - cora.plotting.plot draws what the C++ plotting core decided, with matplotlib
"""

# Authors:       Claude Sonnet 5.5
# Written:       29-September-2026
# Last update:   11-December-2026
# Reviewed:      ---

# CORA authors: Tobias Ladner
# CORA: specification/@specification/plot.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import unittest

import matplotlib


# the Agg backend draws without a display; it is chosen before pyplot is imported
matplotlib.use("Agg")

import cora
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch


class Plot(unittest.TestCase):
    def setUp(self):
        # the CORA colors make the color checks independent of matplotlib's cycle
        cora.plotting.use_cora_colors("CORA:default")
        self.fig, self.ax = plt.subplots()
        self.sys = cora.dynamics.LinearSys(cora.Tensor([[-0.1, 1.0], [-1.0, -0.1]]))
        self.X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))

    def tearDown(self):
        cora.plotting.use_cora_colors("CORA:default")
        plt.close(self.fig)

    def test_a_simulation_is_one_line_per_trajectory_and_nothing_else(self):
        x = self.sys.simulate(self.X0.rand_point(4, rng=cora.Rng(1)), time_step=0.1, t_final=2.0)
        cora.plotting.plot(x, ax=self.ax)
        self.assertEqual(len(self.ax.lines), 4)
        self.assertEqual(self.ax.lines[0].get_marker(), "None")

    def test_sets_take_the_colors_of_cora_in_turn(self):
        for _ in range(3):
            cora.plotting.plot(self.X0, ax=self.ax)
        colors = [face(c) for c in paths(self.ax)]
        self.assertEqual(colors, [cora.plotting.cora_color(f"CORA:{n}") for n in ("blue", "red", "yellow")])

    def test_a_set_is_filled_and_an_axes_has_its_own_order(self):
        # plotting into another axes
        cora.plotting.plot(self.X0, ax=self.ax)
        other = self.fig.add_subplot(2, 1, 2)
        cora.plotting.plot(self.X0, ax=other)
        self.assertEqual(face(paths(other)[0]), cora.plotting.cora_color("CORA:blue"))
        self.assertGreater(paths(self.ax)[0].get_facecolor()[3], 0.0)

    def test_a_filled_set_is_translucent_and_its_outline_is_not(self):
        cora.plotting.plot(self.X0, ax=self.ax)
        cora.plotting.plot(self.X0, ax=self.ax, face_alpha=0.5)
        first, second = paths(self.ax)
        self.assertAlmostEqual(float(first.get_facecolor()[3]), 0.2)
        self.assertAlmostEqual(float(second.get_facecolor()[3]), 0.5)
        self.assertEqual(float(first.get_edgecolor()[3]), 1.0)

    def test_a_box_keeps_all_four_corners(self):
        # a closed matplotlib Path ignores its last vertex, so the first must be repeated there
        cora.sets.Interval([1, 2], [3, 4]).plot(ax=self.ax)
        patch = next(p for p in self.ax.patches if isinstance(p, PathPatch))
        drawn = patch.get_path().to_polygons(closed_only=False)
        corners = {tuple(v) for polygon in drawn for v in polygon.round(9)}
        self.assertEqual(corners, {(1, 2), (3, 2), (3, 4), (1, 4)})

    def test_corners_are_sharp(self):
        cora.plotting.plot(self.X0, ax=self.ax)
        self.assertEqual(paths(self.ax)[0].get_joinstyle(), "miter")

    def test_the_dynamics_scheme_gives_initial_sets_and_blue_reachable_sets(self):
        cora.plotting.use_cora_colors("CORA:contDynamics")
        cora.plotting.plot(self.X0, ax=self.ax)
        cora.plotting.plot(self.sys.reach(self.X0, time_step=0.1, t_final=1.0), ax=self.ax)
        initial, reach = paths(self.ax)
        # the colors of the sets
        self.assertEqual(face(initial), cora.plotting.cora_color("CORA:initialSet"))
        self.assertEqual(tuple(initial.get_edgecolor()[:3]), cora.plotting.cora_color("CORA:simulations"))
        self.assertEqual(face(reach), cora.plotting.cora_color("CORA:reachSet"))
        self.assertGreater(reach.get_zorder(), 0)
        self.assertLess(reach.get_zorder(), initial.get_zorder())

    def test_a_set_is_open_without_a_fill(self):
        cora.plotting.plot(self.X0, ax=self.ax, facecolor="none")
        cora.plotting.plot(self.X0, ax=self.ax, filled=False)
        for patch in paths(self.ax):
            self.assertFalse(patch.get_fill())

    def test_a_color_is_a_cora_identifier_an_rgb_triple_or_a_matplotlib_color(self):
        cora.plotting.plot(self.X0, ax=self.ax, color="CORA:green")
        cora.plotting.plot(self.X0, ax=self.ax, color=(0.1, 0.2, 0.3))
        cora.plotting.plot(self.X0, ax=self.ax, color="red")
        self.assertEqual(face(paths(self.ax)[0]), cora.plotting.cora_color("CORA:green"))
        self.assertEqual(face(paths(self.ax)[1]), (0.1, 0.2, 0.3))
        self.assertEqual(face(paths(self.ax)[2]), (1.0, 0.0, 0.0))

    def test_other_keywords_go_to_matplotlib(self):
        cora.plotting.plot(self.X0, ax=self.ax, alpha=0.5)
        self.assertEqual(paths(self.ax)[0].get_alpha(), 0.5)
        # an unknown property is refused
        with self.assertRaises(AttributeError):
            cora.plotting.plot(self.X0, ax=self.ax, no_such_property=1)

    def test_a_label_reaches_the_legend(self):
        cora.plotting.plot(self.X0, ax=self.ax, label="Initial set")
        self.assertEqual(self.ax.get_legend_handles_labels()[1], ["Initial set"])

    def test_a_reachable_set_is_one_region(self):
        cora.plotting.plot(self.sys.reach(self.X0, time_step=0.1, t_final=1.0), ax=self.ax)
        # the sets are united in the core: one outline, drawn as one path
        self.assertEqual(len(paths(self.ax)), 1)

    def test_time_points_and_step_are_options_of_the_core(self):
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        cora.plotting.plot(R, ax=self.ax, time_points=True, step=2)
        reach, points = paths(self.ax)
        self.assertFalse(points.get_fill())
        # every second set: fewer corners than with every set
        every = len(points.get_path().vertices)
        cora.plotting.plot(R, ax=self.ax, time_points=True, step=1)
        self.assertGreater(len(paths(self.ax)[3].get_path().vertices), every)

    def test_the_edge_overlay_lies_above_later_plots_and_has_no_legend_entry(self):
        from matplotlib.collections import LineCollection
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        # the specification first, then a reachable set and an initial set after it
        cora.plotting.plot(wall([1.0, 0.0], 1.2), ax=self.ax, label="unsafe", edge_overlay=True)
        cora.plotting.plot(R, ax=self.ax, label="reachable set", edge_overlay=True)
        cora.plotting.plot(self.X0, ax=self.ax, label="initial set", face_alpha=1.0)
        (region,) = regions(self.ax)
        # the region is as without the option: its edge solid and at the bottom
        self.assertEqual(region.edge.get_zorder(), 0)
        self.assertEqual(region.edge.get_linestyle()[0][1], None)
        # the dashed copies: the edge of the region, and the outline of the reachable set
        overlays = [c for c in self.ax.collections
                    if isinstance(c, LineCollection) and c.get_zorder() == 5]
        self.assertEqual(len(overlays), 1)
        self.assertIsNotNone(overlays[0].get_linestyle()[0][1])
        dashed_patches = [p for p in self.ax.patches if p.get_zorder() == 5]
        self.assertEqual(len(dashed_patches), 1)
        # above every other artist that was drawn (the frame is above: spines have 10)
        others = [a.get_zorder() for a in self.ax.get_children()
                  if a not in overlays + dashed_patches and a.get_zorder() < 10
                  and not isinstance(a, matplotlib.legend.Legend)]
        self.assertTrue(all(z < 5 for z in others))
        # the dashed edge lies on its row, and follows the limits of the axes
        self.ax.set_xlim(-3, 3)
        (segment,) = [np.asarray(x) for x in overlays[0].get_segments()]
        self.assertAlmostEqual(segment[0, 0], 1.2)
        # one legend entry per labelled layer: the overlays have none
        self.ax.legend()
        self.assertEqual(sorted(t.get_text() for t in self.ax.get_legend().get_texts()),
                         ["initial set", "reachable set", "unsafe"])

    def test_the_overlay_of_a_specification_has_its_edge_color(self):
        from matplotlib.collections import LineCollection
        # an unbounded unsafe and a bounded safe specification
        bounded = cora.specification.Specification.safe_set(cora.sets.Polytope(
            cora.Tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
            cora.Tensor([1.0, 1.0, 1.0, 1.0])))
        for spec, name in ((wall([1.0, 0.0], 0.5), "unsafe"), (bounded, "safe")):
            # plot(spec, edge_overlay=True) and nothing else
            fig, ax = plt.subplots()
            cora.plotting.plot(spec, ax=ax, edge_overlay=True)
            (overlay,) = [c for c in ax.collections
                          if isinstance(c, LineCollection) and c.get_zorder() == 5]
            (region,) = regions(ax)
            # the overlay and the edge of the region have the full color and one width
            full = cora.plotting.cora_color(f"CORA:{name}")
            self.assertEqual(tuple(overlay.get_edgecolor()[0][:3]), tuple(full))
            self.assertEqual(tuple(region.edge.get_edgecolor()[0][:3]), tuple(full))
            self.assertEqual(overlay.get_linewidth(), region.edge.get_linewidth())
            plt.close(fig)

    def test_the_edge_overlay_is_off_by_default(self):
        cora.plotting.plot(wall([1.0, 0.0], 1.2), ax=self.ax)
        cora.plotting.plot(self.X0, ax=self.ax)
        self.assertEqual([c.get_zorder() for c in self.ax.collections], [0])
        self.assertEqual(len(self.ax.patches), 2)

    def test_a_specification_is_a_region_up_to_the_limits(self):
        cora.plotting.plot(self.X0, ax=self.ax)
        limits = (self.ax.get_xlim(), self.ax.get_ylim())
        cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax)
        self.assertEqual(len(regions(self.ax)), 1)
        self.assertEqual((self.ax.get_xlim(), self.ax.get_ylim()), limits)

    def test_a_band_shows_the_side_of_a_region_only(self):
        """The face within a twentieth of the axes from the edge, also after the limits change."""
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-1.0, 1.0)
        cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax, band_width=0.05)
        for width in (4.0, 10.0):
            self.ax.set_xlim(2.0 - width, 2.0)
            # the pixels, as the hole of the face is a matter of how it is filled
            canvas = self.ax.figure.canvas
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba())
            for x, filled in ((1.0 - 0.04 * width, True), (1.0 - 0.06 * width, False)):
                column, row = self.ax.transData.transform((x, 0.0))
                color = tuple(pixels[int(len(pixels) - row), int(column), :3])
                self.assertEqual(color != (255, 255, 255), filled, (width, x))
        with self.assertRaises(cora.errors.WrongValue):
            cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax, band_width=0)

    # the pixels show what is filled, holes included
    def filled_at(self, ax, x, y):
        """Whether the pixel of the point of the axes is not white."""
        canvas = ax.figure.canvas
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba())
        column, row = ax.transData.transform((x, y))
        return tuple(pixels[int(len(pixels) - row), int(column), :3]) != (255, 255, 255)

    # unbounded sets, bands of bounded sets, and the inset
    def test_an_unbounded_set_is_drawn_and_sets_the_limits_of_its_own_axes(self):
        cora.plotting.plot(cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([5.0])), ax=self.ax)
        self.assertTrue(self.ax.get_xlim()[0] < 5 < self.ax.get_xlim()[1])
        self.assertTrue(self.filled_at(self.ax, 4.0, 0.0))
        # the set ends at 5
        self.assertFalse(self.filled_at(self.ax, 6.0, 0.0))
        # data drawn later scale the axes, as without the unbounded set
        cora.plotting.plot(cora.sets.Zonotope([0.0, 0.0], np.eye(2)), ax=self.ax)
        self.assertLess(self.ax.get_xlim()[1], 2)

    def test_a_bounded_set_has_a_band_that_follows_the_limits(self):
        cora.plotting.plot(cora.sets.Zonotope([0.0, 0.0], np.eye(2)), ax=self.ax, band_width=0.1)
        # a band of 0.4 in axes of width 4, of 1.2 in axes of width 12
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-2.0, 2.0)
        self.assertTrue(self.filled_at(self.ax, 0.8, 0.3))
        self.assertFalse(self.filled_at(self.ax, 0.3, 0.3))
        self.ax.set_xlim(-6.0, 6.0)
        self.ax.set_ylim(-6.0, 6.0)
        self.assertTrue(self.filled_at(self.ax, 0.3, 0.3))

    def test_a_reachable_set_has_a_band_of_each_set_without_unify(self):
        sets = [cora.sets.Zonotope([c, 0.0], np.eye(2)) for c in (0.0, 1.0)]
        union = [cora.sets.Zonotope([c, c], np.eye(2)) for c in (0.0, 1.0)]
        with self.assertRaises(cora.errors.WrongValue):
            cora.plotting.plot(cora.sets.Polytope(np.array([[1.0, 0.0]]), np.array([1.0])),
                               ax=self.ax, band_width=-1)
        # each set is drawn with its own band
        for Z in sets + union:
            cora.plotting.plot(Z, ax=self.ax, band_width=0.05)
        self.assertEqual(len(self.ax.containers), 4)

    def test_a_ring_has_a_band_along_both_borders(self):
        x, y = cora.tensor.Expr.var(0), cora.tensor.Expr.var(1)
        r = x ** 2 + y ** 2
        cora.plotting.plot(cora.sets.LevelSet((r - 1.0) * (r - 4.0), 2, "<="), ax=self.ax,
                           band_width=0.05)
        self.ax.set_xlim(-3.0, 3.0)
        self.ax.set_ylim(-3.0, 3.0)
        for radius, filled in ((1.15, True), (1.5, False), (1.85, True), (2.2, False)):
            self.assertEqual(self.filled_at(self.ax, radius, 0.05), filled, radius)

    def test_the_inset_shows_the_band_of_the_axes_or_its_own(self):
        cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax, band_width=0.1)
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-2.0, 2.0)
        # x = 0.65 is in the band of the axes (from 0.6), not in that of the inset (from 0.93)
        for scale, filled in ((True, True), (False, False)):
            inset = cora.plotting.zoom((0.5, 1.2), (-0.5, 0.5), ax=self.ax, scale_bands=scale,
                                       at="upper left")
            self.assertEqual(self.filled_at(inset, 0.65, 0.0), filled)
        inset = cora.plotting.zoom((0.0, 1.2), (-0.5, 0.5), ax=self.ax, at="upper left")
        self.assertFalse(self.filled_at(inset, 0.3, 0.0))
        self.ax.set_xlim(-6.0, 2.0)
        self.assertTrue(self.filled_at(inset, 0.3, 0.0))

    def test_a_region_has_its_edge_on_the_row_only_and_follows_the_limits(self):
        cora.plotting.plot(self.X0, ax=self.ax)
        region = cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax)
        # the face has no edge, the edge is the line x = 1 across the axes, not the box around
        self.assertEqual(region.face.get_edgecolor()[3], 0.0)
        (line,) = segments(region)
        self.assertEqual(line[:, 0].tolist(), [1.0, 1.0])
        self.assertEqual(sorted(line[:, 1]), sorted(self.ax.get_ylim()))
        # the limits change: the region is cut to the new ones
        self.ax.set_xlim(-4.0, 4.0)
        self.ax.set_ylim(-2.0, 3.0)
        (line,) = segments(region)
        self.assertEqual(sorted(line[:, 1]), [-2.0, 3.0])
        self.assertEqual(region.face.get_path().vertices[:, 0].min(), -4.0)
        self.assertEqual(region.face.get_path().vertices[:, 0].max(), 1.0)
        # the limits did not move for the region
        self.assertEqual(self.ax.get_xlim(), (-4.0, 4.0))

    def test_a_region_is_one_object_that_changes_in_one_place(self):
        region = cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax, label="wall")
        self.assertEqual(region.get_label(), "wall")
        region.set_color("tab:green")
        self.assertEqual(tuple(region.face.get_facecolor()[:3]), matplotlib.colors.to_rgb("tab:green"))
        self.assertEqual(tuple(region.edge.get_edgecolor()[0][:3]), matplotlib.colors.to_rgb("tab:green"))
        region.set_edgecolor("black")
        region.set_facecolor("yellow")
        self.assertEqual(tuple(region.edge.get_edgecolor()[0][:3]), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(region.face.get_facecolor()[:3]), matplotlib.colors.to_rgb("yellow"))
        # the opacity and the legend entry
        region.set_alpha(0.5)
        self.assertEqual(region.face.get_alpha(), 0.5)
        self.assertEqual(region.edge.get_alpha(), 0.5)
        region.set_label("fence")
        self.assertEqual(region.get_label(), "fence")
        region.set(zorder=7, label="again")
        self.assertEqual((region.face.get_zorder(), region.edge.get_zorder()), (7, 7))
        self.assertEqual(region.get_label(), "again")
        # a property that no artist has is left out; removing takes everything off the axes
        region.set(no_such_property=1)
        region.remove()
        self.assertEqual(regions(self.ax), [])
        self.assertEqual(list(self.ax.patches) + list(self.ax.collections), [])
        # a removed region does not follow the limits any more
        self.ax.set_xlim(-1.0, 1.0)

    # one box with the face's colors and the edge's
    def test_a_region_is_one_entry_of_the_legend(self):
        cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax, label="wall")
        legend = self.ax.legend()
        self.assertEqual([t.get_text() for t in legend.get_texts()], ["wall"])
        (box,) = legend.legend_handles
        self.assertEqual(tuple(box.get_facecolor()[:3]), cora.plotting.cora_color("CORA:unsafeLight"))
        self.assertEqual(tuple(box.get_edgecolor()[:3]), cora.plotting.cora_color("CORA:unsafe"))
        self.fig.canvas.draw()

    def test_the_frame_and_ticks_lie_above_the_regions_which_stay_clipped(self):
        cora.plotting.plot(self.X0, ax=self.ax)
        region = cora.plotting.plot(wall([1.0, 0.0], 1.0), ax=self.ax)
        # spines, ticks above everything drawn; the region below them, clipped to the axes
        artists = [a for a in self.ax.get_children() if hasattr(a, "get_zorder")]
        drawn = [a.get_zorder() for a in artists
                 if a not in list(self.ax.spines.values()) + [self.ax.xaxis, self.ax.yaxis]]
        frame = [s.get_zorder() for s in self.ax.spines.values()] + [
            self.ax.xaxis.get_zorder(), self.ax.yaxis.get_zorder()]
        self.assertGreater(min(frame), max(drawn))
        self.assertTrue(region.face.get_clip_on() and region.edge.get_clip_on())
        self.assertLess(region.face.get_zorder(), min(s.get_zorder() for s in self.ax.spines.values()))

    def test_the_style_of_a_specification_follows_its_row(self):
        P = cora.sets.Polytope
        T = cora.Tensor
        square = P(T([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), T([1.0, 1.0, 1.0, 1.0]))
        half = P(T([[1.0, 0.0]]), T([1.0]))
        spec = cora.specification.Specification
        color = cora.plotting.cora_color

        def colors(specification, **style):
            fig, ax = plt.subplots()
            region = cora.plotting.plot(specification, ax=ax, **style)
            plt.close(fig)
            return (tuple(region.edge.get_edgecolor()[0][:3]), tuple(region.face.get_facecolor()[:3]))

        # the four rows of the table, and the invariant
        self.assertEqual(colors(spec.unsafe_set(half)), (color("CORA:unsafe"), color("CORA:unsafeLight")))
        self.assertEqual(colors(spec.unsafe_set(square)), (color("CORA:unsafe"), color("CORA:unsafe")))
        self.assertEqual(colors(spec.safe_set(half)), (color("CORA:safe"), color("CORA:safeLight")))
        self.assertEqual(colors(spec.safe_set(square)), (color("CORA:safe"), color("CORA:safe")))
        self.assertEqual(colors(spec.invariant(half)), (color("CORA:safe"), color("CORA:safeLight")))
        # the options of the user win
        blue = color("CORA:blue")
        self.assertEqual(colors(spec.unsafe_set(half), color="CORA:blue"), (blue, blue))
        self.assertEqual(colors(spec.unsafe_set(half), edge_color="CORA:red", face_color="CORA:blue"),
                         (color("CORA:red"), blue))

    def test_a_wedge_is_an_intersection_with_one_edge_through_the_apex(self):
        P = cora.sets.Polytope
        T = cora.Tensor
        # the rows x + y <= 1 and x - y <= 1, in the box -2..2
        rows = P(T([[1.0, 1.0], [1.0, -1.0]]), T([1.0, 1.0]))
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-2.0, 2.0)
        for spec in (cora.specification.Specification.unsafe_set(rows),
                     cora.specification.Specification.safe_set(rows)):
            region = cora.plotting.plot(spec, ax=self.ax)
            x, y = region.face.get_path().vertices[:-1].T
            # the wedge x <= 1 - |y| has the area 8 in the box
            self.assertAlmostEqual(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))), 8.0)
            (edge,) = segments(region)
            self.assertEqual(len(edge), 3)

    def test_a_bounded_set_has_a_closed_edge(self):
        P = cora.sets.Polytope
        T = cora.Tensor
        square = P(T([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), T([1.0, 1.0, 1.0, 1.0]))
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-2.0, 2.0)
        safe = cora.plotting.plot(cora.specification.Specification.safe_set(square), ax=self.ax)
        # the edge is one closed loop around the square
        (loop,) = segments(safe)
        self.assertEqual(loop[0].tolist(), loop[-1].tolist())
        self.assertEqual(len(loop), 5)

    def test_another_set_is_drawn_as_itself_in_the_style(self):
        # a zonotope as an unsafe set: its own plot, opaque red, no region
        cora.plotting.plot(cora.specification.Specification.unsafe_set(self.X0), ax=self.ax)
        (patch,) = paths(self.ax)
        self.assertEqual(face(patch), cora.plotting.cora_color("CORA:unsafe"))
        self.assertEqual(patch.get_facecolor()[3], 1.0)
        self.assertEqual(regions(self.ax), [])

    def test_something_unknown_is_described(self):
        with self.assertRaises(TypeError) as caught:
            cora.plotting.plot("not a set", ax=self.ax)
        self.assertIn("does not know how to draw", str(caught.exception))

    def test_a_wrong_option_of_the_core_is_described(self):
        with self.assertRaises(ValueError) as caught:
            cora.plotting.plot(self.X0, ax=self.ax, step=0, time_points=True) if False else \
                cora.plotting.plot(self.sys.reach(self.X0, time_step=0.1, t_final=0.5), ax=self.ax, step=0)
        self.assertIn("step must be at least 1", str(caught.exception))

    def test_zorder_and_runs_at_their_own_times(self):
        # a reachable set, a box moved below it, and a run at uneven times
        ax = self.ax
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        cora.plotting.plot_over_time(R, 0, ax=ax)
        box = cora.sets.Interval(np.array([0.0, 0.5]), np.array([1.0, 1.5]))
        patch = cora.plotting.plot(box, ax=ax, zorder=0)
        run = cora.dynamics.Trajectory(x=np.array([[1.0], [2.0], [3.0]]), t=[0.0, 0.1, 1.0])
        cora.plotting.plot_over_time(run, 0, ax=ax)
        layers = ax._cora_figure.layers()
        # the box goes under the reachable set, in matplotlib and in the core
        self.assertEqual([layer["zorder"] for layer in layers], [1, 0, 4])
        self.assertEqual(patch.get_zorder(), 0)
        # the run is drawn at its own times, not at a mean step
        np.testing.assert_allclose(layers[2]["polygons"][0][:, 0], [0.0, 0.1, 1.0])


class Dimensions(unittest.TestCase):
    """One, two and three dimensions, over time, as methods, and the options of CORA's plot."""

    def setUp(self):
        cora.plotting.use_cora_colors("CORA:default")
        self.sys = cora.dynamics.LinearSys(cora.Tensor([[-0.1, 1.0], [-1.0, -0.1]]))
        self.X0 = cora.sets.Zonotope(cora.Tensor([1.0, 0.0]), 0.1 * cora.Tensor.eye(2))
        self.Z3 = cora.sets.Zonotope(cora.Tensor([0.0, 0.0, 0.0]),
                                cora.Tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1.0]]))

    def tearDown(self):
        cora.plotting.use_cora_colors("CORA:default")
        plt.close("all")

    def test_one_dimension_is_a_bar(self):
        _, ax = plt.subplots()
        cora.plotting.plot(self.X0, dims=(1,), ax=ax)
        (patch,) = paths(ax)
        self.assertEqual(np.asarray(patch.get_path().vertices)[:2].tolist(), [[-0.1, 0.0], [0.1, 0.0]])

    def test_three_dimensions_are_the_faces_of_the_polytope(self):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        cora.plotting.plot(self.Z3, dims=(0, 1, 2), ax=ax, label="Z")
        self.assertEqual(len(ax.collections), 1)
        (layer,) = ax._cora_figure.layers()
        # a 3-D surface
        self.assertEqual((layer["kind"], len(layer["faces"])), ("surface", 6))
        self.assertEqual(ax.get_zlabel(), "x[2]")

    def test_plotting_three_dimensions_without_axes_makes_them(self):
        plt.close("all")
        cora.plotting.plot(self.Z3, dims=(0, 1, 2))
        self.assertEqual(plt.gca().name, "3d")

    def test_a_plot_over_time_has_time_on_the_x_axis(self):
        _, ax = plt.subplots()
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        cora.plotting.plot_over_time(R, 0, ax=ax)
        self.assertEqual(ax.get_xlabel(), "t")
        x = paths(ax)[0].get_path().vertices[:, 0]
        self.assertAlmostEqual(float(x.min()), 0.0)
        self.assertAlmostEqual(float(x.max()), 1.0)
        R.plot_over_time(1, ax=ax, set="tp")  # the time points as lines: a method
        self.assertEqual(len(paths(ax)), 2)

    def test_trajectories_over_time(self):
        _, ax = plt.subplots()
        x = self.sys.simulate(self.X0.rand_point(3, rng=cora.Rng(1)), time_step=0.1, t_final=1.0)
        cora.plotting.plot_over_time(x, 0, ax=ax)
        self.assertEqual(len(ax.lines), 3)
        self.assertAlmostEqual(float(ax.lines[0].get_xdata()[-1]), 1.0, places=6)

    def test_the_plot_functions_are_methods(self):
        _, ax = plt.subplots()
        self.X0.plot(ax=ax)
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        R.plot(ax=ax)
        # a specification draws its forbidden region
        wall = cora.sets.Polytope(cora.Tensor([[1.0, 0.0]]), cora.Tensor([1.0]))
        cora.specification.Specification.unsafe_set(wall).plot(ax=ax)
        self.X0.plot_rand_point(ax=ax, num_points=7)
        self.assertEqual(len(paths(ax)), 2)
        self.assertEqual(len(regions(ax)), 1)
        self.assertEqual(len(ax.lines[-1].get_xdata()), 7)

    def test_edge_and_face_colors_and_the_set_of_a_reach_plot(self):
        _, ax = plt.subplots()
        cora.plotting.plot(self.X0, ax=ax, face_color="CORA:red", edge_color="CORA:green")
        # the face color
        patch = paths(ax)[0]
        self.assertEqual(face(patch), cora.plotting.cora_color("CORA:red"))
        self.assertEqual(tuple(float(v) for v in patch.get_edgecolor()[:3]),
                         cora.plotting.cora_color("CORA:green"))
        R = self.sys.reach(self.X0, time_step=0.1, t_final=1.0)
        cora.plotting.plot(R, ax=ax, set="tp")
        with self.assertRaises(ValueError):
            cora.plotting.plot(R, ax=ax, set="xx")

    def test_a_network_input_and_output_set_are_sets(self):
        net = cora.nn.NeuralNetwork([(cora.Tensor([[1.0, -1.0], [0.5, 2.0]]), cora.Tensor([0.0, 0.0]))])
        _, ax = plt.subplots()
        cora.plotting.plot(self.X0, ax=ax)
        cora.plotting.plot(net.evaluate(self.X0), ax=ax)
        net_points = net.evaluate(self.X0.rand_point(5, rng=cora.Rng(2)))  # one row per point
        cora.plotting.plot(net_points.T, ax=ax)  # plot takes the points as columns (n, N)
        self.assertEqual(len(paths(ax)), 2)
        self.assertEqual(len(ax.lines), 1)

    def test_a_python_set_plots_in_three_dimensions_through_its_vertices(self):
        class Cube(cora.sets.ContSet):
            def _dim(self): return 3
            # a Python set in 3-D
            def _center(self): return cora.Tensor([0.0, 0.0, 0.0])
            def _interval(self): return cora.sets.Interval(cora.Tensor([-1.0] * 3), cora.Tensor([1.0] * 3))
            def _project(self, dims):
                return Cube() if list(dims) == [0, 1, 2] else self._interval().project(dims)
            def _vertices(self):
                return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        cube = Cube()
        self.assertEqual(np.asarray(cube.vertices()).shape, (8, 3))
        ax = plt.figure().add_subplot(projection="3d")
        cora.plotting.plot(cube, dims=(0, 1, 2), ax=ax)
        self.assertEqual(len(ax.collections), 1)

    def test_vertices_of_the_sets_in_space(self):
        box = cora.sets.Interval(cora.Tensor([0.0, 0.0, 0.0]), cora.Tensor([1.0, 2.0, 3.0]))
        self.assertEqual(np.asarray(box.vertices()).shape, (8, 3))
        self.assertEqual(np.asarray(self.Z3.vertices()).shape, (8, 3))
        self.assertEqual(np.asarray(self.X0.vertices()).shape[1], self.X0.dim)


class Colors(unittest.TestCase):
    # the colors of the core
    def test_cora_colors_come_from_the_core(self):
        self.assertAlmostEqual(cora.plotting.cora_color("CORA:blue")[1], 0.4470)
        self.assertEqual(cora.plotting.cora_color(2), cora.plotting.cora_color("CORA:red"))
        self.assertAlmostEqual(cora.plotting.cora_color("CORA:reachSet", num_colors=3, cidx=3)[0], 0.2706)

    def test_unknown_colors_and_schemes_are_described(self):
        with self.assertRaises(ValueError):
            cora.plotting.cora_color("CORA:nope")
        with self.assertRaises(ValueError) as caught:
            cora.plotting.use_cora_colors("CORA:rainbow")
        self.assertIn("CORA:contDynamics", str(caught.exception))


class Display(unittest.TestCase):
    def test_a_set_prints_as_text(self):
        Z = cora.sets.Zonotope(cora.Tensor([-1.0, 0.0]), 0.01 * cora.Tensor.eye(2))
        self.assertTrue(str(Z).startswith("Zonotope (dimension 2, 2 generators):"))
        self.assertEqual(repr(Z), "<Zonotope (dimension 2, 2 generators)>")
        I = cora.sets.Interval(cora.Tensor([0.0, 1.0]), cora.Tensor([2.0, 3.0]))
        self.assertIn("│ inf  [ 0.0   1.0 ]", str(I))

    def test_vertices_are_one_array(self):
        box = cora.sets.Interval(cora.Tensor([0.0, 0.0]), cora.Tensor([2.0, 1.0]))
        # the corners, one per row
        self.assertEqual(np.asarray(box.vertices()).shape, (4, 2))


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def face(patch):
    """The RGB of the fill of a patch."""
    return tuple(float(v) for v in patch.get_facecolor()[:3])


def paths(ax):
    """The patches CORA drew for sets: one compound path per layer (the faces of regions are not)."""
    faces = [id(r.face) for r in regions(ax)]
    return [p for p in ax.patches if isinstance(p, PathPatch) and id(p) not in faces]


def regions(ax):
    """The containers of specifications: the face and the edge of each."""
    return [c for c in ax.containers if hasattr(c, "face")]


def segments(region):
    """The pieces of the edge of a region, as arrays."""
    return [np.asarray(s) for s in region.edge.get_segments()]


def wall(a, b):
    """The unsafe set a'x <= b of a row."""
    return cora.specification.Specification.unsafe_set(
        cora.sets.Polytope(cora.Tensor([a]), cora.Tensor([b])))


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
