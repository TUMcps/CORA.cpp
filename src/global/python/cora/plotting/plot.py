"""plot - draws sets, reachable sets, trajectories, points and specifications with matplotlib

This is a thin wrapper: what is drawn, in which color and on top of what is decided by the C++
library (cora/global/plot/plot.h), the same for every language. It puts everything into a C++ Figure
and draws the layers it comes back with; the figure keeps them, so `cora.plotting.subplots` can
write them as TikZ. `dims` picks the one to three dimensions to show; the options of the core are
`label`, `color`, `face_color` and `edge_color` ("none" leaves a set open), `face_alpha`,
`line_width`, `unify`, `filled`, `edge_overlay` (a dashed copy of the edge of each set, as a layer
above all others without a legend entry), `set`, `time_points`, `step`, `num_colors`, `cidx`,
`zorder` (the place in the stack, for TikZ and SVG too) and `band_width` (a filled set in two
dimensions, bounded or not, is filled only this far inwards from its edge, as a fraction of the
axes, as in `plot(spec, band_width=0.05)`; default: all of it; a set that is not convex is refused,
also the union of a reachable set, whose sets `unify=False` draws each with its own band; one and
three dimensions, points and lines have no band); any other keyword (`alpha`, ...) goes to
matplotlib. Colors are CORA identifiers ("CORA:red"), RGB triples or matplotlib colors. Sets must
hold one set, not a batch. matplotlib is imported when something is drawn. Methods too:
`Z.plot(dims)`, `R.plot(dims)`, `R.plot_over_time(dim)`.

Syntax:
          plot(obj)
          plot(obj, dims)
          plot(obj, dims, ax, label, **style)
          plot_over_time(obj)
          plot_over_time(obj, dim)
          plot_over_time(obj, dim, ax, label, **style)
          plot_rand_point(obj)
          plot_rand_point(obj, dims, num_points, rng, ax, label, **style)
          zoom(x, y)
          zoom(x, y, at, size, box, tick_labels, ax)
          zoom(x, y, at, size, box, tick_labels, ax, xticks, yticks)

Inputs:
          obj - what is drawn, by its type: a ReachSet of LinearSys/NonlinearSys.reach, a Zonotope
            or an Interval (filled, in the next default color), a Trajectory from simulate, points
            from rand_point (N, n), or a Specification (the set, a polytope as a region; red
            for an unsafe set and green for a safe set; another set as itself); plot_rand_point
            takes a set
          dims - the one, two or three dimensions to show (default (0, 1)); three need axes of
            projection="3d"
          dim - the dimension to show over time (default 0)
          num_points - the number of random points (default 100)
          rng - the generator of the random points (optional; default: a fresh Rng(kSeed))
          ax - the matplotlib axes (default: the current ones)
          label - the legend entry
          x - the limits (lower, upper) of the zoomed region on the x axis
          y - the limits (lower, upper) of the zoomed region on the y axis
          at - where the inset stands: "best" (default, where it covers the least data),
            "upper left", "upper right", "lower left" or "lower right"
          size - the width and height of the inset in fractions of the axes (default (0.35, 0.3))
          box - the inset as (x0, y0, x1, y1) in fractions of the axes, replacing at and size
          tick_labels - whether the ticks of the inset carry numbers (default False)
          xticks, yticks - the positions of the inset's ticks (default: chosen from its limits)
          scale_bands - whether a band in the inset covers the data range of the axes (default True)
          style - the options of the core (color, face_color, edge_color, face_alpha, line_width,
            unify, filled, edge_overlay, set, time_points, step, num_colors, cidx, zorder,
            band_width) and further keywords for matplotlib

Outputs:
          inset - the matplotlib axes of the zoomed inset (zoom); the layers drawn so far and later
            appear in it, and the TikZ and SVG exports draw it too
          artist - what was drawn: one matplotlib artist, or a list of them; a region (the polytope
            of a Specification) is one container with the face and the edge, which has set_color,
            set_edgecolor, set_facecolor, set_alpha, set_label and remove, and is redrawn when the
            limits of the axes change
"""

# Authors:       Claude Sonnet 5.5
# Written:       01-October-2026
# Last update:   11-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .._cora import (
    ContSet,
    Figure,
    Partition,
    ProbZonotope,
    ReachSet,
    Specification,
    Taylm,
    Trajectory,
)
from .._cora import plot_transitions as _plot_transitions


def core_figure(ax):
    """The core figure of the axes: it holds every layer drawn on them, with the choices of the
    core, one per axes so that the sets take one color after another."""
    if getattr(ax, "_cora_figure", None) is None:
        ax._cora_figure = Figure()
        ax._cora_drawn = 0
        if getattr(ax, "name", "") == "3d":
            ax.view_init(elev=ax._cora_figure.elevation, azim=ax._cora_figure.azimuth - 90)
        else:
            # the frame, the ticks and their labels lie above everything drawn (regions reach it)
            for spine in ax.spines.values():
                spine.set_zorder(10)
            ax.xaxis.set_zorder(10)
            ax.yaxis.set_zorder(10)
    return ax._cora_figure


def _show(ax, figure, style):
    """Draws the layers the core added since the last call; returns what was drawn."""
    layers = figure.layers()
    new = layers[ax._cora_drawn:]
    artists = [_draw(ax, layer, style) for layer in new]
    ax._cora_styles = getattr(ax, "_cora_styles", []) + [style] * len(new)
    ax._cora_drawn = len(layers)
    _frame_unbounded(ax, figure, layers)
    _fill_inset(ax, figure)
    for name in ("x", "y", "z"):
        text, setter = getattr(figure, name + "label"), getattr(ax, f"set_{name}label", None)
        if text and setter and not getattr(ax, f"get_{name}label")():
            setter(text)
    if figure.equal_axes:
        ax.set_aspect("equal", adjustable="box")
    ax.autoscale_view()
    return artists[0] if len(artists) == 1 else artists


def _frame_unbounded(ax, figure, layers):
    """The limits of axes that hold nothing but unbounded sets: those of the core, and the axes go
    on scaling themselves to the data drawn later."""
    if (not any(layer["anchored"] for layer in layers) or not ax.get_autoscalex_on()
            or not ax.get_autoscaley_on() or ax.dataLim.width >= 0
            or any(layer["polygons"] or layer["faces"] for layer in layers)):
        return
    x0, x1, y0, y1 = figure.limits()[:4]
    ax.set_xlim(x0, x1, auto=True)
    ax.set_ylim(y0, y1, auto=True)


def zoom(x, y, at="best", size=(0.35, 0.3), box=None, tick_labels=False, ax=None, xticks=None,
         yticks=None, scale_bands=True):
    """Adds a zoomed inset of the region `x` times `y` to the axes: the layers drawn within those
    limits, the region marked by a rectangle and joined to the inset by two lines (matplotlib's
    `inset_axes` and `indicate_inset_zoom`); it stands at `at` ("best", "upper left", "upper right",
    "lower left", "lower right") with `size` as fractions of the axes, or at `box` (x0, y0, x1, y1);
    `xticks` and `yticks` place its ticks. With `scale_bands` a band (band_width) covers the same
    data range in the inset as in the axes, else the same fraction of the inset. The axes keep the
    inset for the TikZ and SVG export.
    Returns the inset axes."""
    ax = _axes(ax, False)
    figure = core_figure(ax)
    figure.zoom(tuple(x), tuple(y), at, tuple(size), None if box is None else tuple(box),
                tick_labels, None if xticks is None else [float(t) for t in xticks],
                None if yticks is None else [float(t) for t in yticks], scale_bands)
    _make_inset(ax, figure)
    return ax._cora_inset


def _make_inset(ax, figure):
    """The inset axes of the core's zoom: placed by the core in the axes as they are now, with the
    layers drawn so far, and the rectangle and lines that mark the region."""
    if getattr(ax, "_cora_inset", None) is not None:
        ax._cora_indicator.remove()
        ax._cora_inset.remove()
    ax.autoscale_view()
    x0, x1, y0, y1 = figure.zoom_limits
    xl, yl = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    _, (a0, b0, a1, b1), _ = figure.zoom_layout(xl[0], xl[1], yl[0], yl[1])
    inset = ax.inset_axes([a0, b0, a1 - a0, b1 - b0], xlim=(x0, x1), ylim=(y0, y1))
    inset.set_autoscale_on(False)
    inset.tick_params(labelbottom=figure.zoom_tick_labels, labelleft=figure.zoom_tick_labels,
                      labelsize=6)
    xticks, yticks = figure.zoom_ticks
    if xticks is not None:
        inset.set_xticks(xticks)
    if yticks is not None:
        inset.set_yticks(yticks)
    for spine in inset.spines.values():
        spine.set_zorder(10)
    ax._cora_inset, ax._cora_inset_drawn = inset, 0
    ax._cora_indicator = ax.indicate_inset_zoom(inset, edgecolor="black", alpha=1, linewidth=0.75)
    _fill_inset(ax, figure)


def _fill_inset(ax, figure):
    """Draws the layers that the inset of the axes does not show yet, without legend entries."""
    inset = getattr(ax, "_cora_inset", None)
    if inset is None:
        return
    layers = figure.layers()
    for layer, style in zip(layers[ax._cora_inset_drawn:], ax._cora_styles[ax._cora_inset_drawn:],
                            strict=True):
        band_of = ax if figure.zoom_scale_bands else None
        _draw(inset, {**layer, "label": "", "band_of": band_of}, style)
    ax._cora_inset_drawn = len(layers)


def plot(obj, dims=(0, 1), ax=None, label=None, **style):
    """Draws a ReachSet, a Zonotope, an Interval, a Trajectory, points `(N, n)`, or a
    Specification, by what it is, on one, two or (for sets, with the keyword `ax` on axes of
    projection="3d") three dimensions `dims`; returns what it drew."""
    ax = _axes(ax, len(dims) == 3)
    options = _core_options(label, style)
    data = _data(obj)
    # the cells of a partition are picked by the core, not by matplotlib
    if isinstance(obj, Partition) and "cells" in style:
        options["cells"] = style.pop("cells")
    figure = core_figure(ax)
    figure.plot(data, [int(d) for d in dims], **options)
    return _show(ax, figure, style)


def plot_density(obj, dims=(0, 1), m=2.5, ax=None, label=None, **style):
    """Shades the largest density of the reachable laws of a LinProbSys over two dimensions, within
    their `m`-sigma sets: the darker, the likelier."""
    ax = _axes(ax, False)
    options = _core_options(label, style)
    figure = core_figure(ax)
    figure.plot_density(obj, [int(d) for d in dims], float(m), **options)
    return _show(ax, figure, style)


def plot_probability(obj, p, dims=(0, 1), ax=None, label=None, **style):
    """Shades the cells of a MarkovChain by their probability `p`, of the states or of the pairs of
    state and input, over two dimensions: the darker, the likelier."""
    ax = _axes(ax, False)
    options = _core_options(label, style)
    figure = core_figure(ax)
    figure.plot_probability(obj, p, [int(d) for d in dims], **options)
    return _show(ax, figure, style)


def plot_transitions(chain, input, cell, runs=(), R=()):
    """What a MarkovChain says of one cell, a grid of three axes with `tikz` and `save_tikz`: the
    cell, its runs and reachable sets, then the probabilities at the end of a step and over it."""
    return _plot_transitions(chain, input, cell, list(runs), list(R))


def plot_over_time(obj, dim=0, ax=None, label=None, **style):
    """Draws dimension `dim` of a ReachSet (rectangles over its time intervals) or of a Trajectory,
    over time."""
    ax = _axes(ax, False)
    options = _core_options(label, style)
    figure = core_figure(ax)
    figure.plot_over_time(_data(obj), int(dim), **options)
    return _show(ax, figure, style)


def plot_rand_point(obj, dims=(0, 1), num_points=100, rng=None, ax=None, label=None, **style):
    """Draws `num_points` random points of the set as dots, e.g. over the input set of a network
    and the points it maps them to."""
    ax = _axes(ax, False)
    options = _core_options(label, style)
    figure = core_figure(ax)
    figure.plot_rand_point(obj, [int(d) for d in dims], int(num_points), rng, **options)
    return _show(ax, figure, style)


def plot_halfspaces(obj, dims=(0, 1), ax=None, label=None, **style):
    """Draws every inequality of a Polytope as its own faint region."""
    ax = _axes(ax, False)
    figure = core_figure(ax)
    figure.plot_halfspaces(obj, [int(d) for d in dims], **_core_options(label, style))
    return _show(ax, figure, style)


def plot_zono(obj, dims=(0, 1), ax=None, label=None, **style):
    """Draws a ConZonotope and, unfilled, the zonotope without its constraints."""
    ax = _axes(ax, False)
    figure = core_figure(ax)
    figure.plot_zono(obj, [int(d) for d in dims], **_core_options(label, style))
    return _show(ax, figure, style)


def plot_splits(obj, splits, dims=(0, 1), ax=None, label=None, **style):
    """Draws a PolyZonotope, ConPolyZono or ConZonotope as the zonotopes of its pieces after
    `splits` halvings, in two or three dimensions."""
    ax = _axes(ax, len(dims) == 3)
    figure = core_figure(ax)
    figure.plot_splits(obj, int(splits), [int(d) for d in dims], **_core_options(label, style))
    return _show(ax, figure, style)


def plot_single_gen(obj, type="solid", m=None, ax=None, label=None, **style):
    """Draws the density of a ProbZonotope along its longest probabilistic generator: a line for
    one dimension, else in space (`ax` of projection="3d"), with a curtain below it ("solid")."""
    ax = _axes(ax, obj.dim > 1)
    figure = core_figure(ax)
    figure.plot_single_gen(obj, type, m, **_core_options(label, style))
    return _show(ax, figure, style)


# The plot functions are methods of the classes they draw: Z.plot(), R.plot_over_time(0).
def _method(function):
    def method(self, *args, **kwargs):
        return function(self, *args, **kwargs)
    method.__doc__ = function.__doc__
    method.__name__ = function.__name__
    return method


_CORE_OPTIONS = ("face_alpha", "line_width", "unify", "filled", "edge_overlay", "set",
                 "time_points", "step", "num_colors", "cidx", "zorder", "band_width")

_ALIASES = {"facecolor": "face_color", "edgecolor": "edge_color"}


def _axes(ax, three_d):
    """The axes to draw on: `ax`, else the current ones (new, with a 3-D projection, on a figure
    that has none)."""
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt
    if three_d and not plt.get_fignums():
        return plt.figure().add_subplot(projection="3d")
    if three_d and not plt.gcf().axes:
        return plt.gcf().add_subplot(projection="3d")
    return plt.gca()


def _rgb(color):
    """A color for the core: a CORA identifier stays, anything matplotlib knows becomes RGB."""
    if isinstance(color, str) and color.startswith("CORA:"):
        return color
    from matplotlib.colors import to_rgb
    return tuple(to_rgb(color))


def _core_options(label, style):
    """The options of the core taken out of `style`, which keeps the matplotlib ones."""
    options = {}
    if label:
        options["label"] = label
    for alias, name in _ALIASES.items():
        if alias in style:
            style[name] = style.pop(alias)
    for key in ("color", "face_color", "edge_color"):
        if key not in style:
            continue
        color = style.pop(key)
        if key == "face_color" and isinstance(color, str) and color == "none":
            options["filled"] = False
        else:
            options[key] = _rgb(color)
    for key in _CORE_OPTIONS:
        if key in style:
            options[key] = style.pop(key)
    return options


def _data(obj):
    """What the core plots: a set, a reachable set, a trajectory, a specification or an array
    (torch or numpy) of points (N, n)."""
    if isinstance(obj, (ContSet, ProbZonotope, ReachSet, Trajectory, Specification, Partition)):
        return obj
    if isinstance(obj, (list, tuple)) and obj and all(isinstance(t, Taylm) for t in obj):
        return list(obj)
    try:
        import numpy as np
        array = obj if hasattr(obj, "detach") else np.asarray(obj, dtype=float)
    except (TypeError, ValueError):
        array = None
    if array is not None and getattr(array, "ndim", 0) == 2:
        return array
    raise TypeError(
        f"cora.plotting.plot does not know how to draw a {type(obj).__name__}; it draws a "
        "ReachSet, Zonotope, Interval, Trajectory, Specification, Partition or points (N, n)"
    )


def _draw_polygons(ax, layer, style):
    """All polygons of the layer as one path, so that holes stay open and the fill is one region."""
    import numpy as np
    from matplotlib.patches import PathPatch
    polygons = [np.asarray(p, dtype=float) for p in layer["polygons"]]
    face = layer["face"]
    patch = PathPatch(
        _compound_path(polygons),
        facecolor=(*face, layer["face_alpha"]) if face is not None else "none",
        fill=face is not None, edgecolor=layer["edge"], linewidth=layer["line_width"],
        linestyle=":" if layer["dashed"] else "-", joinstyle="miter", zorder=layer["zorder"],
        label=layer["label"] or None)
    patch.set(**style)
    ax.add_patch(patch)
    return patch


def _compound_path(polygons):
    """The polygons as one path (holes stay open); a closed Path takes its last vertex as the
    closing code, so the first vertex is repeated there."""
    import numpy as np
    from matplotlib.path import Path
    paths = [Path(np.vstack([p, p[:1]]), closed=True) if len(p) >= 3 else Path(p) for p in polygons]
    return Path.make_compound_path(*paths) if paths else Path(np.empty((0, 2)))


_REGION_CLASS = []


def _region_class():
    """The container class of a region, made when matplotlib is first needed: the face (a patch
    without an edge) and the edge (lines along the rows of the set, none on the axes), changed as
    one, drawn as one legend entry, redrawn when the limits change."""
    if _REGION_CLASS:
        return _REGION_CLASS[0]
    from matplotlib.container import Container
    from matplotlib.legend import Legend
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.patches import Rectangle

    class RegionContainer(Container):
        """The face and the edge of a region of a Specification, as one object."""

        def attach(self, ax, layer):
            """Puts the artists on the axes, and keeps them to the limits from now on."""
            self.face, self.edge = self
            self.ax, self.layer = ax, layer
            ax.add_artist(self.face)
            ax.add_collection(self.edge, autolim=False)
            ax.add_container(self)
            # polygons are data that the limits show
            if layer["polygons"]:
                import numpy as np
                ax.update_datalim(np.vstack(layer["polygons"]))
                ax.autoscale_view()
            self.callbacks = _on_limits(ax, layer, self.update)
            self.update()

        def update(self, _ax=None):
            """The face and the edge cut to the limits of the axes now."""
            faces, edges = _shape(self.ax, self.layer)
            self.face.set_path(_compound_path(faces))
            self.edge.set_segments(edges)

        def set_color(self, color):
            """The color of the face and of the edge."""
            self.set_facecolor(color)
            self.set_edgecolor(color)

        def set_facecolor(self, color):
            """The color of the face."""
            self.face.set_facecolor(color)

        def set_edgecolor(self, color):
            """The color of the edge."""
            self.edge.set_color(color)

        def set_alpha(self, alpha):
            """The opacity of the face and of the edge."""
            self.face.set_alpha(alpha)
            self.edge.set_alpha(alpha)

        def set(self, **kwargs):
            """Properties by name: those the container has, else those of the artists that do."""
            for key, value in kwargs.items():
                if hasattr(self, "set_" + key):
                    getattr(self, "set_" + key)(value)
                    continue
                for artist in self:
                    if hasattr(artist, "set_" + key):
                        artist.set(**{key: value})

        def remove(self):
            """Takes the face and the edge off the axes."""
            for axes, cid in self.callbacks:
                axes.callbacks.disconnect(cid)
            super().remove()

    class HandlerRegion(HandlerBase):
        """The legend entry of a region: one box with its face and its edge."""

        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                           fontsize, trans):
            return [Rectangle((xdescent, ydescent), width, height, transform=trans,
                              facecolor=orig_handle.face.get_facecolor(),
                              edgecolor=orig_handle.edge.get_edgecolor()[0],
                              linewidth=orig_handle.edge.get_linewidth()[0])]

    Legend.update_default_handler_map({RegionContainer: HandlerRegion()})
    _REGION_CLASS.append(RegionContainer)
    return RegionContainer


def _on_limits(ax, layer, update):
    """Calls `update` when the limits change that the shape of a region depends on: those of its
    axes, and for a band in an inset those of the main axes. Returns (axes, id) of each call."""
    axes = [ax] + ([layer["band_of"]] if layer.get("band_of") is not None else [])
    return [(a, a.callbacks.connect(name, update)) for a in axes
            for name in ("xlim_changed", "ylim_changed")]


def _shape(ax, layer):
    """The faces and edges of a region, or of banded polygons, in the limits of the axes now."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    main = layer.get("band_of")
    band_box = None
    if main is not None:
        band_box = tuple(abs(b - a) for a, b in (main.get_xlim(), main.get_ylim()))
    return Figure.region_shape(layer["rows"], x0, x1, y0, y1, layer["band_width"],
                               layer["polygons"], layer["cut"], band_box)


def _draw_region(ax, layer, style):
    """The region of a polytope: one container with the face and the edge."""
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    z = layer["zorder"]
    color = (*layer["face"], layer["face_alpha"]) if layer["face_alpha"] > 0 else "none"
    face = PathPatch(Path(np.empty((0, 2))), facecolor=color, edgecolor="none", zorder=z)
    edge = LineCollection([], colors=[layer["edge"]], linewidths=layer["line_width"], zorder=z,
                          joinstyle="miter")
    region = _region_class()((face, edge), label=layer["label"] or None)
    region.attach(ax, layer)
    region.set(**style)
    return region


def _draw_region_edge(ax, layer):
    """The dashed copy of the edge of a region (edge_overlay), above all layers, with no label; it
    follows the limits of the axes like the region."""
    from matplotlib.collections import LineCollection
    edge = LineCollection([], colors=[layer["edge"]], linewidths=layer["line_width"],
                          zorder=layer["zorder"], joinstyle="miter", linestyles="--")
    layer = {**layer, "band_width": float("inf"), "band_of": None}

    def update(_ax=None):
        edge.set_segments(_shape(ax, layer)[1])

    ax.add_collection(edge, autolim=False)
    _on_limits(ax, layer, update)
    update()
    return edge


def _draw_surface(ax, layer, style):
    """The faces of a polytope on 3-D axes; the viewer sorts them by depth."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    face = layer["face"]
    collection = Poly3DCollection(
        layer["faces"], facecolors=(*face, layer["face_alpha"]) if face is not None else "none",
        edgecolors=layer["edge"], linewidths=layer["line_width"], zorder=layer["zorder"],
        label=layer["label"] or None)
    collection.set(**style)
    ax.add_collection3d(collection)
    return collection


def _draw(ax, layer, style):
    """One layer of the core on the axes; `style` are the matplotlib overrides."""
    kind = layer["kind"]
    # sets, regions and their edges have a drawing of their own
    if kind == "polygons":
        # filled polygons with a band are drawn like a region
        if layer["face"] is not None and layer["band_width"] < float("inf"):
            return _draw_region(ax, layer, style)
        return _draw_polygons(ax, layer, style)
    if kind == "region":
        return _draw_region(ax, layer, style)
    if kind == "region_edge":
        return _draw_region_edge(ax, layer)
    if kind == "surface":
        return _draw_surface(ax, layer, style)
    # lines and points
    x, y = layer["polygons"][0].T
    if kind == "polyline":
        (line,) = ax.plot(x, y, color=layer["edge"], linewidth=layer["line_width"],
                          zorder=layer["zorder"], label=layer["label"] or None)
    else:
        (line,) = ax.plot(x, y, ".", color=layer["edge"], markersize=2 * layer["radius"],
                          zorder=layer["zorder"], label=layer["label"] or None)
    line.set(**style)
    return line


ContSet.plot = _method(plot)

ContSet.plot_rand_point = _method(plot_rand_point)

ReachSet.plot = _method(plot)

ReachSet.plot_over_time = _method(plot_over_time)

Specification.plot = _method(plot)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
