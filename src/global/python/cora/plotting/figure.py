"""figure - a figure of several axes that keeps what CORA drew on each, so that it can be written as

TikZ

    fig = cora.plotting.subplots(2, 2, sharex=True)   # like plt.subplots, but one object
    cora.plotting.plot(R, dims=(0, 1), ax=fig[0, 0])
    fig.save_tikz("reach.tikz")                    # one pgfplots groupplot; fig.tikz() is the text
    fig                                          # in Jupyter: the figure as SVG, from the C++ core

`cora.plotting.subplots` returns a `Figure` that wraps the matplotlib figure (`fig.mpl`) and its
axes (`fig[row, col]`, `fig[k]`, `fig.axes`, iteration). Everything is drawn through
`cora.plotting.plot`, which records the layers the C++ core decided on in each axes; the TikZ and
SVG text is written by the core from those, in the same way for every language. Titles, axis labels
and limits set with matplotlib are taken over when the text is written.
`cora.plotting.save_tikz(path)` does the same for the current matplotlib figure, however its axes
were made.
"""

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       02-November-2026
# Last update:   11-December-2026
# Reviewed:      08-December-2026 (Tobias Ladner)

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import warnings

from .._cora import FigureGrid as _CoreGrid
from .plot import core_figure
from .plot import zoom as _zoom


class Figure:
    """The axes of a matplotlib figure and the layers CORA drew on them."""

    def __init__(self, mpl_figure, axes, rows, cols, sharex=False, sharey=False):
        self.mpl = mpl_figure
        self.rows, self.cols = rows, cols
        self.sharex, self.sharey = sharex, sharey
        self.joint_legend = True           # one legend below all axes (see `legend`)
        self.legend_ncols = 0              # its columns; 0: as many as fit
        self._axes = list(axes)            # row by row

    @classmethod
    def of(cls, mpl_figure):
        """The CORA figure of a matplotlib figure: its axes in the cells of their grid."""
        axes = list(mpl_figure.axes)
        shape = [(a.get_subplotspec().get_gridspec().get_geometry()
                  if a.get_subplotspec() else (1, 1)) for a in axes]
        rows = max((s[0] for s in shape), default=1)
        cols = max((s[1] for s in shape), default=1)
        cells = [None] * (rows * cols)
        for ax in axes:
            spec = ax.get_subplotspec()
            at = (spec.rowspan.start * cols + spec.colspan.start) if spec else 0
            cells[at] = ax
        return cls(mpl_figure, [a for a in cells if a is not None], rows, cols,
                   getattr(mpl_figure, "_cora_sharex", False),
                   getattr(mpl_figure, "_cora_sharey", False))

    @property
    def axes(self):
        """The matplotlib axes, row by row."""
        return list(self._axes)

    def __getitem__(self, index):
        """The axes at (row, col), or the k-th in row order."""
        if isinstance(index, tuple):
            row, col = index
            return self._axes[(row % self.rows) * self.cols + (col % self.cols)]
        return self._axes[index]

    def __iter__(self):
        return iter(self._axes)

    def __len__(self):
        return len(self._axes)

    def legend(self, each=False, **kwargs):
        """The legend of the figure: one joint legend centred below all axes, with the entries of
        every axes in the order TikZ and SVG list them (cell by cell, row by row, layers as
        drawn), read left to right, in `ncol` columns, else as many as fit
        (`FigureGrid.legend_columns`). Entries merge if label and look are the same, else both
        stay, with a warning. With `each=True` every axes has its own legend, as
        `ax.legend(**kwargs)`. TikZ and SVG follow."""
        self.joint_legend = not each
        self.legend_ncols = int(kwargs.get("ncol", 0))
        if each:
            for ax in self._axes:
                ax.legend(**kwargs)
            return None
        from matplotlib.lines import Line2D
        entries, looks = [], []
        for ax in self._axes:
            for label, handle in _ordered_handles(ax):
                # entries merge only if label and look are the same; else both stay, with a warning
                look = _look(handle)
                if (label, look) in looks:
                    continue
                if label in [e[0] for e in entries]:
                    warnings.warn(f"legend: the label '{label}' stands for different looks; give "
                                  "them different labels", stacklevel=2)
                entries.append((label, handle))
                looks.append((label, look))
        columns = self.legend_ncols or _CoreGrid.legend_columns([e[0] for e in entries],
                                                                self.mpl.get_figwidth() * 2.54)
        # matplotlib fills columns top to bottom: reorder (with blanks) so that it reads by rows
        rows = -(-len(entries) // columns)
        blank = ("", Line2D([], [], alpha=0))
        padded = entries + [blank] * (rows * columns - len(entries))
        ordered = [padded[r * columns + c] for c in range(columns) for r in range(rows)]
        kwargs.setdefault("loc", "outside lower center")
        kwargs.setdefault("ncol", columns)
        self.mpl.set_layout_engine("constrained")
        return self.mpl.legend([e[1] for e in ordered], [e[0] for e in ordered], **kwargs)

    def zoom(self, x, y, at="best", size=(0.35, 0.3), box=None, tick_labels=False, ax=None,
             xticks=None, yticks=None):
        """A zoomed inset of the region `x` times `y` in the axes `ax` (default: the first): the
        layers drawn again within those limits, the region marked by a rectangle and joined to the
        inset by two lines. The inset stands at `at` ("best", "upper left", "upper right",
        "lower left", "lower right") with `size` in fractions of the axes, or at `box`
        (x0, y0, x1, y1), with its ticks at `xticks` and `yticks`; TikZ and SVG draw it too.
        Returns the matplotlib axes of the inset."""
        return _zoom(x, y, at, size, box, tick_labels, self._axes[0] if ax is None else ax,
                     xticks, yticks)

    def core(self):
        """The C++ figure grid with everything drawn so far, and the matplotlib texts and limits."""
        grid = _CoreGrid(self.rows, self.cols)
        grid.share_x, grid.share_y = self.sharex, self.sharey
        grid.joint_legend = self.joint_legend
        grid.legend_ncols = self.legend_ncols
        for k, ax in enumerate(self._axes):
            figure = core_figure(ax)
            _take_over(ax, figure, bool(self.mpl.legends))
            grid.set(k // self.cols, k % self.cols, figure)
        return grid

    def tikz(self, **options):
        """The figure as pgfplots code (a groupplot for several axes): `standalone` (a document that
        compiles alone), `coramacs` (CORA's colors by name), `thin`, `thin_tolerance` and `clip`,
        `width`, `height`, `horizontal_sep` and `vertical_sep`, `font`, `axis_options` and
        `legend_options` (pgfplots keys), `legend_at` (where the joint legend stands),
        `axis_on_top`."""
        return self.core().tikz(**options)

    def save_tikz(self, path, **options):
        """Writes the figure as pgfplots code to `path`; `external_data=True` also writes the
        coordinates to files: `<path without extension>_<k>.dat` tables for one axes, and for
        several one `<path without extension>_<row>_<col>.tex` of \\addplot commands per axes,
        which `path` inputs. Options as in `tikz`."""
        self.core().save_tikz(str(path), **options)

    def svg(self):
        """The figure as SVG text, drawn by the C++ core."""
        return self.core().svg()

    def _repr_svg_(self):
        return self.svg()

    def savefig(self, *args, **kwargs):
        """matplotlib's savefig of the figure."""
        return self.mpl.savefig(*args, **kwargs)

    def show(self):
        """matplotlib's show."""
        import matplotlib.pyplot as plt
        plt.show()


def _ordered_handles(ax):
    """The labelled handles of the axes in the order its layers are drawn (zorder, then added);
    handles that matplotlib was given directly follow."""
    by_label = {}
    for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
        by_label.setdefault(label, []).append(handle)
    layers = sorted((m for m in core_figure(ax).layers() if m["label"]), key=lambda m: m["zorder"])
    ordered = [(m["label"], by_label[m["label"]].pop(0))
               for m in layers if by_label.get(m["label"])]
    return ordered + [(label, h) for label, hs in by_label.items() for h in hs]


def _look(handle):
    """What a legend entry looks like: the colors, widths, markers and styles of its artists."""
    look = []
    for artist in handle if isinstance(handle, tuple) else (handle,):
        for name in ("get_facecolor", "get_edgecolor", "get_color", "get_linewidth", "get_marker",
                     "get_linestyle"):
            if hasattr(artist, name):
                look.append(str(getattr(artist, name)()))
    return tuple(look)


def _take_over(ax, figure, shared_legend=False):
    """What matplotlib knows about the axes and the core does not: texts, fixed limits and fixed
    ticks."""
    from matplotlib.ticker import FixedLocator
    figure.title = ax.get_title() or figure.title
    for name in ("x", "y", "z"):
        getter = getattr(ax, f"get_{name}label", None)
        if getter and getter():
            setattr(figure, name + "label", getter())
        if getter and not getattr(ax, f"get_autoscale{name}_on")():
            setattr(figure, name + "lim", tuple(getattr(ax, f"get_{name}lim")()))
        # ticks set with set_xticks (a fixed locator), not chosen by matplotlib
        axis = getattr(ax, f"{name}axis", None)
        if name != "z" and axis is not None and isinstance(axis.get_major_locator(), FixedLocator):
            setattr(figure, name + "ticks", [float(t) for t in axis.get_ticklocs()])
    if getattr(ax, "name", "") == "3d":
        figure.elevation, figure.azimuth = ax.elev, ax.azim + 90
    # a legend as matplotlib shows it: only after ax.legend() / plt.legend() / fig.legend()
    figure.legend_on = ax.get_legend() is not None or shared_legend


def subplots(nrows=1, ncols=1, *, sharex=False, sharey=False, projection=None, figsize=None, **kw):
    """`plt.subplots` for CORA: a `Figure` of nrows x ncols axes; sharing an axis shares its limits
    and, in TikZ, its labels. `projection="3d"` makes all axes three-dimensional (for sets of three
    dimensions), `projection={(row, col): "3d"}` only those cells."""
    import matplotlib.pyplot as plt
    kwargs = dict(squeeze=False, sharex=sharex, sharey=sharey, **kw)
    if figsize is not None:
        kwargs["figsize"] = figsize
    if isinstance(projection, str):
        kwargs["subplot_kw"] = {"projection": projection}
    mpl_figure, axes = plt.subplots(nrows, ncols, **kwargs)
    for (row, col), name in (projection if isinstance(projection, dict) else {}).items():
        spec = axes[row][col].get_subplotspec()
        axes[row][col].remove()
        axes[row][col] = mpl_figure.add_subplot(spec, projection=name)
    mpl_figure._cora_sharex, mpl_figure._cora_sharey = bool(sharex), bool(sharey)
    return Figure(mpl_figure, axes.ravel(), nrows, ncols, bool(sharex), bool(sharey))


def save_tikz(path, fig=None, **options):
    """Writes a matplotlib figure (the current one) as pgfplots code; see `Figure.save_tikz`."""
    import matplotlib.pyplot as plt
    Figure.of(plt.gcf() if fig is None else fig).save_tikz(path, **options)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
