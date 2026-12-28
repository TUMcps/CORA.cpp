"""road - plots of roads, of vehicles on them and of distributions over a partition

The drawing is that of the C++ library; these functions add the axes of matplotlib.

See also: cora.plotting.plot, cora.dynamics.Road
"""

# Authors:       Claude Sonnet 5.6
# Written:       28-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: discrDynamics/ProbOccupancyPrediction/@road/plot.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

from .plot import _axes, _core_options, _show, core_figure


def plot_road(road, p, dev=None, ax=None, label=None, normalization=None, segments=None, **style):
    """Shades every deviation segment of every probable segment by p(i) dev(d)."""
    return _draw(ax, label, style, "plot_road", road, p, dev, normalization, segments)


def plot_path(road, segments=None, ax=None, label=None, **style):
    """Draws the line through the start points of the segments."""
    return _draw(ax, label, style, "plot_path", road, segments)


def plot_lanes(road, count, ax=None, **style):
    """Draws the borders of three lanes to the right of the first `count` segments."""
    return _draw(ax, None, style, "plot_lanes", road, int(count), options=False)


def plot_crossing(road, first, second, ax=None, **style):
    """Draws the borders of the two lanes of a road with a crossing."""
    return _draw(ax, None, style, "plot_crossing", road, int(first), int(second), options=False)


def plot_vehicle(road, segment, deviation, body, ax=None, label=None, **style):
    """Draws the body of a vehicle, turned and moved to a deviation segment."""
    return _draw(ax, label, style, "plot_vehicle", road, segment, deviation, body)


def plot_histogram(partition, p, ax=None, label=None, **style):
    """Draws the probabilities of the cells of a partition of dimension 1 as steps."""
    return _draw(ax, label, style, "plot_histogram", partition, p)


def plot_histogram_bars(partition, p, ax=None, label=None, **style):
    """Draws the probabilities of the cells of a partition of dimension 1 as gray bars."""
    return _draw(ax, label, style, "plot_histogram_bars", partition, p)


# -----------------------------------------  AUXILIARY  ------------------------------------------ #

def _draw(ax, label, style, method, *args, options=True):
    """Draws with a method of the core figure and shows it on the axes."""
    ax = _axes(ax, False)
    core = _core_options(label, style) if options else {}
    figure = core_figure(ax)
    getattr(figure, method)(*args, **core)
    return _show(ax, figure, style)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
