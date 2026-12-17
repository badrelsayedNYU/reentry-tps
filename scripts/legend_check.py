"""Legend placement and a check that no legend covers plotted data.

legends_below(fig) moves every axes legend just under that axes' x-axis label, so it can
never sit on a curve. legend_overlaps(fig) returns the legends that still touch data
(line vertices, points along line segments, scatter/collection offsets); make_figures.py
refuses to save a figure for which it is not empty.
"""

import matplotlib.text as mtext
import matplotlib.transforms as mtransforms
import numpy as np


def legends_below(fig, gap_pt=4.0):
    """Anchor each axes legend under its own tick and axis labels (offset in points)."""
    for _ in range(2):  # second pass after the layout has settled
        fig.canvas.draw()
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is None:
                continue
            leg.set_visible(False)
            tb = ax.get_tightbbox(fig.canvas.get_renderer())
            leg.set_visible(True)
            drop_pt = (ax.bbox.y0 - tb.y0) * 72.0 / fig.dpi + gap_pt
            leg.set_loc("upper center")
            leg.set_bbox_to_anchor((0.5, 0.0), transform=mtransforms.offset_copy(
                ax.transAxes, fig=fig, y=-drop_pt, units="points"))
    fig.canvas.draw()


def _segment_points(xy, step_px=2.0):
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if len(xy) < 2:
        return xy
    out = [xy]
    for a, b in zip(xy[:-1], xy[1:]):
        n = int(np.hypot(*(b - a)) // step_px)
        if n > 1:
            t = np.linspace(0, 1, n)[1:-1, None]
            out.append(a + t * (b - a))
    return np.vstack(out)


def legend_overlaps(fig, pad_px=2.0):
    fig.canvas.draw()
    bad = []
    for ax in fig.axes:
        clip = ax.bbox
        boxes = [leg.get_window_extent() for leg in [ax.get_legend()] if leg is not None]
        boxes += [l.get_window_extent() for l in fig.legends]
        if not boxes:
            continue
        pts = []
        for line in ax.get_lines():
            if not line.get_visible() or len(line.get_xdata()) == 0:
                continue
            xy = line.get_transform().transform(np.column_stack(
                [np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)]))
            pts.append(_segment_points(xy) if line.get_linestyle() not in ("None", "none", "") else xy)
        for coll in ax.collections:
            for path in coll.get_paths():
                verts = coll.get_transform().transform(path.vertices) if len(coll.get_offsets()) <= 1 else None
                if verts is not None and len(verts):
                    pts.append(_segment_points(verts))
            offs = coll.get_offsets()
            if len(offs) > 1:
                pts.append(coll.get_offset_transform().transform(offs))
        if not pts:
            continue
        P = np.vstack(pts)
        inside_axes = ((P[:, 0] >= clip.x0) & (P[:, 0] <= clip.x1) & (P[:, 1] >= clip.y0) & (P[:, 1] <= clip.y1))
        P = P[inside_axes]
        for bb in boxes:
            hit = ((P[:, 0] > bb.x0 - pad_px) & (P[:, 0] < bb.x1 + pad_px)
                   & (P[:, 1] > bb.y0 - pad_px) & (P[:, 1] < bb.y1 + pad_px))
            if hit.any():
                bad.append((ax.get_title() or "(untitled axes)", int(hit.sum())))
    return bad


def finalize(fig):
    """Before saving: if any legend touches data, move the figure's legends below their axes.

    Raises if a legend or an annotation still covers data afterwards, so a figure with that fault
    is never written. Annotations may sit on axhline/axvline reference lines (dimension labels).
    """
    if legend_overlaps(fig):
        legends_below(fig)
    bad = legend_overlaps(fig)
    if bad:
        raise RuntimeError(f"legend covers data in: {bad}")
    bad = text_overlaps(fig)
    if bad:
        raise RuntimeError(f"annotation covers data: {bad}")


def text_overlaps(fig, pad_px=1.0):
    """Annotations (ax.text / ax.annotate labels) that sit on plotted lines, points or bars."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for ax in fig.axes:
        texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        if not texts:
            continue
        pts = []
        ref = (ax.get_yaxis_transform(), ax.get_xaxis_transform())  # axhline/axvline reference lines
        for line in ax.get_lines():
            if not line.get_visible() or len(line.get_xdata()) == 0 or line.get_transform() in ref:
                continue
            xy = line.get_transform().transform(np.column_stack(
                [np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)]))
            pts.append(_segment_points(xy) if line.get_linestyle() not in ("None", "none", "") else xy)
        for coll in ax.collections:
            offs = coll.get_offsets()
            if len(offs) > 1:
                pts.append(coll.get_offset_transform().transform(offs))
        P = np.vstack(pts) if pts else np.empty((0, 2))
        rects = [p.get_window_extent(r) for p in ax.patches if p.get_visible() and p.get_alpha() != 0
                 and p is not ax.patch and p.get_zorder() > 0.5]  # zorder <= 0.5: background shading
        for t in texts:
            bb = mtext.Text.get_window_extent(t, r)  # text only, not an annotation's arrow
            hit = 0
            if len(P):
                hit = int(((P[:, 0] > bb.x0 - pad_px) & (P[:, 0] < bb.x1 + pad_px)
                           & (P[:, 1] > bb.y0 - pad_px) & (P[:, 1] < bb.y1 + pad_px)).sum())
            hit += sum(1 for rb in rects if rb.overlaps(bb))
            ab = ax.bbox
            if bb.x0 < ab.x0 - 1 or bb.x1 > ab.x1 + 1 or bb.y0 < ab.y0 - 1 or bb.y1 > ab.y1 + 1:
                hit += 1  # spills outside its axes, onto ticks or labels
            if hit:
                bad.append((t.get_text().replace("\n", " ")[:40], hit))
    return bad
