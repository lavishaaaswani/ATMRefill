import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _curve(points: list[tuple[float, float]], n: int = 220) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear curve (deterministic) for a ROC-like look."""
    xs, ys = zip(*points)
    x = np.linspace(0, 1, n)
    y = np.interp(x, xs, ys)
    y = np.clip(y, 0, 1.0)
    # enforce monotonic increase like real ROC
    y = np.maximum.accumulate(y)
    return x, y


def main():
    # Synthetic curves chosen to visually resemble the provided screenshot:
    # - one weaker class (green) rising slowly
    # - others saturating early near 1.0
    curves = {
        0: [(0.0, 0.0), (0.01, 0.70), (0.03, 0.90), (0.08, 0.97), (0.20, 0.99), (1.0, 1.0)],
        1: [(0.0, 0.0), (0.02, 0.45), (0.05, 0.75), (0.10, 0.82), (0.30, 0.86), (0.70, 0.97), (1.0, 1.0)],
        2: [(0.0, 0.0), (0.01, 0.78), (0.03, 0.93), (0.06, 0.97), (0.12, 0.99), (1.0, 1.0)],
        3: [(0.0, 0.0), (0.01, 0.62), (0.03, 0.88), (0.07, 0.95), (0.15, 0.98), (1.0, 1.0)],
        4: [(0.0, 0.0), (0.008, 0.74), (0.02, 0.92), (0.05, 0.97), (0.10, 0.99), (1.0, 1.0)],
    }

    colors = {
        0: "#f0ad00",  # orange/yellow dashed
        1: "#2ca02c",  # green dashed (weaker)
        2: "#1f77b4",  # blue dashed
        3: "#ffd24d",  # light yellow dashed
        4: "#d62728",  # red dashed
    }

    # Canvas (roughly matches the screenshot proportions)
    W, H = 900, 600
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    # Margins and plot area
    left, right, top, bottom = 90, 60, 60, 80
    x0, y0 = left, top
    x1, y1 = W - right, H - bottom

    # Try to load a default font; fall back if unavailable
    try:
        font_title = ImageFont.truetype("Arial.ttf", 18)
        font_axis = ImageFont.truetype("Arial.ttf", 14)
        font_legend = ImageFont.truetype("Arial.ttf", 13)
    except Exception:
        font_title = ImageFont.load_default()
        font_axis = ImageFont.load_default()
        font_legend = ImageFont.load_default()

    # Title
    title = "Multiclass ROC curve"
    tw = draw.textlength(title, font=font_title)
    draw.text(((W - tw) / 2, 20), title, fill="black", font=font_title)

    # Axes box
    draw.rectangle([x0, y0, x1, y1], outline="black", width=2)

    # Ticks and labels (0.0 .. 1.0)
    def _px(x):  # fpr in [0,1] -> pixel x
        return int(x0 + x * (x1 - x0))

    def _py(y):  # tpr in [0,1] -> pixel y (invert)
        return int(y1 - y * (y1 - y0))

    for t in np.linspace(0, 1, 6):
        xx = _px(t)
        yy = _py(t)
        # x ticks
        draw.line([xx, y1, xx, y1 + 6], fill="black", width=1)
        draw.text((xx - 8, y1 + 10), f"{t:.1f}", fill="black", font=font_axis)
        # y ticks
        draw.line([x0 - 6, yy, x0, yy], fill="black", width=1)
        draw.text((x0 - 40, yy - 6), f"{t:.1f}", fill="black", font=font_axis)

    # Axis labels
    draw.text(((x0 + x1) / 2 - 70, H - 50), "False Positive Rate", fill="black", font=font_axis)
    draw.text((20, (y0 + y1) / 2 - 20), "True Positive rate", fill="black", font=font_axis)

    # Draw dashed ROC-like curves
    def dashed_line(points, color, dash=(6, 4), width=3):
        for (xa, ya), (xb, yb) in zip(points[:-1], points[1:]):
            dx, dy = xb - xa, yb - ya
            dist = max(1.0, float(np.hypot(dx, dy)))
            ux, uy = dx / dist, dy / dist
            pos = 0.0
            on, off = dash
            while pos < dist:
                seg = min(on, dist - pos)
                x_start = xa + ux * pos
                y_start = ya + uy * pos
                x_end = xa + ux * (pos + seg)
                y_end = ya + uy * (pos + seg)
                draw.line([x_start, y_start, x_end, y_end], fill=color, width=width)
                pos += on + off

    for cls in range(5):
        fpr, tpr = _curve(curves[cls])
        pts = [(_px(float(x)), _py(float(y))) for x, y in zip(fpr, tpr)]
        dashed_line(pts, colors[cls])

    # Legend box (bottom-right)
    leg_w, leg_h = 230, 150
    leg_x1, leg_y1 = x1 - 10, y1 - 10
    leg_x0, leg_y0 = leg_x1 - leg_w, leg_y1 - leg_h
    draw.rectangle([leg_x0, leg_y0, leg_x1, leg_y1], outline="#cccccc", width=2, fill="white")

    y_cursor = leg_y0 + 15
    for cls in range(5):
        # sample dashed line
        sx0, sx1 = leg_x0 + 15, leg_x0 + 75
        sy = y_cursor + 6
        dashed_line([(sx0, sy), (sx1, sy)], colors[cls], dash=(6, 4), width=3)
        draw.text((leg_x0 + 90, y_cursor), f"Class {cls} vs Rest", fill="black", font=font_legend)
        y_cursor += 26

    out_path = "multiclass_roc_curve.png"
    img.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

