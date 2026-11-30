from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit_linear(x, y):
    """Minimize max absolute error, with unrestricted affine coefficients."""
    design = np.column_stack((np.ones(len(x)), x))
    matrix = np.vstack((
        np.column_stack((design, -np.ones(len(x)))),
        np.column_stack((-design, -np.ones(len(x)))),
    ))
    result = linprog(
        [0.0, 0.0, 1.0], A_ub=matrix, b_ub=np.r_[y, -y],
        bounds=[(None, None), (None, None), (0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x[:2]
    epsilon = float(result.x[2])
    # Three independent positive dual constraints certify a unique optimum.
    support = np.abs(result.ineqlin.marginals) > 1e-8
    unique = np.linalg.matrix_rank(matrix[support]) == 3
    if not unique:
        qp = minimize(
            lambda v: float(v @ v), w, jac=lambda v: 2 * v,
            constraints=[LinearConstraint(design, y - epsilon, y + epsilon)],
            method="SLSQP", options={"ftol": 1e-12, "maxiter": 2000},
        )
        if not qp.success:
            raise RuntimeError("Minimum-norm selection failed: " + qp.message)
        w = qp.x
    assert np.max(np.abs(design @ w - y)) <= epsilon + 1e-8
    return {"w": w.tolist(), "epsilon": epsilon, "status": "fitted"}


def predict(model, x):
    return model["w"][0] + model["w"][1] * np.asarray(x)


def draw_problem_setting(output_dir):
    boundaries = [0, np.pi / 2, 3 * np.pi / 2, 2 * np.pi]
    x = np.linspace(0, 2 * np.pi, 20)
    y = np.sin(x)

    single_fit = fit_linear(x, y)
    region_index = np.digitize(x, boundaries[1:-1])
    local_fits = []
    for index, (low, high) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        in_region = region_index == index
        local_fits.append((low, high, fit_linear(x[in_region], y[in_region])))
    figures = [
        ("example_piecewise.pdf", True),
    ]

    domain = np.array([0, 2 * np.pi])
    axis_left, axis_bottom = -0.75, -1.40
    local_color = "#1f77b4"
    single_color = "#6b737d"
    guide_color = "#a7b0ba"
    axis_color = "#404750"
    axis_arrow = {"arrowstyle": "-|>", "color": axis_color, "linewidth": 0.95}
    label_background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    for filename, show_local_fits in figures:
        fig = plt.figure(figsize=(4.6, 3.15))
        ax = fig.add_axes((0.02, 0.03, 0.96, 0.94))
        ax.set(xlim=(-1.2, 8.9), ylim=(-1.96, 2.02))
        ax.set_axis_off()

        ax.annotate("", (7.40, axis_bottom), (axis_left, axis_bottom), arrowprops=axis_arrow)
        ax.annotate("", (axis_left, 1.46), (axis_left, axis_bottom), arrowprops=axis_arrow)
        ax.text(7.52, axis_bottom - 0.01, "$x$", fontsize=12, va="center")
        ax.text(axis_left - 0.14, 1.48, "$y$", fontsize=12, ha="right")

        ax.vlines(domain, axis_bottom - 0.42, 1.23, color=guide_color, linestyle=":", linewidth=0.8)
        ax.annotate("", (domain[1], axis_bottom - 0.30), (domain[0], axis_bottom - 0.30),
                    arrowprops={"arrowstyle": "<->", "color": axis_color, "linewidth": 0.8})
        ax.text(np.pi, axis_bottom - 0.30, "$X$", ha="center", va="center",
                bbox=label_background)
        ax.text(domain[0], axis_bottom - 0.06, "$0$", ha="center", va="top", bbox=label_background)
        ax.text(domain[1], axis_bottom - 0.06, r"$2\pi$", ha="center", va="top", bbox=label_background)

        ax.plot(domain, predict(single_fit, domain), color=single_color, linewidth=1.55)
        ax.text(domain[1] + 0.28, predict(single_fit, domain[1]),
                "Single linear\napproximation", color=axis_color, va="center", fontsize=9)
        ax.scatter(x, y, s=19, facecolor="white", edgecolor=axis_color, linewidth=0.75, zorder=5)

        if show_local_fits:
            ax.vlines(boundaries[1:-1], axis_bottom, 1.23, color=guide_color, linewidth=0.75)
            ax.text(np.pi, 1.76, "Local linear approximations", color=local_color,
                    ha="center", va="bottom")
            for index, (low, high, model) in enumerate(local_fits):
                endpoints = np.array([low, high])
                ax.plot(endpoints, predict(model, endpoints), color=local_color,
                        linestyle="--", linewidth=1.65)
                label_point = low + 0.40 * (high - low)
                ax.annotate("", (label_point, predict(model, label_point)),
                            (np.pi + (index - 1) * 0.85, 1.69),
                            arrowprops={"arrowstyle": "-", "color": single_color, "linewidth": 0.7})
        path = output_dir / filename
        fig.savefig(path)
        plt.close(fig)
        max_error = single_fit["epsilon"]
        if show_local_fits:
            max_error = max(model["epsilon"] for _, _, model in local_fits)
        print(f"{path} (maximum sample error: {max_error:.3f})")


def draw_single_function(output_dir):
    """Single affine fit p(x) against the sampled curve varphi(x)."""
    x = np.linspace(0, 2 * np.pi, 20)
    y = np.sin(x)
    single_fit = fit_linear(x, y)

    domain = np.array([0, 2 * np.pi])
    axis_left, axis_bottom = -0.75, -1.40
    curve_color = "#1f77b4"
    single_color = "#6b737d"
    guide_color = "#a7b0ba"
    axis_color = "#404750"
    axis_arrow = {"arrowstyle": "-|>", "color": axis_color, "linewidth": 0.95}
    label_background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(4.6, 3.15))
    ax = fig.add_axes((0.02, 0.03, 0.96, 0.94))
    ax.set(xlim=(-1.2, 8.9), ylim=(-1.96, 2.02))
    ax.set_axis_off()

    ax.annotate("", (7.40, axis_bottom), (axis_left, axis_bottom), arrowprops=axis_arrow)
    ax.annotate("", (axis_left, 1.46), (axis_left, axis_bottom), arrowprops=axis_arrow)
    ax.text(7.52, axis_bottom - 0.01, "$x$", fontsize=12, va="center")
    ax.text(axis_left - 0.14, 1.48, "$y$", fontsize=12, ha="right")

    ax.vlines(domain, axis_bottom - 0.42, 1.23, color=guide_color, linestyle=":", linewidth=0.8)
    ax.annotate("", (domain[1], axis_bottom - 0.30), (domain[0], axis_bottom - 0.30),
                arrowprops={"arrowstyle": "<->", "color": axis_color, "linewidth": 0.8})
    ax.text(np.pi, axis_bottom - 0.30, "$X$", ha="center", va="center",
            bbox=label_background)

    x_curve = np.linspace(domain[0], domain[1], 400)
    ax.plot(x_curve, np.sin(x_curve), color=curve_color, linewidth=1.7, zorder=3)
    ax.plot(domain, predict(single_fit, domain), color=single_color, linewidth=1.55, zorder=4)
    ax.scatter(x, y, s=19, facecolor="white", edgecolor=axis_color, linewidth=0.75, zorder=5)

    ax.text(domain[1] + 0.28, np.sin(domain[1]), r"$\varphi(x)$",
            color=curve_color, va="center", fontsize=12)
    ax.text(domain[1] + 0.28, predict(single_fit, domain[1]), r"$p(x)$",
            color=axis_color, va="center", fontsize=12)

    path = output_dir / "example_single.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"{path} (maximum sample error: {single_fit['epsilon']:.3f})")


def draw_piecewise_on_samples(output_dir):
    """Piecewise fits whose cuts sit on samples and do not use those samples."""
    x = np.linspace(0, 2 * np.pi, 20)
    y = np.sin(x)
    split_targets = np.array([np.pi / 2, 3 * np.pi / 2])
    split_index = np.array([int(np.argmin(np.abs(x - target))) for target in split_targets])
    # A sample on a cut only marks the split. Domain endpoints still belong to the outer fits.
    edges = np.r_[0, split_index, len(x) - 1]
    local_fits = []
    for left, right in zip(edges[:-1], edges[1:]):
        start = left if left == 0 else left + 1
        stop = right + 1 if right == len(x) - 1 else right
        local_fits.append((x[left], x[right], fit_linear(x[start:stop], y[start:stop])))

    scene = {
        "x": x, "y": y, "split_index": split_index, "local_fits": local_fits,
        "domain": np.array([x[0], x[-1]]),
    }
    paint_piecewise_scene(scene, output_dir / "example_piecewise_splits.png", transparent=False)
    paint_piecewise_scene(scene, output_dir / "example_piecewise_splits_transparent.png", transparent=True)
    write_piecewise_drawio(scene, output_dir / "example_piecewise_splits.drawio")
    max_error = max(model["epsilon"] for _, _, model in local_fits)
    print(f"split samples: {split_index.tolist()}, maximum sample error: {max_error:.3f}")


def paint_piecewise_scene(scene, path, transparent):
    x, y = scene["x"], scene["y"]
    split_index, local_fits = scene["split_index"], scene["local_fits"]
    domain = scene["domain"]
    axis_left, axis_bottom = -0.75, -1.40
    local_color = "#1f77b4"
    guide_color = "#a7b0ba"
    axis_color = "#404750"
    axis_arrow = {"arrowstyle": "-|>", "color": axis_color, "linewidth": 0.95}
    label_background = {"facecolor": "none" if transparent else "white", "edgecolor": "none", "pad": 1}
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(4.6, 3.15))
    ax = fig.add_axes((0.02, 0.03, 0.96, 0.94))
    ax.set(xlim=(-1.2, 8.9), ylim=(-1.96, 2.02))
    ax.set_axis_off()
    if transparent:
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)

    ax.annotate("", (7.40, axis_bottom), (axis_left, axis_bottom), arrowprops=axis_arrow)
    ax.annotate("", (axis_left, 1.46), (axis_left, axis_bottom), arrowprops=axis_arrow)
    ax.text(7.52, axis_bottom - 0.01, "$x$", fontsize=12, va="center")
    ax.text(axis_left - 0.14, 1.48, "$y$", fontsize=12, ha="right")

    ax.vlines(domain, axis_bottom - 0.42, 1.23, color=guide_color, linestyle=":", linewidth=0.8)
    arrow_y = axis_bottom - 0.30
    if transparent:
        gap = 0.34
        open_arrow = {"arrowstyle": "->", "color": axis_color, "linewidth": 0.8}
        ax.annotate("", (domain[0], arrow_y), (np.pi - gap, arrow_y), arrowprops=open_arrow)
        ax.annotate("", (domain[1], arrow_y), (np.pi + gap, arrow_y), arrowprops=open_arrow)
    else:
        ax.annotate("", (domain[1], arrow_y), (domain[0], arrow_y),
                    arrowprops={"arrowstyle": "<->", "color": axis_color, "linewidth": 0.8})
    ax.text(np.pi, arrow_y, "$X$", ha="center", va="center", bbox=label_background)
    ax.text(domain[0], axis_bottom - 0.06, "$0$", ha="center", va="top", bbox=label_background)
    ax.text(domain[1], axis_bottom - 0.06, r"$2\pi$", ha="center", va="top", bbox=label_background)

    ax.vlines(x[split_index], axis_bottom, 1.23, color=guide_color, linewidth=0.75)
    for low, high, model in local_fits:
        endpoints = np.array([low, high])
        ax.plot(endpoints, predict(model, endpoints), color=local_color,
                linestyle="--", linewidth=1.65)
    ax.scatter(x, y, s=19, facecolor="white", edgecolor=axis_color, linewidth=0.75, zorder=5)

    fig.savefig(path, dpi=300, transparent=transparent)
    plt.close(fig)
    print(path)


def write_piecewise_drawio(scene, path):
    """Editable diagrams.net file with one shape per axis, segment, guide, and sample."""
    x, y = scene["x"], scene["y"]
    split_index, local_fits = scene["split_index"], scene["local_fits"]
    domain = scene["domain"]
    axis_left, axis_bottom = -0.75, -1.40
    width, height = 644.0, 441.0
    xlim, ylim = (-1.2, 8.9), (-1.96, 2.02)
    axes_rect = (0.02, 0.03, 0.96, 0.94)

    def pixel(xd, yd):
        fx = axes_rect[0] + (xd - xlim[0]) / (xlim[1] - xlim[0]) * axes_rect[2]
        fy = axes_rect[1] + (yd - ylim[0]) / (ylim[1] - ylim[0]) * axes_rect[3]
        return fx * width, (1.0 - fy) * height

    cells = []
    next_id = 2

    def add(value, style, geometry):
        nonlocal next_id
        cells.append(
            f'<mxCell id="{next_id}" value="{value}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry {geometry} as="geometry"/></mxCell>'
        )
        next_id += 1

    def add_edge(style, x1, y1, x2, y2):
        nonlocal next_id
        sx, sy = pixel(x1, y1)
        tx, ty = pixel(x2, y2)
        cells.append(
            f'<mxCell id="{next_id}" value="" style="{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{sx:.2f}" y="{sy:.2f}" as="sourcePoint"/>'
            f'<mxPoint x="{tx:.2f}" y="{ty:.2f}" as="targetPoint"/>'
            f'</mxGeometry></mxCell>'
        )
        next_id += 1

    def add_text(label, xd, yd, box_w, box_h, align, vertical):
        px, py = pixel(xd, yd)
        if align == "center":
            left = px - box_w / 2
        elif align == "right":
            left = px - box_w
        else:
            left = px
        if vertical == "middle":
            top = py - box_h / 2
        elif vertical == "top":
            top = py
        else:
            top = py - box_h
        style = (
            "text;html=1;strokeColor=none;fillColor=none;resizable=0;points=[];autosize=1;"
            f"align={align};verticalAlign={vertical};fontFamily=Times New Roman;"
            "fontSize=16;fontStyle=2;fontColor=#404750;"
        )
        add(label, style, f'x="{left:.2f}" y="{top:.2f}" width="{box_w}" height="{box_h}"')

    axis_style = "endArrow=block;endFill=1;html=1;rounded=0;strokeColor=#404750;strokeWidth=1.4;"
    add_edge(axis_style, axis_left, axis_bottom, 7.40, axis_bottom)
    add_edge(axis_style, axis_left, axis_bottom, axis_left, 1.46)
    add_text("x", 7.52, axis_bottom - 0.01, 24, 22, "left", "middle")
    add_text("y", axis_left - 0.14, 1.48, 24, 22, "right", "middle")

    guide_style = "endArrow=none;html=1;rounded=0;strokeColor=#a7b0ba;strokeWidth=1.1;dashed=1;dashPattern=1 3;"
    for xd in domain:
        add_edge(guide_style, xd, axis_bottom - 0.42, xd, 1.23)
    split_style = "endArrow=none;html=1;rounded=0;strokeColor=#a7b0ba;strokeWidth=1.1;"
    for index in split_index:
        add_edge(split_style, x[index], axis_bottom, x[index], 1.23)

    range_style = "endArrow=open;endFill=0;html=1;rounded=0;strokeColor=#404750;strokeWidth=1.1;"
    arrow_y = axis_bottom - 0.30
    gap = 0.34
    add_edge(range_style, np.pi - gap, arrow_y, domain[0], arrow_y)
    add_edge(range_style, np.pi + gap, arrow_y, domain[1], arrow_y)
    add_text("X", np.pi, arrow_y, 28, 22, "center", "middle")
    add_text("0", domain[0], axis_bottom - 0.06, 24, 22, "center", "top")
    add_text("2π", domain[1], axis_bottom - 0.06, 36, 22, "center", "top")

    fit_style = "endArrow=none;html=1;rounded=0;strokeColor=#1f77b4;strokeWidth=2;dashed=1;dashPattern=7 4;"
    for low, high, model in local_fits:
        y_line = predict(model, np.array([low, high]))
        add_edge(fit_style, low, y_line[0], high, y_line[1])

    radius = 4.6
    for xd, yd in zip(x, y):
        px, py = pixel(xd, yd)
        add(
            "",
            "ellipse;html=1;aspect=fixed;fillColor=#FFFFFF;strokeColor=#404750;strokeWidth=1;",
            f'x="{px - radius:.2f}" y="{py - radius:.2f}" width="{2 * radius:.2f}" height="{2 * radius:.2f}"',
        )

    xml = (
        '<mxfile host="app.diagrams.net" type="device">\n'
        '  <diagram id="piecewise-splits" name="Piecewise splits">\n'
        '    <mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" '
        'connect="1" arrows="1" fold="1" page="1" pageScale="1" '
        f'pageWidth="{width:.0f}" pageHeight="{height:.0f}" math="0" shadow="0">\n'
        '      <root>\n'
        '        <mxCell id="0"/>\n'
        '        <mxCell id="1" parent="0"/>\n'
        "        " + "\n        ".join(cells) + "\n"
        '      </root>\n'
        '    </mxGraphModel>\n'
        '  </diagram>\n'
        '</mxfile>\n'
    )
    path.write_text(xml, encoding="utf-8")
    print(path)


draw_problem_setting(Path(__file__).parent)
draw_single_function(Path(__file__).parent)
draw_piecewise_on_samples(Path(__file__).parent)
