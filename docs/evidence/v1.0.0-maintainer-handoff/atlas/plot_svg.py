"""Write deterministic SVG figures without Matplotlib's path-line padding."""

from io import BytesIO


def save_svg(figure, path):
    svg = BytesIO()
    figure.savefig(svg, format="svg", metadata={"Date": None})
    lines = (line.rstrip(b" \t") for line in svg.getvalue().splitlines())
    path.write_bytes(b"\n".join(lines) + b"\n")
