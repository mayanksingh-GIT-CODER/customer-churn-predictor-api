"""Render Docker build/run logs as a portable terminal-style PNG."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCREENSHOTS = Path("docs/screenshots")
build_lines = (SCREENSHOTS / "docker-build.log").read_text(
    encoding="utf-8", errors="replace"
).splitlines()
run_lines = (SCREENSHOTS / "docker-run.log").read_text(
    encoding="utf-8", errors="replace"
).splitlines()
verification_lines = (SCREENSHOTS / "docker-verification.log").read_text(
    encoding="utf-8", errors="replace"
).splitlines()
lines = [
    "$ docker build -t customer-churn-predictor-api:v1.0.0 .",
    *build_lines[-16:],
    "",
    "$ docker run -d --name churn-api-demo -p 8001:8000 ...",
    *run_lines,
    "",
    "$ verify container endpoints",
    *verification_lines,
]
font_path = Path(r"C:\Windows\Fonts\CascadiaMono.ttf")
font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
line_height = 27
width = 1500
height = 70 + line_height * len(lines)
image = Image.new("RGB", (width, height), "#0d1117")
draw = ImageDraw.Draw(image)
draw.rounded_rectangle((18, 18, width - 18, height - 18), 14, fill="#161b22", outline="#30363d", width=2)
for index, line in enumerate(lines):
    color = "#7ee787" if line.startswith("$") else "#c9d1d9"
    draw.text((42, 35 + index * line_height), line[:145], font=font, fill=color)
image.save(SCREENSHOTS / "docker-verification.png")
