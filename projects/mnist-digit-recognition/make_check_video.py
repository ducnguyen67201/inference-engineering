"""Regenerate the looped scanner clip from the notebook's held-out MNIST digits."""

from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont
from torchvision.datasets import MNIST

from drawing_demo import CHECK_DIGIT_BOXES, CHECK_FRAME_SIZE, CHECK_MARK, CHECK_SCAN_RADIUS


PROJECT = Path(__file__).resolve().parent
FRAMES_PER_SECOND = 24
FRAMES_PER_CHECK = 72
PAPER_WIDTH = 510
PAPER_PITCH = 534
ALIGNED_X, PAPER_Y = 65, 84
CHECKS = [
    ("472", "#fcf6dc", "#316d64"),
    ("905", "#ebf4ef", "#2a5e60"),
    ("138", "#fbefea", "#855a56"),
    ("286", "#eeeff9", "#4b5d84"),
    ("650", "#fbf1dc", "#786144"),
]


def font(size, bold=False):
    mac_font = "Arial Bold.ttf" if bold else "Arial.ttf"
    linux_font = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (
        Path("/System/Library/Fonts/Supplemental") / mac_font,
        Path("/usr/share/fonts/truetype/dejavu") / linux_font,
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def render_check(number, amount, color, accent, digit_images):
    paper = Image.new("RGBA", (PAPER_WIDTH, 193))
    pen = ImageDraw.Draw(paper)
    pen.rounded_rectangle((0, 0, 509, 192), radius=9, fill=color, outline=accent, width=2)
    pen.rounded_rectangle((8, 8, 501, 184), radius=4, outline="#c8c4b7")
    for y in range(112, 164, 5):
        for x in range(25 + (y % 3) * 5, 485, 13):
            pen.ellipse((x, y, x + 2, y + 1), fill="#d3d9ce")
    pen.text((21, 19), "DEMO CHECK", font=font(22, bold=True), fill=accent)
    pen.text((488, 23), f"SAMPLE {number:02d}", font=font(14, bold=True), fill=accent, anchor="ra")
    pen.line((20, 53, 489, 53), fill=accent)
    pen.text((22, 69), "PAY TO", font=font(11), fill=accent)
    pen.text((85, 66), "Sample recipient", font=font(16, bold=True), fill="#1a3233")
    pen.line((22, 97, 310, 97), fill="#9ba9a1")
    pen.text((336, 57), "HANDWRITTEN AMOUNT", font=font(11), fill=accent)
    pen.rounded_rectangle((331, 69, 482, 106), radius=3, fill="#ffffff", outline="#b3c7bb")
    pen.text((336, 77), "$", font=font(22, bold=True), fill="#284541")
    pen.ellipse((391, 95, 394, 98), fill="#1c3433")
    for character, (left, top, right, bottom) in zip(amount, CHECK_DIGIT_BOXES):
        x, y = left - ALIGNED_X, top - PAPER_Y
        mask = digit_images[int(character)].resize((right - left, bottom - top), Image.Resampling.BICUBIC)
        paper.paste("#1c3433", (x, y, x + mask.width, y + mask.height), mask)

    mark_x, mark_y = CHECK_MARK[0] - ALIGNED_X, CHECK_MARK[1] - PAPER_Y
    pen.rectangle((mark_x - 6, mark_y - 3, mark_x + 6, mark_y + 3), fill="#b63bc4")
    pen.text((255, 135), "VOID", font=font(59, bold=True), fill="#c6c8bb", anchor="mm")
    pen.line((22, 157, 310, 157), fill="#9ba9a1")
    pen.text((22, 164), "TRAINING SAMPLE", font=font(11), fill=accent)
    pen.line((331, 157, 482, 157), fill="#9ba9a1")
    pen.text((331, 164), "DEMO USE ONLY", font=font(11), fill=accent)
    return paper


def render_frame(papers, tick, heading_font, caption_font):
    width = CHECK_FRAME_SIZE[0]
    frame = Image.new("RGB", CHECK_FRAME_SIZE, "#102024")
    pen = ImageDraw.Draw(frame)
    pen.rectangle((0, 56, width - 1, 303), fill="#253437")
    for y in range(60, 304, 4):
        pen.line((0, y, width - 1, y), fill="#293a3d")
    for x in range(0, width + 24, 24):
        left = x - tick * 2 % 24
        pen.rectangle((left, 56, left + 10, 65), fill="#374d50")
        pen.rectangle((left, 293, left + 10, 303), fill="#374d50")

    travel = tick * PAPER_PITCH / FRAMES_PER_CHECK
    loop_width = len(papers) * PAPER_PITCH
    aligned_shift = None
    for i, paper in enumerate(papers):
        x = round((ALIGNED_X + i * PAPER_PITCH - travel + PAPER_WIDTH) % loop_width - PAPER_WIDTH)
        if x >= width or x + PAPER_WIDTH <= 0:
            continue
        pen.rounded_rectangle((x + 4, PAPER_Y + 8, x + 514, PAPER_Y + 201), radius=10, fill="#172226")
        frame.paste(paper, (x, PAPER_Y), paper)
        if abs(x - ALIGNED_X) <= CHECK_SCAN_RADIUS:
            aligned_shift = x - ALIGNED_X

    pen.rectangle((0, 53, 30, 306), fill="#132427")
    pen.rectangle((609, 53, width - 1, 306), fill="#132427")
    pen.line((30, 56, 30, 303), fill="#496768", width=3)
    pen.line((609, 56, 609, 303), fill="#496768", width=3)
    pen.line((33, 68, 605, 68), fill="#5d8983")
    pen.line((33, 290, 605, 290), fill="#5d8983")
    pen.polygon([(CHECK_MARK[0] - 6, 69), (CHECK_MARK[0] + 6, 69), (CHECK_MARK[0], 78)], fill="#7bddae")
    pen.polygon([(CHECK_MARK[0] - 6, 289), (CHECK_MARK[0] + 6, 289), (CHECK_MARK[0], 280)], fill="#7bddae")

    pen.text((20, 19), "CHECK SCANNER", font=heading_font, fill="#e1efdf")
    pen.text((620, 23), "SAMPLE DOCUMENTS", font=caption_font, fill="#bccbc8", anchor="ra")
    if aligned_shift is None:
        pen.ellipse((19, 325, 27, 333), fill="#b9a578")
        label = "FEEDING CHECKS"
    else:
        pen.ellipse((19, 325, 27, 333), fill="#7bddae")
        pen.rounded_rectangle((392 + aligned_shift, 149, 550 + aligned_shift, 192),
                              radius=4, outline="#2daf86", width=3)
        label = "READING AMOUNT"
    pen.text((37, 321), label, font=caption_font, fill="#e1efdf")
    return frame


def main():
    dataset = MNIST(PROJECT / "data", train=False, download=False)
    digit_images = [dataset[(dataset.targets == digit).nonzero()[0].item()][0] for digit in range(10)]
    papers = [render_check(i, *check, digit_images) for i, check in enumerate(CHECKS, start=1)]
    heading_font, caption_font = font(16, bold=True), font(13)
    width, height = CHECK_FRAME_SIZE
    output = PROJECT / "assets" / "check-scanner.mp4"
    temporary = output.with_suffix(".tmp.mp4")
    process = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(FRAMES_PER_SECOND), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-crf", "19", str(temporary),
    ], stdin=subprocess.PIPE)
    with process.stdin as pipe:
        for tick in range(len(papers) * FRAMES_PER_CHECK):
            pipe.write(render_frame(papers, tick, heading_font, caption_font).tobytes())
    if process.wait() != 0:
        raise SystemExit("Check clip encoding failed.")
    temporary.replace(output)
    print(f"Saved {output} with {len(papers)} continuously moving checks.")


if __name__ == "__main__":
    main()
