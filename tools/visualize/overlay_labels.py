"""Render vocal labels (schema v1.0) on top of a video clip with ffmpeg.

Usage:
    python -I tools/visualize/overlay_labels.py <video.mp4> <labels.json> -o <out.mp4>
        [--start S --end E] [--ffmpeg-dir DIR]

Standard library + ffmpeg only. The filtergraph is written to a script file
(next to the output, <out>.filtergraph.txt) and passed with `-/filter_complex`
(ffmpeg >= 7) or `-filter_complex_script` (older ffmpeg).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

DEFAULT_FFMPEG_DIR = (r"C:\Users\Scott\AppData\Local\Microsoft\WinGet\Packages"
                      r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
                      r"\ffmpeg-9.1-full_build\bin")
DEFAULT_FONT = "C:/Windows/Fonts/arial.ttf"
DEFAULT_FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf"

# Colors (hex RGB) by label / role.
COLORS = {
    ("sing", "lead"): "00E05A",      # bright green
    ("sing", "harmony"): "8CF0A8",   # pale green
    ("sing", "backing"): "2E9E5B",   # dark green
    ("sing", "unknown"): "C8E64B",   # yellow-green
    ("speech", None): "3FA9F5",      # blue
    ("crowd_sing", None): "FF8C1A",  # orange
}
LEGEND = [("sing lead", COLORS[("sing", "lead")]),
          ("harmony", COLORS[("sing", "harmony")]),
          ("backing", COLORS[("sing", "backing")]),
          ("sing ?", COLORS[("sing", "unknown")]),
          ("speech", COLORS[("speech", None)]),
          ("crowd", COLORS[("crowd_sing", None)])]


# --------------------------------------------------------------------------- escaping
def _backslash_escape(s: str, special: str) -> str:
    return "".join("\\" + c if c in special else c for c in s)


def ff_escape_value(s: str) -> str:
    """Escape an arbitrary string for use as a filter option value inside a
    filtergraph script (e.g. drawtext text= or fontfile=).

    Two levels of ffmpeg escaping apply:
      1. option-value level (av_get_token in the filter's option parser):
         backslash, single quote and ':' must be backslash-escaped;
      2. filtergraph level (parsing the whole graph description):
         backslash, single quote, '[', ']', ',' and ';' must be escaped.
    Newlines/tabs are flattened to spaces. Use drawtext with expansion=none so
    that '%' needs no escaping.
    """
    s = str(s).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    s = _backslash_escape(s, "\\':")
    s = _backslash_escape(s, "\\'[],;")
    return s


# --------------------------------------------------------------------------- helpers
def find_tool(name: str, ffmpeg_dir: str | None) -> str:
    exe = name + (".exe" if os.name == "nt" else "")
    if ffmpeg_dir:
        cand = os.path.join(ffmpeg_dir, exe)
        if os.path.isfile(cand):
            return cand
    found = shutil.which(name)
    if found:
        return found
    sys.exit(f"error: {name} not found in --ffmpeg-dir ({ffmpeg_dir}) or on PATH")


def probe(ffprobe: str, video: str) -> dict:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", video],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    st = j["streams"][0]
    return {"width": int(st["width"]), "height": int(st["height"]),
            "duration": float(j["format"]["duration"])}


def filter_complex_flag(ffmpeg: str) -> str:
    """`-/filter_complex <file>` exists from ffmpeg 7; older builds use -filter_complex_script."""
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-h", "long"],
                             capture_output=True, text=True).stdout
    except OSError:
        out = ""
    return "-filter_complex_script" if "filter_complex_script" in out else "-/filter_complex"


def seg_color(seg: dict) -> str:
    label = seg.get("label")
    if label == "sing":
        return COLORS.get(("sing", seg.get("role") or "unknown"), COLORS[("sing", "unknown")])
    return COLORS.get((label, None), "BBBBBB")


def seg_alpha(seg: dict) -> float:
    conf = seg.get("confidence")
    if conf is None:
        return 0.95
    conf = max(0.0, min(1.0, float(conf)))
    return round(0.15 + 0.8 * conf, 3)  # conf 0 -> 0.15, conf 1 -> 0.95


def fmt_time(t: float, decimals: int = 1) -> str:
    m, s = divmod(max(0.0, t), 60)
    if decimals == 0:
        return f"{int(m)}:{int(round(s)):02d}"
    return f"{int(m)}:{s:0{3 + decimals}.{decimals}f}"


def panel_lines(sg: dict, performers: dict, max_len: int = 110) -> tuple[str, str]:
    """Two text lines for the now-active panel."""
    parts = [sg["person"], sg["label"].upper()]
    if sg["label"] == "sing":
        parts.append(sg.get("role") or "unknown")
    l1 = " ".join(parts)
    if sg.get("confidence") is not None:
        l1 += f"  conf {float(sg['confidence']):.2f}"
    l1 += f"  on_screen:{sg.get('on_screen', '?')}"
    if sg.get("evidence"):
        l1 += f"  [{sg['evidence']}]"
    p = performers.get(sg["person"])
    if p:
        l2 = f"stage:{p.get('stage_position', '?')}  {p.get('desc', '')}"
    elif sg["person"] == "crowd":
        l2 = "audience"
    else:
        l2 = "unattributed vocals"
    if sg.get("notes"):
        l2 += f"  | {sg['notes']}"
    if len(l2) > max_len:
        l2 = l2[:max_len - 3] + "..."
    return l1, l2


# --------------------------------------------------------------------------- graph
class Graph:
    def __init__(self, font: str, font_bold: str):
        self.filters: list[str] = []
        self.font = ff_escape_value(font)
        self.font_bold = ff_escape_value(font_bold)

    @staticmethod
    def _enable(a: float | None, b: float | None) -> str:
        if a is None:
            return ""
        # half-open [a,b) so adjacent intervals never show on the same frame
        return f":enable='gte(t,{a:.3f})*lt(t,{b:.3f})'"

    def box(self, x, y, w, h, color, alpha=1.0, a=None, b=None, fill=True, thick=2):
        thick = "fill" if fill else str(thick)
        self.filters.append(
            f"drawbox=x={int(x)}:y={int(y)}:w={max(1, int(w))}:h={max(1, int(h))}"
            f":color=0x{color}@{alpha}:t={thick}{self._enable(a, b)}")

    def text(self, txt, x, y, size, color="FFFFFF", alpha=1.0, a=None, b=None,
             bold=False, border=True, box=None):
        font = self.font_bold if bold else self.font
        f = (f"drawtext=fontfile={font}:expansion=none:text={ff_escape_value(txt)}"
             f":x={x}:y={y}:fontsize={int(size)}:fontcolor=0x{color}@{alpha}")
        if border:
            f += ":borderw=2:bordercolor=0x000000@0.8"
        if box:
            f += f":box=1:boxcolor=0x{box}:boxborderw=6"
        self.filters.append(f + self._enable(a, b))

    def raw(self, f: str):
        self.filters.append(f)


def build_graph(labels: dict, W: int, H: int, start: float, end: float,
                font: str, font_bold: str) -> str:
    dur = end - start
    s = H / 720.0  # scale factor for sizes
    g = Graph(font, font_bold)

    performers = {p["id"]: p for p in labels.get("performers", [])}
    segs = sorted(labels.get("segments", []), key=lambda x: (x["start"], x["end"]))
    # window-relative, clipped segments
    wsegs = []
    for sg in segs:
        a, b = max(sg["start"], start) - start, min(sg["end"], end) - start
        if b > a:
            wsegs.append((a, b, sg))

    # ---- lanes: all performers in file order, then unknown / crowd if used
    used = {sg["person"] for sg in segs}
    lanes = [p["id"] for p in labels.get("performers", [])]
    lanes += [x for x in sorted(used) if x not in lanes and x not in ("unknown", "crowd")]
    lanes += [x for x in ("unknown", "crowd") if x in used]
    if not lanes:
        lanes = ["-"]

    # ---- timeline strip geometry
    lane_h = max(10, int(16 * s))
    lane_gap = max(2, int(3 * s))
    pad = int(8 * s)
    label_w = int(90 * s)
    axis_h = int(16 * s)
    legend_h = int(18 * s)
    strip_h = pad + legend_h + len(lanes) * (lane_h + lane_gap) + axis_h + pad
    strip_y = H - strip_h
    x0 = label_w
    x1 = W - pad
    tl_w = x1 - x0
    pxps = tl_w / dur
    lanes_y0 = strip_y + pad + legend_h
    lanes_y1 = lanes_y0 + len(lanes) * (lane_h + lane_gap)

    def tx(t):  # window time -> x pixel
        return x0 + t * pxps

    g.box(0, strip_y, W, strip_h, "000000", 0.62)
    # legend
    fs_small = int(13 * s)
    lx = x0
    for name, col in LEGEND:
        g.box(lx, strip_y + pad + int(2 * s), int(12 * s), int(12 * s), col, 0.95)
        g.text(name, lx + int(16 * s), strip_y + pad + int(1 * s), fs_small, border=False)
        lx += int(16 * s) + int(len(name) * 7.2 * s) + int(18 * s)
    g.text("faint = low confidence", lx + int(10 * s), strip_y + pad + int(1 * s),
           fs_small, color="AAAAAA", border=False)
    # lane backgrounds + labels
    for i, lane in enumerate(lanes):
        y = lanes_y0 + i * (lane_h + lane_gap)
        g.box(x0, y, tl_w, lane_h, "FFFFFF", 0.08)
        g.text(lane, pad, y + (lane_h - int(14 * s)) // 2, int(14 * s), bold=True, border=False)
    # segment bars
    for a, b, sg in wsegs:
        if sg["person"] not in lanes:
            continue
        i = lanes.index(sg["person"])
        y = lanes_y0 + i * (lane_h + lane_gap)
        xa, xb = tx(a), tx(b)
        g.box(xa, y, max(2, xb - xa), lane_h, seg_color(sg), seg_alpha(sg))
        # full-strength outline keeps the hue identifiable when the fill is faint
        g.box(xa, y, max(2, xb - xa), lane_h, seg_color(sg), 0.95, fill=False, thick=1)
    # shot cut ticks (shot starts inside the window, excluding the clip start)
    cuts = sorted({sh["start"] for sh in labels.get("shots", []) if sh["start"] > 0.05})
    wcuts = [c - start for c in cuts if start < c < end]
    tick_h = int(5 * s)
    for c in wcuts:
        x = tx(c)
        g.box(x, lanes_y0 - tick_h - 1, 1, tick_h, "FFFFFF", 0.9)
        g.box(x, lanes_y1, 1, tick_h, "FFFFFF", 0.9)
        g.box(x, lanes_y0, 1, lanes_y1 - lanes_y0, "FFFFFF", 0.25)
    # time axis labels
    step = next(st for st in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600)
                if dur / st <= 10)
    k = 0
    while k * step <= dur + 1e-6:
        x = tx(k * step)
        g.box(x, lanes_y1 + tick_h, 1, int(3 * s), "BBBBBB", 0.9)
        lab = fmt_time(start + k * step, 0 if float(start).is_integer() else 1)
        tw = len(lab) * 6 * s
        g.text(lab, int(min(max(x - tw / 2, x0), x1 - tw)),
               lanes_y1 + tick_h + int(3 * s), int(11 * s), color="BBBBBB", border=False)
        k += 1

    # ---- header (top-right)
    gen = labels.get("generator", {})
    header = (f"{labels.get('clip_id', '?')}   |   {gen.get('kind', '?')}:"
              f"{gen.get('name', '?')}   |   {fmt_time(start)}-{fmt_time(end)}")
    g.text(header, f"w-tw-{int(10 * s)}", int(10 * s), int(15 * s), color="DDDDDD",
           border=False, box="000000@0.55")

    # ---- CUT flash (top-right, under header) + brief frame flash
    for c in wcuts:
        g.box(0, 0, W, H, "FFFFFF", 0.9, a=c, b=c + 0.3, fill=False)
        g.text("CUT", f"w-tw-{int(14 * s)}", int(42 * s), int(30 * s), color="FFFF40",
               a=c, b=c + 0.3, bold=True, box="000000@0.6")

    # ---- now-active panel (top-left), per elementary interval
    bounds = sorted({0.0, dur} | {a for a, _, _ in wsegs} | {b for _, b, _ in wsegs})
    fs1, fs2 = int(17 * s), int(13 * s)
    line1_h, line2_h = int(22 * s), int(18 * s)
    px, py = int(10 * s), int(10 * s)
    order = {lane: i for i, lane in enumerate(lanes)}
    for ia in range(len(bounds) - 1):
        a, b = bounds[ia], bounds[ia + 1]
        if b - a < 1e-3:
            continue
        mid = (a + b) / 2
        active = [sg for sa, sb, sg in wsegs if sa <= mid < sb]
        if not active:
            g.text("no vocals", px + int(6 * s), py + int(6 * s), int(14 * s),
                   color="999999", alpha=0.8, a=a, b=b, border=False, box="000000@0.35")
            continue
        active.sort(key=lambda x: (order.get(x["person"], 99), x["label"]))
        lines = [panel_lines(sg, performers) for sg in active]
        panel_h = len(active) * (line1_h + line2_h) + int(10 * s)
        # rough Arial width estimate: bold ~0.6 em, regular ~0.5 em per char
        text_w = max(max(len(l1) * 0.6 * fs1, len(l2) * 0.5 * fs2) for l1, l2 in lines)
        panel_w = min(W - 2 * px, int(text_w + 30 * s))
        g.box(px, py, panel_w, panel_h, "000000", 0.55, a=a, b=b)
        y = py + int(6 * s)
        for sg, (l1, l2) in zip(active, lines):
            col = seg_color(sg)
            g.box(px + int(4 * s), y + int(2 * s), int(6 * s), line1_h + line2_h - int(6 * s),
                  col, seg_alpha(sg), a=a, b=b)
            conf = sg.get("confidence")
            ta = 1.0 if conf is None else round(0.55 + 0.45 * max(0.0, min(1.0, float(conf))), 3)
            g.text(l1, px + int(16 * s), y, fs1, color=col, alpha=ta, a=a, b=b, bold=True)
            g.text(l2, px + int(16 * s), y + line1_h, fs2, color="E0E0E0", alpha=ta, a=a, b=b)
            y += line1_h + line2_h

    # ---- assemble: static chain, then moving playhead via overlay of a color source
    ph_w = max(2, int(2 * s))
    ph_y = lanes_y0 - int(4 * s)
    ph_h = lanes_y1 - lanes_y0 + int(8 * s)
    chain = "[0:v]" + ",\n".join(g.filters) + "[base];\n"
    chain += f"color=c=0xFF3030:s={ph_w}x{ph_h}:d={dur:.3f}[ph];\n"
    chain += (f"[base][ph]overlay=x='{x0}+t*{pxps:.6f}-{ph_w // 2}':y={ph_y}"
              f":eof_action=pass,format=yuv420p[vout]")
    return chain


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Overlay vocal labels on a video clip.")
    ap.add_argument("video")
    ap.add_argument("labels")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="window start (s, clip time)")
    ap.add_argument("--end", type=float, default=None, help="window end (s, clip time)")
    ap.add_argument("--ffmpeg-dir", default=DEFAULT_FFMPEG_DIR)
    ap.add_argument("--font", default=DEFAULT_FONT)
    ap.add_argument("--font-bold", default=DEFAULT_FONT_BOLD)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--keep-graph", action="store_true",
                    help="keep the generated filtergraph script next to the output")
    args = ap.parse_args(argv)

    if args.video.endswith(".part"):
        sys.exit("error: refusing to read a partial download (.part)")
    ffmpeg = find_tool("ffmpeg", args.ffmpeg_dir)
    ffprobe = find_tool("ffprobe", args.ffmpeg_dir)

    with open(args.labels, encoding="utf-8") as f:
        labels = json.load(f)
    info = probe(ffprobe, args.video)
    vdur = info["duration"]
    start = max(0.0, args.start)
    end = min(args.end if args.end is not None else vdur, vdur)
    if end <= start:
        sys.exit(f"error: empty window start={start} end={end} (video {vdur:.2f}s)")
    ldur = labels.get("video", {}).get("duration_s")
    if ldur and abs(ldur - vdur) > 1.0:
        print(f"warning: labels duration_s={ldur} differs from video duration {vdur:.2f}",
              file=sys.stderr)

    font_bold = args.font_bold if os.path.isfile(args.font_bold) else args.font
    graph = build_graph(labels, info["width"], info["height"], start, end,
                        args.font, font_bold)
    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    graph_path = out + ".filtergraph.txt"
    with open(graph_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(graph)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-stats", "-y",
           "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", args.video,
           filter_complex_flag(ffmpeg), graph_path,
           "-map", "[vout]", "-map", "0:a?",
           "-c:v", "libx264", "-crf", str(args.crf), "-preset", args.preset,
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
    print(f"rendering {end - start:.1f}s -> {out} "
          f"({graph.count('drawbox')} drawbox, {graph.count('drawtext')} drawtext)")
    rc = subprocess.run(cmd).returncode
    if not args.keep_graph and rc == 0:
        os.remove(graph_path)
    if rc != 0:
        print(f"ffmpeg failed (exit {rc}); filtergraph kept at {graph_path}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
