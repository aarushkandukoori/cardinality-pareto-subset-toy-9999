"""Tiny dependency-free plotting helpers that write grayscale PNG files.

Standard library only (zlib + struct), so the demo runs on a bare Python 3
install. Includes a built-in 5x7 bitmap font (upper-case letters, digits and a
few symbols). Text is drawn in upper case.
"""

import math
import struct
import zlib

GLYPH_W, GLYPH_H = 5, 7

# Each glyph is 7 rows, top to bottom; bit 4 is the leftmost pixel.
_FONT = {
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    " ": (0, 0, 0, 0, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0x0C, 0x0C),
    ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08),
    "=": (0, 0, 0x1F, 0, 0x1F, 0, 0),
    "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "/": (0, 0x01, 0x02, 0x04, 0x08, 0x10, 0),
    ":": (0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0),
}


def text_width(s, scale=2):
    return (len(s) * (GLYPH_W + 1) - 1) * scale


class Canvas:
    """Grayscale pixel canvas (0 = black, 255 = white). Darker marks win on overlap."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.px = bytearray(b"\xff" * (width * height))
        self.clip = None  # optional (left, top, right, bottom) in pixels

    def _block(self, x0, y0, size, g):
        cl, ct, cr, cb = 0, 0, self.w - 1, self.h - 1
        if self.clip is not None:
            cl, ct = max(cl, self.clip[0]), max(ct, self.clip[1])
            cr, cb = min(cr, self.clip[2]), min(cb, self.clip[3])
        for yy in range(max(y0, ct), min(y0 + size - 1, cb) + 1):
            row = yy * self.w
            for xx in range(max(x0, cl), min(x0 + size - 1, cr) + 1):
                if g < self.px[row + xx]:
                    self.px[row + xx] = g

    def dot(self, x, y, g, size=1):
        x0 = int(math.floor(x - size / 2.0 + 0.5))
        y0 = int(math.floor(y - size / 2.0 + 0.5))
        self._block(x0, y0, size, g)

    def fill_rect(self, l, t, r, b, g):
        """Set a rectangle to gray g (overwrites, used for legend backgrounds)."""
        for yy in range(max(t, 0), min(b, self.h - 1) + 1):
            row = yy * self.w
            for xx in range(max(l, 0), min(r, self.w - 1) + 1):
                self.px[row + xx] = g

    def polyline(self, pts, g, width=1, dash=None):
        """Draw connected segments; dash=(on, off) in pixels gives a dashed line."""
        dist = 0.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            steps = max(1, int(math.ceil(L * 2)))
            for k in range(steps + 1):
                t = k / steps
                if dash is not None and (dist + t * L) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                self.dot(x0 + t * (x1 - x0), y0 + t * (y1 - y0), g, width)
            dist += L

    def circle(self, cx, cy, r, g):
        for yy in range(int(cy - r) - 1, int(cy + r) + 2):
            for xx in range(int(cx - r) - 1, int(cx + r) + 2):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r:
                    self._block(xx, yy, 1, g)

    def marker(self, cx, cy, kind, g):
        if kind == "x":
            self.polyline([(cx - 5, cy - 5), (cx + 5, cy + 5)], g, 2)
            self.polyline([(cx - 5, cy + 5), (cx + 5, cy - 5)], g, 2)
        elif kind == "o":
            self.circle(cx, cy, 5, g)
        elif kind == "s":
            h = 9
            self.polyline([(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h),
                           (cx - h, cy + h), (cx - h, cy - h)], g, 2)

    def text(self, x, y, s, g=0, scale=2, vertical=False):
        """Draw text with top-left at (x, y); vertical text reads bottom to top from (x, y)."""
        for ci, ch in enumerate(s.upper()):
            rows = _FONT.get(ch, _FONT[" "])
            for r, bits in enumerate(rows):
                for c in range(GLYPH_W):
                    if bits & (1 << (GLYPH_W - 1 - c)):
                        u = (ci * (GLYPH_W + 1) + c) * scale
                        v = r * scale
                        if vertical:
                            self._block(x + v, y - u - scale + 1, scale, g)
                        else:
                            self._block(x + u, y + v, scale, g)

    def text_centered(self, cx, y, s, g=0, scale=2):
        self.text(int(cx - text_width(s, scale) / 2), y, s, g, scale)

    def save(self, path):
        w, h = self.w, self.h
        raw = bytearray()
        for yy in range(h):
            raw.append(0)  # filter type: none
            raw += self.px[yy * w:(yy + 1) * w]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """A rectangular plot area on a Canvas with linear or log-x data mapping."""

    def __init__(self, cv, box, xlim, ylim, logx=False):
        self.cv, self.box, self.xlim, self.ylim, self.logx = cv, box, xlim, ylim, logx

    def _fx(self, x):
        lo, hi = self.xlim
        if self.logx:
            x, lo, hi = math.log10(x), math.log10(lo), math.log10(hi)
        l, _, r, _ = self.box
        return l + (x - lo) / (hi - lo) * (r - l)

    def _fy(self, y):
        _, t, _, b = self.box
        lo, hi = self.ylim
        return b - (y - lo) / (hi - lo) * (b - t)

    def to_px(self, x, y):
        return self._fx(x), self._fy(y)

    def plot(self, pts, g, width=2, dash=None):
        self.cv.clip = self.box
        self.cv.polyline([self.to_px(x, y) for x, y in pts], g, width, dash)
        self.cv.clip = None

    def markers(self, pts, kind, g):
        self.cv.clip = self.box
        for x, y in pts:
            px, py = self.to_px(x, y)
            self.cv.marker(px, py, kind, g)
        self.cv.clip = None

    def hline(self, y, g, width=1):
        l, _, r, _ = self.box
        py = self._fy(y)
        self.cv.polyline([(l, py), (r, py)], g, width)

    def frame(self):
        l, t, r, b = self.box
        self.cv.polyline([(l, t), (r, t), (r, b), (l, b), (l, t)], 0, 2)

    def xticks(self, values, labels):
        _, _, _, b = self.box
        for v, s in zip(values, labels):
            px = self._fx(v)
            self.cv.polyline([(px, b), (px, b - 7)], 0, 2)
            self.cv.text_centered(px, b + 10, s)

    def yticks(self, values, labels):
        l, _, _, _ = self.box
        for v, s in zip(values, labels):
            py = self._fy(v)
            self.cv.polyline([(l, py), (l + 7, py)], 0, 2)
            self.cv.text(int(l - 10 - text_width(s)), int(py - GLYPH_H), s)

    def xlabel(self, s):
        l, _, r, b = self.box
        self.cv.text_centered((l + r) / 2, b + 38, s)

    def ylabel(self, s):
        l, t, _, b = self.box
        self.cv.text(l - 78, int((t + b) / 2 + text_width(s) / 2), s, vertical=True)

    def title(self, s):
        l, t, r, _ = self.box
        self.cv.text_centered((l + r) / 2, t - 26, s)

    def legend(self, entries, corner):
        """entries: list of (kind, gray, dash, label); kind is 'line', 'x', 'o' or 's'."""
        l, t, r, b = self.box
        row_h = 24
        w = max(text_width(e[3]) for e in entries) + 76
        h = len(entries) * row_h + 12
        x0 = l + 12 if corner == "lower left" else r - 12 - w
        y0 = b - 12 - h
        self.cv.fill_rect(x0, y0, x0 + w, y0 + h, 255)
        self.cv.polyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)], 120, 1)
        for i, (kind, g, dash, label) in enumerate(entries):
            cy = y0 + 6 + i * row_h + row_h / 2
            if kind == "line":
                self.cv.polyline([(x0 + 10, cy), (x0 + 54, cy)], g, 3, dash)
            else:
                self.cv.marker(x0 + 32, cy, kind, g)
            self.cv.text(x0 + 64, int(cy - GLYPH_H), label)
