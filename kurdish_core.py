# -*- coding: utf-8 -*-
"""
kurdish_core.py - the Qt-free part of the Kurdish game-text translator.

It holds: config helpers, OCR wrapper (RapidOCR), translator wrapper
(Google Translate through deep-translator, Sorani Kurdish = "ckb"),
and the logic that decides when a piece of on-screen text is stable
enough to be translated.

Quick self-test on a screenshot (no game needed):
    python kurdish_core.py --ocr-test screenshot.png
    python kurdish_core.py --ocr-test screenshot.png --crop 375,510,500,160 --translate
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "kurdish_overlay_config.json"

DEFAULT_CONFIG = {
    # Each region is in physical screen pixels: {"x": .., "y": .., "w": .., "h": ..}
    "regions": [],
    "interval_ms": 500,
    "min_confidence": 0.6,
    "source_lang": "en",
    "target_lang": "ckb",  # Kurdish (Sorani)
    "overlay_opacity": 0.85,
    "subtitle_only": True,  # read only the centred subtitle block, ignore HUD / menus / item names
    "font_px": 30,  # biggest font size of the Kurdish overlay text
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg: dict) -> None:
    try:
        CONFIG_PATH.write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


# ---------------------------------------------------------------- text helpers

def clean_text(text: str) -> str:
    return " ".join(text.split())


_SENTENCE_GLUE = re.compile(r"([a-z][.!?,:;])([A-Z])")
_WORDNINJA = None


def _wordninja():
    global _WORDNINJA
    if _WORDNINJA is None:
        try:
            import wordninja

            _WORDNINJA = (wordninja, wordninja.DEFAULT_LANGUAGE_MODEL._wordcost)
        except Exception:  # optional helper: skip it if missing
            _WORDNINJA = False
    return _WORDNINJA


def fix_spacing(text: str) -> str:
    """OCR sometimes glues words together ("vehicle.Use", "tocheckif").
    Put the spaces back so the translation makes sense."""
    text = _SENTENCE_GLUE.sub(r"\1 \2", text)
    helper = _wordninja()
    if not helper:
        return text
    wn, vocab = helper
    out = []
    for token in text.split(" "):
        core = token.strip(".,!?:;\"")
        low = core.lower()
        if len(low) >= 8 and low.replace("'", "").isalpha() and low not in vocab:
            parts = wn.split(core)
            ok = len(parts) >= 2 and all(
                p.lower() in vocab and (len(p) > 1 or p.lower() in ("a", "i")) for p in parts
            )
            if ok:
                token = token.replace(core, " ".join(parts))
        out.append(token)
    return clean_text(" ".join(out))


def latin_ratio(text: str) -> float:
    """Share of Latin letters among all letters (0..1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    latin = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return latin / len(letters)


def similar(a: str, b: str, threshold: float = 0.85) -> bool:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


# ------------------------------------------------------------------------- OCR

def _limit_ocr_threads(n: int = 2) -> None:
    """Let the OCR use at most n CPU threads, so it never takes the whole CPU."""
    try:
        import rapidocr_onnxruntime.utils as ru

        if getattr(ru, "_kurdish_patched", False):
            return
        original = ru.SessionOptions

        def limited():
            options = original()
            options.intra_op_num_threads = n
            options.inter_op_num_threads = 1
            return options

        ru.SessionOptions = limited
        ru._kurdish_patched = True
    except Exception:  # not critical: just run with the default threads
        pass


class Ocr:
    def __init__(self, min_conf: float = 0.6, threads: int = 2):
        from rapidocr_onnxruntime import RapidOCR

        _limit_ocr_threads(threads)
        try:
            # The default settings enlarge every image until its short side is
            # 736 px, which is very slow. Game text is already big enough, so we
            # only shrink very large images, and we skip the 180-degree check.
            self.engine = RapidOCR(
                det_model_path=None,
                det_limit_side_len=960,
                det_limit_type="max",
                use_angle_cls=False,
            )
        except Exception:
            self.engine = RapidOCR()
        self.min_conf = min_conf
        self.last_bbox = None  # (x, y, w, h) of the text found by the last read()
        self.subtitle_only = True

    @staticmethod
    def _pick_subtitle(rows: list, width: float) -> list:
        """Keep only the subtitle: a block of neighbouring, centred lines that
        all have the same text height. HUD numbers, menus, item names at the
        sides and tiny labels are dropped."""
        info = []
        for r in rows:
            y1 = min(i["y1"] for i in r)
            y2 = max(i["y2"] for i in r)
            info.append(
                {
                    "items": r,
                    "mid": (min(i["x"] for i in r) + max(i["x2"] for i in r)) / 2,
                    "y1": y1,
                    "y2": y2,
                    "h": max(y2 - y1, 1),
                    "chars": sum(len(i["text"]) for i in r),
                }
            )
        # 1) the line must sit around the middle of the region
        info = [r for r in info if abs(r["mid"] - width / 2) <= width * 0.25]
        # 2) join lines that are close together and have a similar height
        blocks: list[list[dict]] = []
        for r in info:
            if blocks:
                last = blocks[-1][-1]
                gap = r["y1"] - last["y2"]
                if gap < max(last["h"], r["h"]) and 0.6 <= r["h"] / last["h"] <= 1.6:
                    blocks[-1].append(r)
                    continue
            blocks.append([r])
        if not blocks:
            return []
        # 3) the block with the most letters is the subtitle (the lower one wins a tie)
        best = max(blocks, key=lambda b: (sum(r["chars"] for r in b), b[-1]["y2"]))
        return [r["items"] for r in best]

    def read(self, rgb: np.ndarray) -> str:
        """Return the text found in an RGB image, rows top to bottom."""
        self.last_bbox = None
        scale = 1.0
        if rgb.shape[0] < 300:  # small crops read better (and keep word gaps) when enlarged
            scale = min(3.0, 300 / rgb.shape[0])
            img = Image.fromarray(rgb)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            rgb = np.asarray(img)
        result, _ = self.engine(rgb)
        if not result:
            return ""
        items = []
        for box, text, score in result:
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 1.0
            if score < self.min_conf:
                continue
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append(
                {
                    "x": min(xs),
                    "yc": (min(ys) + max(ys)) / 2,
                    "h": max(ys) - min(ys),
                    "x2": max(xs),
                    "y1": min(ys),
                    "y2": max(ys),
                    "text": text,
                }
            )
        if not items:
            return ""
        items.sort(key=lambda i: i["yc"])
        rows: list[list[dict]] = []
        for it in items:
            if rows and abs(it["yc"] - rows[-1][-1]["yc"]) < max(it["h"], 1) * 0.5:
                rows[-1].append(it)
            else:
                rows.append([it])
        if self.subtitle_only:
            rows = self._pick_subtitle(rows, rgb.shape[1])
            if not rows:
                return ""
        flat = [i for r in rows for i in r]
        x1 = min(i["x"] for i in flat)
        y1 = min(i["y1"] for i in flat)
        x2 = max(i["x2"] for i in flat)
        y2 = max(i["y2"] for i in flat)
        self.last_bbox = (int(x1 / scale), int(y1 / scale), int((x2 - x1) / scale), int((y2 - y1) / scale))
        lines = [" ".join(i["text"] for i in sorted(r, key=lambda i: i["x"])) for r in rows]
        return fix_spacing(clean_text(" ".join(lines)))


# ------------------------------------------------------------------ translator

class TranslationError(Exception):
    """Every translation provider failed (no internet, or rate-limited)."""


_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


class Translator:
    """
    Translates through several free services, one after another:
      1. Google Translate (deep-translator)
      2. Google Translate, second endpoint
      3. Microsoft Edge translator
    A service that fails is left alone for REST seconds, and requests are
    spaced at least MIN_GAP seconds apart, so we never hammer a server.
    """

    MIN_GAP = 1.2
    REST = 30.0

    def __init__(self, source: str = "en", target: str = "ckb"):
        self.source = source
        self.target = target
        self.cache: dict[str, str] = {}
        self.last_provider = ""
        self._gt = None
        self._edge_token = None
        self._edge_token_time = 0.0
        self._last_call = 0.0
        self._rest_until: dict[str, float] = {}
        self.providers = [
            ("google", self._google),
            ("google-2", self._google_gtx),
            ("edge", self._edge),
        ]

    # -- providers
    def _google(self, text: str) -> str:
        if self._gt is None:
            from deep_translator import GoogleTranslator

            self._gt = GoogleTranslator(source=self.source, target=self.target)
        return self._gt.translate(text)

    def _google_gtx(self, text: str) -> str:
        import requests

        r = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": self.source, "tl": self.target, "dt": "t", "q": text},
            headers=_UA,
            timeout=8,
        )
        r.raise_for_status()
        return "".join(seg[0] for seg in r.json()[0] if seg and seg[0])

    def _edge(self, text: str) -> str:
        import requests

        if not self._edge_token or time.time() - self._edge_token_time > 500:
            r = requests.get("https://edge.microsoft.com/translate/auth", headers=_UA, timeout=8)
            r.raise_for_status()
            self._edge_token = r.text.strip()
            self._edge_token_time = time.time()
        try:
            r = requests.post(
                "https://api.cognitive.microsofttranslator.com/translate",
                params={"api-version": "3.0", "from": self.source, "to": self.target},
                headers={**_UA, "Authorization": "Bearer " + self._edge_token},
                json=[{"Text": text}],
                timeout=8,
            )
            r.raise_for_status()
        except Exception:
            self._edge_token = None  # fetch a fresh token next time
            raise
        return r.json()[0]["translations"][0]["text"]

    # -- public
    def translate(self, text: str) -> str:
        key = text.strip()
        if key in self.cache:
            return self.cache[key]
        wait = self.MIN_GAP - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()
        errors = []
        for name, fn in self.providers:
            if self._rest_until.get(name, 0) > time.time():
                continue
            try:
                out = fn(key)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name}: {str(exc).strip()[:70]}")
                self._rest_until[name] = time.time() + self.REST
                continue
            if out and out.strip():
                self.last_provider = name
                if len(self.cache) > 500:
                    self.cache.clear()
                self.cache[key] = out
                return out
        raise TranslationError(" | ".join(errors) or "all services are resting")


# ---------------------------------------------------------------- stabilising

class RegionTracker:
    """
    Decides when text in one screen region should be translated or hidden.

    - A text must be read identically (roughly) `stable_needed` times in a row
      before it is translated, so half-faded or noisy reads are ignored.
    - After `miss_limit` empty reads in a row the overlay is hidden.
    - The text counts as "shown" only after commit(), so a failed translation
      is retried on the next cycle.
    """

    def __init__(self, stable_needed: int = 2, miss_limit: int = 3):
        self.stable_needed = stable_needed
        self.miss_limit = miss_limit
        self.shown: str | None = None
        self.candidate: str | None = None
        self.count = 0
        self.misses = 0
        self.prev_small = None  # tiny copy of the last frame that was read with OCR
        self.prev_text = ""
        self.prev_bbox = None  # where that text sits inside the region

    def feed(self, text: str):
        if not text:
            self.misses += 1
            self.candidate, self.count = None, 0
            if self.shown is not None and self.misses >= self.miss_limit:
                self.shown = None
                return "hide", None
            return None, None
        self.misses = 0
        if self.shown is not None and similar(text, self.shown):
            self.candidate, self.count = None, 0
            return None, None
        if self.candidate is not None and similar(text, self.candidate):
            self.count += 1
            self.candidate = text
        else:
            self.candidate, self.count = text, 1
        if self.count >= self.stable_needed:
            return "translate", self.candidate
        return None, None

    def commit(self, text: str) -> None:
        self.shown = text
        self.candidate, self.count = None, 0


def process_frame(rgb: np.ndarray, tracker: RegionTracker, ocr, translator):
    """
    One OCR cycle for one region.
    Returns ("show", english, kurdish, bbox), ("hide", None, None, None) or (None, None, None, None).
    bbox = (x, y, w, h) of the English text inside the region.
    """
    small = rgb[::4, ::4].astype(np.int16).sum(axis=2) // 3
    prev = tracker.prev_small
    if prev is not None and prev.shape == small.shape and np.abs(small - prev).mean() < 1.5:
        # The picture is the same as last time: reuse the last result, no OCR needed.
        text = tracker.prev_text
    else:
        text = ocr.read(rgb)
        bbox = getattr(ocr, "last_bbox", None)
        if len(text) < 3 or latin_ratio(text) < 0.6:
            # Too short, or not English-looking (this also ignores our own
            # Kurdish overlay if it ever gets captured).
            text, bbox = "", None
        tracker.prev_small, tracker.prev_text, tracker.prev_bbox = small, text, bbox
    action, value = tracker.feed(text)
    if action == "translate":
        try:
            kurdish = translator.translate(value)
        except TranslationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(str(exc)) from exc
        tracker.commit(value)
        return "show", value, kurdish, tracker.prev_bbox
    if action == "hide":
        return "hide", None, None, None
    return None, None, None, None


# ------------------------------------------------------------------------ CLI

def _cli() -> None:
    ap = argparse.ArgumentParser(description="Test OCR (and translation) on an image file.")
    ap.add_argument("--ocr-test", metavar="IMAGE", required=True)
    ap.add_argument("--crop", metavar="X,Y,W,H", help="only read this part of the image")
    ap.add_argument("--all-text", action="store_true", help="do not filter: read every text in the image")
    ap.add_argument("--translate", action="store_true", help="also translate to Kurdish (needs internet)")
    args = ap.parse_args()

    img = Image.open(args.ocr_test).convert("RGB")
    if args.crop:
        x, y, w, h = (int(v) for v in args.crop.split(","))
        img = img.crop((x, y, x + w, y + h))
    ocr = Ocr()
    ocr.subtitle_only = not args.all_text
    text = ocr.read(np.asarray(img))
    print("OCR :", text or "(nothing found)")
    if args.translate and text:
        print("CKB :", Translator().translate(text))


if __name__ == "__main__":
    _cli()
