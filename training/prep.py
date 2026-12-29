"""Turn the downloads into two flat int16 files (24 kHz mono) plus an index with beats and splits."""
import bz2, collections, csv, io, json, os, subprocess, sys, tarfile, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zlib import crc32

import numpy as np
import soundfile as sf

from faults import SR

DATA = Path(os.environ.get("WINCE_DATA", "~/work/wince")).expanduser()
DL = DATA / "dl"


FMA = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"


class Remote(io.RawIOBase):
    """A file on a web server, read in pieces. Enough for zipfile to find what is where in 93 GB."""

    def __init__(self, url):
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    seekable = readable = lambda self: True
    tell = lambda self: self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def fetch(self, a, n):
        for left in (4, 3, 2, 1, 0):
            try:
                ask = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{min(a + n, self.size) - 1}"})
                with urllib.request.urlopen(ask, timeout=60) as r:
                    return r.read()
            except OSError:
                if not left:
                    raise

    def readinto(self, b):
        got = self.fetch(self.at, len(b)) if self.at < self.size else b""
        b[: len(got)] = got
        self.at += len(got)
        return len(got)


def download(keep):
    """Only the songs we may use, about 5 GB instead of 93."""
    (DL / "fma").mkdir(parents=True, exist_ok=True)
    web = Remote(FMA)
    with zipfile.ZipFile(io.BufferedReader(web, 1 << 22)) as z:
        parts = {int(Path(i.filename).stem): i for i in z.infolist() if i.filename.endswith(".mp3")}

    def one(k):
        i, f = parts.get(k), DL / f"fma/{k}.mp3"
        if i is None or f.exists():
            return
        raw = web.fetch(i.header_offset, 30 + 1024 + i.compress_size)
        a = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
        raw = bz2.decompress(raw[a : a + i.compress_size])
        assert crc32(raw) == i.CRC, f"track {k} arrived damaged"
        f.with_suffix(".part").write_bytes(raw)
        f.with_suffix(".part").rename(f)

    with ThreadPoolExecutor(8) as ex:
        for n, _ in enumerate(ex.map(one, keep)):
            if n % 1000 == 0:
                print("songs", n, "of", len(keep), flush=True)


def open_licence(text):
    """No NC, no ND, no old recordings with leftover rights. Share-alike songs are kept for testing only, never for training."""
    t = text.lower()
    ok = "attribution" in t or "public domain" in t or "cc0" in t
    return ok and not any(w in t for w in ("noncommercial", "non-commercial", "noderiv", "no deriv", "no-deriv", "common law"))


def music():
    with zipfile.ZipFile(DL / "fma_metadata.zip") as z:
        rows = list(csv.reader(io.TextIOWrapper(z.open("fma_metadata/tracks.csv"), "utf-8")))
    top, sub = rows[0], rows[1]
    col = {f"{a}.{b}": i for i, (a, b) in enumerate(zip(top, sub))}
    meta = {int(r[0]): r for r in rows[3:]}
    lic, art = col["track.license"], col["artist.id"]
    free = {r[art] for r in meta.values() if open_licence(r[lic]) and "share" not in r[lic].lower()}

    def split(r):                                            # one artist never sits in two splits
        h = crc32(r[art].encode())
        if "share" in r[lic].lower():
            return None if r[art] in free else "test" if h % 2 else "val"
        return {0: "val", 1: "test"}.get(h % 10, "train")

    keep, songs = [], collections.Counter()
    for k, r in meta.items():
        if open_licence(r[lic]) and split(r) and songs[r[art]] < 40:      # a few artists have hundreds of songs
            songs[r[art]] += 1
            keep.append(k)
    print(f"{len(keep)} of {len(meta)} songs have an open licence", flush=True)
    download(keep)

    def decode(k):
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(DL / f"fma/{k}.mp3"), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True)
        return k, np.frombuffer(p.stdout, np.int16)

    items = []
    with ThreadPoolExecutor(12) as ex, open(DATA / "music.i16", "wb") as out:
        at = 0
        for k, x in ex.map(decode, keep):
            if len(x) < 25 * SR or np.sqrt(np.mean((x / 32768.0) ** 2)) < 0.01:
                continue
            r = meta[k]
            items.append(dict(id=k, at=at, n=len(x), split=split(r), licence=r[lic], artist=r[col["artist.name"]],
                              title=r[col["track.title"]], genre=r[col["track.genre_top"]]))
            x.tofile(out)
            at += len(x)
    return items


def beats(items):
    import torch
    from beat_this.inference import Audio2Beats
    find = Audio2Beats(checkpoint_path="final0", device="cuda")
    flat = np.memmap(DATA / "music.i16", np.int16, "r")
    # 40 log-spaced sine and cosine pairs are enough to see when something starts
    t = np.arange(1024) / SR
    dft = (np.hanning(1024)[:, None] * np.exp(-2j * np.pi * np.geomspace(60, 9000, 40) * t[:, None]) / 512).astype(np.complex64)

    def one(it):
        x = flat[it["at"] : it["at"] + it["n"]].astype(np.float32) / 32768
        with torch.inference_mode():
            b, _ = find(x, SR)
        d = np.diff(b)
        # steady: enough beats, nearly all evenly spaced (the tracker itself is only exact to 20 ms) ...
        even = len(b) > 24 and np.mean(abs(d - np.median(d)) < 0.03 + 0.02 * np.median(d)) > 0.95
        # ... and you can hear them: more happens on the beat than between beats
        spec = np.log1p(100 * np.abs(np.lib.stride_tricks.sliding_window_view(x, 1024)[::480] @ dft))
        rise = np.maximum(np.diff(spec, axis=0), 0).sum(1)
        at = np.clip((np.array(b) * SR / 480 - 1).astype(int), 1, len(rise) - 2)
        it["punch"] = round(float(np.mean([rise[i - 1 : i + 2].max() for i in at]) / (rise.mean() + 1e-9)), 2) if len(b) else 0
        it["steady"] = bool(even and it["punch"] > 1.8)
        it["beats"] = [round(float(t), 3) for t in b]

    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(one, items)):
            if k % 500 == 0:
                print("beats", k, flush=True)


def speech():
    """LibriTTS-R is restored and clean, LibriTTS "other" is the raw, noisier kind, Thorsten is German."""
    import soxr
    parts = [("train_clean_100.tar.gz", "train"), ("dev-other.tar.gz", "train"), ("thorsten-de_v02.tgz", "train"),
             ("dev_clean.tar.gz", "val"), ("test_clean.tar.gz", "test"), ("test-other.tar.gz", "test")]
    items, at = [], 0
    with open(DATA / "speech.i16", "wb") as out:
        for name, split in parts:
            with tarfile.open(DL / name) as t:
                german = name.startswith("thorsten")
                for k, m in enumerate(m for m in t if m.name.endswith(".wav")):
                    if german and k >= 3000:                  # one speaker is enough of him
                        break
                    x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="int16")
                    if sr != SR:
                        x = soxr.resample(x, sr, SR)
                    x.tofile(out)
                    items.append(dict(at=at, n=len(x), split=split, speaker="thorsten" if german else Path(m.name).name.split("_")[0]))
                    at += len(x)
            print(name, len(items), f"{at / SR / 3600:.1f} h", flush=True)
    return items


if __name__ == "__main__":
    if "music" in sys.argv[1:]:
        m = music()
        beats(m)
        (DATA / "music.json").write_text(json.dumps(m))
        for s in ("train", "val", "test"):
            t = [i for i in m if i["split"] == s]
            print(s, len(t), "tracks,", sum(i["steady"] for i in t), "steady, punch", np.percentile([i["punch"] for i in t], [10, 50, 90]))
    if "speech" in sys.argv[1:]:
        (DATA / "speech.json").write_text(json.dumps(speech()))
