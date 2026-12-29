import av
import numpy as np
import pytest


@pytest.fixture
def tone():
    def make(seconds, rate=24000, hz=440.0):
        t = np.arange(int(seconds * rate)) / rate
        return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)

    return make


@pytest.fixture
def write(tmp_path):
    """Encode a mono signal with PyAV. The container comes from the file name."""

    def make(name, x, rate=24000, layout="mono", video=False):
        path = tmp_path / name
        codec = {".wav": "pcm_s16le", ".mp3": "libmp3lame", ".mp4": "aac"}[path.suffix]
        with av.open(str(path), "w") as out:
            picture = out.add_stream("mpeg4", rate=5) if video else None
            if picture:
                picture.width = picture.height = 64
            stream = out.add_stream(codec, rate=rate, layout=layout)
            channels = len(stream.layout.channels)
            data = (np.clip(np.repeat(x, channels), -1, 1) * 32767).astype(np.int16)
            resampler = av.AudioResampler(format=stream.format, layout=layout, rate=rate, frame_size=stream.frame_size)
            frames = []
            for at in range(0, len(x), 4096):
                frame = av.AudioFrame.from_ndarray(
                    data[None, at * channels : (at + 4096) * channels], format="s16", layout=layout
                )
                frame.sample_rate = rate
                frame.pts = at
                frames += resampler.resample(frame)
            for frame in frames + resampler.resample(None):
                out.mux(stream.encode(frame))
            out.mux(stream.encode(None))
            if picture:
                for _ in range(max(1, int(len(x) / rate * 5))):
                    out.mux(picture.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "rgb24")))
                out.mux(picture.encode(None))
        return path

    return make
