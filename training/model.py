import torch
from torch import nn

from faults import FAULTS, HOP, SR

MELS = 96


def mel_bank(n_fft=1024, lo=30, hi=SR / 2):
    to_mel = lambda f: 2595 * torch.log10(1 + torch.as_tensor(f, dtype=torch.float64) / 700)
    edges = 700 * (10 ** (torch.linspace(float(to_mel(lo)), float(to_mel(hi)), MELS + 2, dtype=torch.float64) / 2595) - 1)
    f = torch.linspace(0, SR / 2, n_fft // 2 + 1, dtype=torch.float64)
    up = (f[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f[None]) / (edges[2:] - edges[1:-1])[:, None]
    bank = torch.minimum(up, down).clamp(min=0)
    return (bank / bank.sum(1, keepdim=True).clamp(min=1e-9)).float()


class Seam(nn.Module):
    """Does the rhythm before a moment line up with the rhythm after it?

    For every moment and every time gap up to 2 s: how alike are two sounds that far apart, if
    the moment lies between them, and if both lie on the same side? In steady music all three
    agree. After an off-beat cut the pairs across the seam peak at the wrong gaps.
    """

    def __init__(self, width, frames=600, gaps=100, reach=200, bands=16):
        super().__init__()
        self.bands, self.gaps = bands, gaps
        t, g = torch.arange(frames)[:, None], torch.arange(1, gaps + 1)[None]
        inside = lambda i: i.expand(frames, gaps).clamp(0, frames)
        # pairs (u, u + gap) summed between two rows of a running total: across the seam, before it, after it
        spans = [(inside(a), inside(b)) for a, b in ((t - g, t), (t - reach, t - g), (t, t + reach - g))]
        self.register_buffer("rows", torch.stack([torch.stack(s) for s in spans]), persistent=False)
        self.register_buffer("count", torch.stack([(b - a).clamp(min=1).float() for a, b in spans]), persistent=False)
        self.pick = nn.Linear(width, bands)
        self.look = nn.Sequential(
            nn.Conv2d(6, 32, (3, 5), padding=(1, 2)), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(32, 48, (3, 5), padding=(1, 2)), nn.BatchNorm2d(48), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(48, 64, (3, 5), padding=(1, 2)), nn.BatchNorm2d(64), nn.GELU())
        self.out = nn.Linear(128, width)

    def pairs(self, e):
        e = (e - e.mean(1, keepdim=True)) / (e.std(1, keepdim=True) + 1e-3) / self.bands**0.5
        gap = torch.arange(self.gaps, device=e.device)
        later = nn.functional.pad(e, (0, 0, 0, self.gaps))[:, torch.arange(e.shape[1], device=e.device)[:, None] + gap + 1]
        alike = (later @ e[..., None])[..., 0]                                     # [batch, time, gap]
        total = nn.functional.pad(alike.cumsum(1), (0, 0, 1, 0))
        return torch.stack([total[:, b, gap] - total[:, a, gap] for a, b in self.rows], 1) / self.count

    def forward(self, h, m):
        # what starts right now, in 16 bands of the plain spectrogram, plus 16 learned views of it
        rise = nn.functional.pad((m[..., 1:] - m[..., :-1]).clamp(min=0), (1, 0))
        rise = nn.functional.avg_pool2d(rise[:, None], (MELS // self.bands, 2))[:, 0].transpose(1, 2)
        with torch.autocast(h.device.type, enabled=False):
            maps = torch.cat([self.pairs(rise.float()), self.pairs(self.pick(h.float()))], 1)
        z = self.look(maps)
        return self.out(torch.cat([z.mean(3), z.amax(3)], 1).transpose(1, 2))


class Ear(nn.Module):
    """Sound in, one score per fault and 40 ms frame out. About 2.5 M weights."""

    def __init__(self, width=192, layers=4):
        super().__init__()
        self.register_buffer("bank", mel_bank(), persistent=False)
        self.register_buffer("window", torch.hann_window(1024), persistent=False)
        ch = [1, 32, 64, 96, 128]
        # frequency shrinks 16x, time only 2x (10 ms -> 20 ms): a beat that slips by 90 ms has to stand out
        pools = [(2, 2), (2, 1), (2, 1), (2, 1)]
        self.conv = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(),
                          nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(), nn.MaxPool2d(p))
            for a, b, p in zip(ch, ch[1:], pools)])
        self.proj = nn.Linear(ch[-1] * (MELS // 16), width)
        self.seam = Seam(width)
        self.pos = nn.Parameter(torch.randn(1, 1024, width) * 0.02)
        block = nn.TransformerEncoderLayer(width, 4, width * 3, 0.1, "gelu", batch_first=True, norm_first=True)
        self.time = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.rnn = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(width, len(FAULTS) + 1)          # last one taps along to the beat, a training aid

    def mel(self, x):
        frames = x.shape[-1] // HOP
        s = torch.stft(x, 1024, HOP // 4, window=self.window, return_complex=True).abs().square()
        return (self.bank @ s[..., : frames * 4]).clamp(min=1e-10).log10()

    def from_mel(self, m):
        m = m - m.mean((1, 2), keepdim=True)                 # loudness itself is never a fault
        h = self.conv(m[:, None]).permute(0, 3, 1, 2).flatten(2)
        h = self.proj(h)
        h = h + self.seam(h, m)
        h = self.time(h + self.pos[:, : h.shape[1]])
        h = self.out(h + self.rnn(h)[0])
        return (h[:, ::2] + h[:, 1::2]) / 2                  # answer every 40 ms

    def forward(self, x):
        return self.from_mel(self.mel(x))
