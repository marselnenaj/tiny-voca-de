"""Vocos post-filter for tiny-voca-de (experimental): the model's audio -> log-mel -> Vocos -> audio.

tiny-voca-de makes its sound with a small source-filter vocoder. Its overtones are more regular than a voice's
between 2 and 5 kHz, which phone speakers bring forward as a metallic edge. A Vocos network trained on the model's
own output next to the recordings resynthesises the audio from its mel spectrogram and removes most of that edge,
at a cost in speed. See README, "Vocos post-filter".

The network is Vocos (Siuzdak 2023, https://github.com/gemelo-ai/vocos, MIT): a ConvNeXt backbone over the log-mel
spectrogram and a head that predicts the complex short-time spectrum, turned into audio by an inverse STFT. This
file re-implements the parts the post-filter needs (feature extractor, backbone, ISTFT head, padding "center") so
the package does not depend on ``vocos`` and its audio-codec dependencies; the weights load unchanged.

The AI-generated mark: resynthesis from the mel spectrogram removes the mark the model put into its audio, so the
head adds it again (``watermark.pattern_spectrum`` on the head's own 1024/256 grid, scaled by the spectral envelope
of the predicted spectrum, ``watermark.LEVEL_DB`` below it) before the inverse STFT. There is no switch to leave it
out.
"""
import torch
from torch import nn

from . import watermark

FORMAT = "tiny-voca-de-vocos-1"


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, intermediate_dim):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = self.dwconv(x).transpose(1, 2)
        y = self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, n_mels, dim, intermediate_dim, layers):
        super().__init__()
        self.embed = nn.Conv1d(n_mels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([ConvNeXtBlock(dim, intermediate_dim) for _ in range(layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, mel):
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class Head(nn.Module):
    def __init__(self, dim, n_fft):
        super().__init__()
        self.out = nn.Linear(dim, n_fft + 2)

    def forward(self, x):
        mag, phase = self.out(x).transpose(1, 2).chunk(2, dim=1)
        return torch.exp(mag).clamp(max=1e2) * torch.exp(1j * phase)      # [B, bins, frames] complex


class Vocos(nn.Module):
    def __init__(self, filterbank, dim, layers, intermediate_dim=None, n_fft=1024, hop=256, smooth_bins=9):
        super().__init__()
        self.n_fft, self.hop, self.smooth_bins = n_fft, hop, smooth_bins
        self.register_buffer("filterbank", filterbank.float(), persistent=False)        # [bins, n_mels]
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.backbone = Backbone(filterbank.shape[1], dim, intermediate_dim or 3 * dim, layers)
        self.head = Head(dim, n_fft)
        # pattern_spectrum gives a bin the magnitude of windowed unit noise; the predicted spectrum already carries the
        # window's gain, so the rows are divided by it once: the mark then sits LEVEL_DB below the envelope.
        table = watermark.pattern_spectrum(n_fft, hop, self.window) / self.window.square().sum().sqrt()
        self.register_buffer("mark_table", table, persistent=False)                  # [BLOCK // hop, bins]

    def log_mel(self, audio):
        spec = torch.stft(audio, self.n_fft, self.hop, window=self.window, center=True, pad_mode="reflect",
                          return_complex=True).abs()
        return torch.log(torch.clamp(torch.einsum("bft,fm->bmt", spec, self.filterbank), min=1e-7))

    def mark(self, spectrum):
        """The AI-generated mark on the head's grid: pattern rows times the smoothed spectral envelope."""
        power = spectrum.abs() ** 2                                                     # [B, bins, frames]
        k = self.smooth_bins
        envelope = torch.nn.functional.avg_pool1d(power.transpose(1, 2).reshape(-1, 1, power.shape[1]), k, 1,
                                                  k // 2, count_include_pad=False)
        envelope = envelope.reshape(power.shape[0], power.shape[2], power.shape[1]).transpose(1, 2).sqrt()
        frames = torch.arange(spectrum.shape[2], device=spectrum.device)
        rows = self.mark_table.index_select(0, frames % self.mark_table.shape[0]).T      # [bins, frames]
        return (10 ** (watermark.LEVEL_DB / 20)) * envelope * rows[None]

    def forward(self, audio):
        """[B, samples] float audio at 24 kHz -> [B, samples], marked."""
        spectrum = self.head(self.backbone(self.log_mel(audio)))
        spectrum = spectrum + self.mark(spectrum)
        out = torch.istft(spectrum, self.n_fft, self.hop, self.n_fft, self.window, center=True)
        return torch.nn.functional.pad(out, (0, max(0, audio.shape[-1] - out.shape[-1])))[..., :audio.shape[-1]]


def load_vocos(path, device="cpu"):
    """A post-filter file from the release (``tiny-voca-de-vocos-*.pt``)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError(f"{path} is not a tiny-voca-de Vocos file (format {FORMAT})")
    model = Vocos(state["filterbank"], state["dim"], state["layers"], state["intermediate_dim"], state["n_fft"], state["hop"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def save_vocos(generator_state, filterbank, size, path, **info):
    """From a training checkpoint's generator (the ``vocos`` package's names) to a release file."""
    dim, layers = (int(x) for x in size.split("x"))
    keep = {k: v for k, v in generator_state.items() if k.startswith(("backbone.", "head.out."))}
    model = Vocos(filterbank, dim, layers)
    model.load_state_dict(keep, strict=True)
    torch.save({"format": FORMAT, "size": size, "dim": dim, "layers": layers, "intermediate_dim": 3 * dim,
                "n_fft": 1024, "hop": 256, "filterbank": filterbank.float().contiguous(),
                "model": {k: v.contiguous() for k, v in keep.items()}, **info}, path)


def parameters_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

