"""Vocos post-filter for tiny-voca-de: the model's audio -> log-mel -> Vocos -> audio.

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
of the predicted spectrum, ``watermark.mark_gain`` below it) before the inverse STFT. There is no switch to leave it
out.
"""
from pathlib import Path
import math
import sys

import torch
from torch import nn

from . import watermark

FORMAT = "tiny-voca-de-vocos-1"
DIRECT_FORMAT = "tiny-voca-de-direct-vocos-1"
FLOW_MEL_FORMAT = "tiny-voca-de-flow-mel-vocos-1"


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

    def mark(self, spectrum, samples):
        """The AI-generated mark on the head's grid: pattern rows times the smoothed spectral envelope, at
        ``watermark.mark_gain`` for an utterance of ``samples``."""
        power = spectrum.abs() ** 2                                                     # [B, bins, frames]
        k = self.smooth_bins
        envelope = torch.nn.functional.avg_pool1d(power.transpose(1, 2).reshape(-1, 1, power.shape[1]), k, 1,
                                                  k // 2, count_include_pad=False)
        envelope = envelope.reshape(power.shape[0], power.shape[2], power.shape[1]).transpose(1, 2).sqrt()
        frames = torch.arange(spectrum.shape[2], device=spectrum.device)
        rows = self.mark_table.index_select(0, frames % self.mark_table.shape[0]).T      # [bins, frames]
        return watermark.mark_gain(samples).to(envelope.device) * envelope * rows[None]

    def forward(self, audio):
        """[B, samples] float audio at 24 kHz -> [B, samples], marked."""
        spectrum = self.head(self.backbone(self.log_mel(audio)))
        spectrum = spectrum + self.mark(spectrum, audio.shape[-1])
        out = torch.istft(spectrum, self.n_fft, self.hop, self.n_fft, self.window, center=True)
        return torch.nn.functional.pad(out, (0, max(0, audio.shape[-1] - out.shape[-1])))[..., :audio.shape[-1]]


class DirectVocos(nn.Module):
    """Direct hidden-to-wave Vocos decoder: [B, in_channels, T] (acoustic + hard_prosody) -> [B, T * hop] marked audio.

    Bypasses the source-filter vocoder and mel STFT completely so no metallic periodicity enters the signal path.
    The AI-generated EU AI Act mark is embedded in the predicted complex spectrum before the inverse STFT.
    """

    def __init__(self, in_channels, dim, layers, intermediate_dim=None, n_fft=1024, hop=256, smooth_bins=9):
        super().__init__()
        self.in_channels, self.dim, self.layers = in_channels, dim, layers
        self.intermediate_dim = intermediate_dim or 3 * dim
        self.n_fft, self.hop, self.smooth_bins = n_fft, hop, smooth_bins
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.backbone = Backbone(in_channels, dim, self.intermediate_dim, layers)
        self.head = Head(dim, n_fft)
        table = watermark.pattern_spectrum(n_fft, hop, self.window) / self.window.square().sum().sqrt()
        self.register_buffer("mark_table", table, persistent=False)

    def mark(self, spectrum, samples):
        power = spectrum.abs() ** 2
        k = self.smooth_bins
        envelope = torch.nn.functional.avg_pool1d(power.transpose(1, 2).reshape(-1, 1, power.shape[1]), k, 1,
                                                  k // 2, count_include_pad=False)
        envelope = envelope.reshape(power.shape[0], power.shape[2], power.shape[1]).transpose(1, 2).sqrt()
        frames = torch.arange(spectrum.shape[2], device=spectrum.device)
        rows = self.mark_table.index_select(0, frames % self.mark_table.shape[0]).T
        return watermark.mark_gain(samples).to(envelope.device) * envelope * rows[None]

    def forward(self, features):
        """[B, in_channels, T] -> [B, T * hop] float audio at 24 kHz, marked."""
        target_len = features.shape[-1] * self.hop
        padded = torch.nn.functional.pad(features, (0, 1), mode="replicate")
        spectrum = self.head(self.backbone(padded))
        spectrum = spectrum + self.mark(spectrum, target_len)
        out = torch.istft(spectrum, self.n_fft, self.hop, self.n_fft, self.window, center=True)
        return torch.nn.functional.pad(out, (0, max(0, target_len - out.shape[-1])))[..., :target_len]


class _AdaLNConvNeXtBlock(nn.Module):
    def __init__(self, dim, intermediate_dim, kernel=7):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.adaln = nn.Linear(dim, 3 * dim)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x, t_emb):
        shift, scale, gate = self.adaln(t_emb).chunk(3, dim=-1)
        y = self.dwconv(x).transpose(1, 2)
        y = self.norm(y) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        y = self.pwconv2(self.act(self.pwconv1(y)))
        return x + (gate[:, None, :] * y).transpose(1, 2)


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim, half=64):
        super().__init__()
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())

    def forward(self, t):
        ang = (t[:, None].float() * 1000.0) * self.freqs[None, :]
        return self.mlp(torch.cat((ang.sin(), ang.cos()), dim=-1))


class FlowMel(nn.Module):
    """PriorNet + Residual OT-CFM velocity network mapping [B, 195, T] -> 100-bin Vocos log-mel [B, 100, T+1]."""

    def __init__(self, in_channels=195, n_mels=100, dim=256, intermediate_dim=768, prior_layers=3, flow_layers=8,
                 res_scale=0.35, sway_s=-0.8):
        super().__init__()
        self.in_channels, self.n_mels = in_channels, n_mels
        self.dim, self.intermediate_dim = dim, intermediate_dim
        self.prior_layers, self.flow_layers = prior_layers, flow_layers
        self.res_scale, self.sway_s = res_scale, sway_s
        self.register_buffer("mel_mean", torch.zeros(1, n_mels, 1))
        self.register_buffer("mel_std", torch.ones(1, n_mels, 1))
        self.prior_embed = nn.Conv1d(in_channels, dim, kernel_size=7, padding=3)
        self.prior_norm = nn.LayerNorm(dim, eps=1e-6)
        self.prior_blocks = nn.ModuleList([ConvNeXtBlock(dim, intermediate_dim) for _ in range(prior_layers)])
        self.prior_final = nn.LayerNorm(dim, eps=1e-6)
        self.prior_head = nn.Conv1d(dim, n_mels, kernel_size=1)
        self.time_emb = _SinusoidalTimeEmb(dim)
        self.flow_in = nn.Conv1d(n_mels + n_mels + dim, dim, kernel_size=5, padding=2)
        self.flow_blocks = nn.ModuleList([_AdaLNConvNeXtBlock(dim, intermediate_dim, 7) for _ in range(flow_layers)])
        self.flow_final = nn.LayerNorm(dim, eps=1e-6)
        self.flow_out = nn.Conv1d(dim, n_mels, kernel_size=1)

    def encode_prior(self, cond):
        h = self.prior_norm(self.prior_embed(cond).transpose(1, 2)).transpose(1, 2)
        for blk in self.prior_blocks:
            h = blk(h)
        h = self.prior_final(h.transpose(1, 2)).transpose(1, 2)
        return h, self.prior_head(h)

    def velocity(self, r_t, t, cond_feat, mu_norm):
        te = self.time_emb(t)
        h = self.flow_in(torch.cat((r_t, mu_norm, cond_feat), dim=1))
        for blk in self.flow_blocks:
            h = blk(h, te)
        h = self.flow_final(h.transpose(1, 2)).transpose(1, 2)
        return self.flow_out(h)

    def time_grid(self, steps, device):
        u = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
        grid = u + self.sway_s * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
        grid[0], grid[-1] = 0.0, 1.0
        return grid

    def sample_mel(self, features, steps=4, temp=0.667, noise=None):
        cond = torch.nn.functional.pad(features, (0, 1), mode="replicate")
        cond_feat, mu_norm = self.encode_prior(cond)
        if steps <= 0 or temp <= 0.0:
            return mu_norm * self.mel_std + self.mel_mean
        r = (torch.randn_like(mu_norm) if noise is None else noise) * temp
        grid = self.time_grid(steps, features.device)
        for i in range(steps):
            t0 = grid[i].expand(features.shape[0])
            dt = float(grid[i + 1] - grid[i])
            r = r + dt * self.velocity(r, t0, cond_feat, mu_norm)
        return (mu_norm + self.res_scale * r) * self.mel_std + self.mel_mean


class FlowMelVocos(nn.Module):
    """Flow-Matching 100-bin Mel decoder + pretrained Vocos (512x8): [B, 195, T] -> [B, T * hop] marked audio.

    Replaces the metallic source-filter vocoder completely with a 4-step residual OT-CFM mel decoder feeding
    Vocos directly, with the EU AI Act Article 50(2) mark embedded before the inverse STFT.
    """

    def __init__(self, in_channels=195, n_mels=100, flow_dim=256, flow_intermediate_dim=768, prior_layers=3,
                 flow_layers=8, res_scale=0.35, sway_s=-0.8, default_steps=4, default_temp=0.667,
                 vocos_dim=512, vocos_layers=8, vocos_intermediate_dim=None, n_fft=1024, hop=256, smooth_bins=9):
        super().__init__()
        self.in_channels, self.n_mels = in_channels, n_mels
        self.n_fft, self.hop, self.smooth_bins = n_fft, hop, smooth_bins
        self.default_steps, self.default_temp = default_steps, default_temp
        self.vocos_dim, self.vocos_layers = vocos_dim, vocos_layers
        self.vocos_intermediate_dim = vocos_intermediate_dim or 3 * vocos_dim
        self.flow = FlowMel(in_channels, n_mels, flow_dim, flow_intermediate_dim, prior_layers, flow_layers, res_scale, sway_s)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.backbone = Backbone(n_mels, vocos_dim, self.vocos_intermediate_dim, vocos_layers)
        self.head = Head(vocos_dim, n_fft)
        table = watermark.pattern_spectrum(n_fft, hop, self.window) / self.window.square().sum().sqrt()
        self.register_buffer("mark_table", table, persistent=False)

    def mark(self, spectrum, samples):
        power = spectrum.abs() ** 2
        k = self.smooth_bins
        envelope = torch.nn.functional.avg_pool1d(power.transpose(1, 2).reshape(-1, 1, power.shape[1]), k, 1,
                                                  k // 2, count_include_pad=False)
        envelope = envelope.reshape(power.shape[0], power.shape[2], power.shape[1]).transpose(1, 2).sqrt()
        frames = torch.arange(spectrum.shape[2], device=spectrum.device)
        rows = self.mark_table.index_select(0, frames % self.mark_table.shape[0]).T
        return watermark.mark_gain(samples).to(envelope.device) * envelope * rows[None]

    def forward(self, features, steps=None, temp=None, noise=None):
        """[B, in_channels, T] -> [B, T * hop] float audio at 24 kHz, marked."""
        target_len = features.shape[-1] * self.hop
        mel = self.flow.sample_mel(features, self.default_steps if steps is None else steps,
                                   self.default_temp if temp is None else temp, noise=noise)
        spectrum = self.head(self.backbone(mel))
        spectrum = spectrum + self.mark(spectrum, target_len)
        out = torch.istft(spectrum, self.n_fft, self.hop, self.n_fft, self.window, center=True)
        return torch.nn.functional.pad(out, (0, max(0, target_len - out.shape[-1])))[..., :target_len]


# The post-filter the commands use when none is named: the first of these next to the checkpoint.
DEFAULT_NAMES = ("tiny-voca-de-vocos.pt", "tiny-voca-de-vocos-big.pt", "tiny-voca-de-vocos-small.pt")


def find_vocos(checkpoint):
    """The post-filter file next to ``checkpoint`` that the commands use by default, or ``None``."""
    folder = Path(checkpoint).resolve().parent
    return next((folder / name for name in DEFAULT_NAMES if (folder / name).is_file()), None)


def add_vocos_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vocos", type=Path, help="Vocos post-filter file (default: tiny-voca-de-vocos.pt, -big.pt or "
                                                  "-small.pt next to the checkpoint)")
    group.add_argument("--no-vocos", action="store_true", help="Only the model's own vocoder (faster, more metallic)")


def vocos_from_arguments(args, checkpoint, device="cpu", say=None):
    """The post-filter the command line asks for: ``--vocos``, none with ``--no-vocos``, else the default file next
    to the checkpoint. Without one the plain vocoder is used and ``say`` (stderr by default) is told so."""
    say = say or (lambda line: print(line, file=sys.stderr))
    if args.no_vocos:
        return None
    path = args.vocos or find_vocos(checkpoint)
    if path is None:
        say(f"No Vocos post-filter next to {checkpoint} ({DEFAULT_NAMES[0]}), so the voice uses the model's own "
            "vocoder and can sound metallic. Download the post-filter from the release, or pass --no-vocos.")
        return None
    return load_vocos(path, device)


def load_vocos(path, device="cpu"):
    """A Vocos release file (post-filter, direct, or flow-mel + Vocos)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    fmt = state.get("format")
    if fmt == FORMAT:
        model = Vocos(state["filterbank"], state["dim"], state["layers"], state["intermediate_dim"], state["n_fft"], state["hop"])
        model.load_state_dict(state["model"], strict=True)
        return model.to(device).eval()
    if fmt == DIRECT_FORMAT:
        model = DirectVocos(state["in_channels"], state["dim"], state["layers"], state["intermediate_dim"], state["n_fft"], state["hop"])
        model.load_state_dict(state["model"], strict=True)
        return model.to(device).eval()
    if fmt == FLOW_MEL_FORMAT:
        model = FlowMelVocos(
            in_channels=state["in_channels"], n_mels=state["n_mels"],
            flow_dim=state["flow_dim"], flow_intermediate_dim=state["flow_intermediate_dim"],
            prior_layers=state["prior_layers"], flow_layers=state["flow_layers"],
            res_scale=state["res_scale"], sway_s=state["sway_s"],
            default_steps=state["default_steps"], default_temp=state["default_temp"],
            vocos_dim=state["vocos_dim"], vocos_layers=state["vocos_layers"],
            vocos_intermediate_dim=state["vocos_intermediate_dim"],
            n_fft=state["n_fft"], hop=state["hop"],
        )
        model.flow.load_state_dict(state["flow_model"], strict=True)
        model.load_state_dict(state["vocos_model"], strict=False)
        return model.to(device).eval()
    raise ValueError(f"{path} is not a tiny-voca-de Vocos file (format {FORMAT}, {DIRECT_FORMAT} or {FLOW_MEL_FORMAT})")


def save_flow_mel_vocos(flow_state, vocos_state, path, *, in_channels=195, n_mels=100, flow_dim=256,
                        flow_intermediate_dim=768, prior_layers=3, flow_layers=8, res_scale=0.35, sway_s=-0.8,
                        default_steps=4, default_temp=0.667, vocos_size="512x8", **info):
    """Bundle a trained FlowMel checkpoint and a Vocos checkpoint into one self-contained release file."""
    v_dim, v_layers = (int(x) for x in vocos_size.split("x"))
    v_keep = {k: v.detach().cpu().contiguous() for k, v in vocos_state.items() if k.startswith(("backbone.", "head.out."))}
    f_keep = {k: v.detach().cpu().contiguous() for k, v in flow_state.items()}
    model = FlowMelVocos(in_channels, n_mels, flow_dim, flow_intermediate_dim, prior_layers, flow_layers,
                         res_scale, sway_s, default_steps, default_temp, v_dim, v_layers, 3 * v_dim)
    model.flow.load_state_dict(f_keep, strict=True)
    missing, unexpected = model.load_state_dict(v_keep, strict=False)
    if unexpected or not all(k.startswith("flow.") for k in missing):
        raise ValueError(f"vocos_state mismatch: missing={missing} unexpected={unexpected}")
    torch.save({
        "format": FLOW_MEL_FORMAT,
        "size": f"flow{flow_dim}x{flow_layers}-vocos{vocos_size}",
        "in_channels": in_channels, "n_mels": n_mels,
        "flow_dim": flow_dim, "flow_intermediate_dim": flow_intermediate_dim,
        "prior_layers": prior_layers, "flow_layers": flow_layers,
        "res_scale": res_scale, "sway_s": sway_s,
        "default_steps": default_steps, "default_temp": default_temp,
        "vocos_dim": v_dim, "vocos_layers": v_layers, "vocos_intermediate_dim": 3 * v_dim,
        "n_fft": 1024, "hop": 256,
        "flow_model": f_keep, "vocos_model": v_keep, **info,
    }, path)


def save_direct_vocos(generator_state, in_channels, size, path, **info):
    """Save a DirectVocos hidden-to-wave release file."""
    dim, layers = (int(x) for x in size.split("x"))
    keep = {k: v for k, v in generator_state.items() if k.startswith(("backbone.", "head.out."))}
    model = DirectVocos(in_channels, dim, layers)
    model.load_state_dict(keep, strict=True)
    torch.save({"format": DIRECT_FORMAT, "size": size, "in_channels": in_channels, "dim": dim, "layers": layers,
                "intermediate_dim": 3 * dim, "n_fft": 1024, "hop": 256,
                "model": {k: v.contiguous() for k, v in keep.items()}, **info}, path)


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

