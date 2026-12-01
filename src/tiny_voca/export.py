# Changed for tiny-voca-de: a faster ONNX graph, optional int8 layers and the AI-generated audio mark. Original: tiny-voca by n4ze3m (Apache-2.0).
"""ONNX export of free-running synthesis.

    python -m tiny_voca.export --checkpoint inference.pt --output tiny-voca.onnx

The exported graph speaks one utterance: phoneme ids and stress in, waveform
out. Text is turned into ids outside the graph (``tiny_voca.text.phonemize``).

``Exportable`` computes the same audio as ``TinyVoca.synthesize`` for a single
utterance, written with operations ONNX has and arranged for ONNX Runtime's
CPU kernels: the complex filter responses are kept as separate real and
imaginary parts, the frame expansion uses a comparison instead of a sorted
search, and

- the short-time Fourier transforms of the source-filter head are matrix
  products on the four hop-long quarters of each frame (``_transform_matrices``),
  with the overlap-add written out and its normalization folded into constants;
- one utterance has no padding, so the transformer runs without masks, on
  [T, channels] states (each linear layer is one Gemm), with the rotary
  rotation on two contiguous halves (``_fold_stack``);
- the filter responses are transformed once per frame and looked up per
  sub-frame;
- the audio carries the machine-readable AI-generated mark of
  ``tiny_voca.watermark``, as the PyTorch inference does.

``--int8`` additionally stores the linear layers of the acoustic stack (or of
all stacks) with 8-bit weights. That is faster and smaller but not the same
sound, see ``quantize``. ``scripts/check_onnx_de.py`` measures the difference
to the PyTorch model, ``scripts/speed_onnx.py`` the speed.

Inputs
    tokens       int64 [1, N]   phoneme ids, with the edge tokens
    stress       int64 [1, N]
    voice        int64 [1]      index into ``voices`` in the metadata
    speed        float32 [1]    1.0 = as predicted, larger is faster
    pitch_shift  float32 [1]    added to log F0 (0.058 is about a semitone)
    pitch_range  float32 [1]    scales pitch movement around the mean
Outputs
    audio        float32 [1, samples]
    durations    int64 [1, N]   frames per token (``hop`` samples each)
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .infer import load_model, match_frontend
from .model import rotary_table
from .text import SYMBOLS, frontend_fingerprint, frontend_identity
from . import watermark

INPUTS = ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
OUTPUTS = ("audio", "durations")


def _cepstrum_matrices(positions, fft):
    """Real and imaginary parts of rfft for unit coefficients at ``positions``."""
    buffer = torch.zeros(len(positions), fft, dtype=torch.float64)
    buffer[torch.arange(len(positions)), torch.tensor(positions)] = 1
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return spectrum.real.float(), spectrum.imag.float()


def _bin_groups(fft):
    """Bins 0..fft/2 grouped by their remainder modulo 4, in the order 0, 2, 1, 3."""
    return [torch.arange(start, fft // 2 + 1, 4) for start in (0, 2, 1, 3)]


def _transform_matrices(window):
    """Constants for ``Exportable._filter``: a Fourier transform of length
    ``fft = 4 * hop`` split into its four hop-long quarters.

    With frame = [q0 q1 q2 q3], bin k = 4j + r is the length-hop sum
    sum_m (q0 + (-i)^r q1 + (-1)^r q2 + i^r q3)[m] exp(-2 pi i k m / fft), so the
    bins with the same r share one small input. Three dense products per
    direction (r = 0, r = 2, and r = 1 with 3 together) need about three eighths
    of the multiplications of one fft x bins product. Bins come out, and are
    taken back in, in the order of ``_bin_groups``."""
    fft = len(window)
    hop = fft // 4
    window = window.double()
    g0, g2, g1, g3 = _bin_groups(fft)
    angle = lambda bins: 2 * math.pi * torch.arange(hop, dtype=torch.float64)[:, None] * bins[None].double() / fft   # [hop, bins]
    cos0, sin0, cos2, sin2 = angle(g0).cos(), angle(g0).sin(), angle(g2).cos(), angle(g2).sin()
    cos1, sin1, cos3, sin3 = angle(g1).cos(), angle(g1).sin(), angle(g3).cos(), angle(g3).sin()
    # Analysis: rows are samples of the combined quarters, columns [real | imaginary].
    analysis = (torch.cat((cos0, -sin0), 1), torch.cat((cos2, -sin2), 1),
                torch.cat((torch.cat((cos1, cos3, -sin1, -sin3), 1), torch.cat((-sin1, sin3, -cos1, cos3), 1))))
    # Synthesis (inverse real transform): rows [real | imaginary] bins, columns samples.
    weight = torch.full((len(g0),), 2.0, dtype=torch.float64)
    weight[0] = weight[-1] = 1.0        # bins 0 and fft/2 have no mirror image
    synthesis = (torch.cat((cos0 * weight, -sin0 * weight), 1).T / fft, torch.cat((cos2, -sin2), 1).T * 2 / fft,
                 torch.cat((torch.cat((cos1.T, sin1.T), 1), torch.cat((cos3.T, -sin3.T), 1),
                            torch.cat((-sin1.T, cos1.T), 1), torch.cat((-sin3.T, -cos3.T), 1))) * 2 / fft)
    quarters = window.reshape(4, hop)
    envelope = (quarters ** 2).sum(0)   # overlap-added squared window, away from the start
    # The first hop of audio has no frame before it: it lacks the last quarter's share.
    edge = envelope / (envelope - quarters[3] ** 2) - 1
    single = lambda value: value.float().contiguous()
    return ([single(m) for m in analysis], [single(m) for m in synthesis], single(quarters), single(quarters / envelope), single(edge))


class Exportable(nn.Module):
    """Single-utterance synthesis in ONNX-friendly operations."""

    def __init__(self, model, external_noise=False):
        super().__init__()
        self.model = model
        self.external_noise = external_noise
        c = model.config
        if c.synth_fft != 4 * c.synth_hop or c.noise_fft != 4 * c.noise_hop:
            raise ValueError("the exported filters need a window of four hops")
        v = model.vocoder
        causal = list(range(c.cep_causal))
        anti = [c.synth_fft - 1 - i for i in range(c.cep_anti)]
        for name, fft, (real, imaginary) in (("harmonic", c.synth_fft, _cepstrum_matrices(causal + anti, c.synth_fft)),
                                             ("noise", c.noise_fft, _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft))):
            order = torch.cat(_bin_groups(fft))
            self.register_buffer(f"{name}_real", real[:, order].contiguous(), persistent=False)
            self.register_buffer(f"{name}_imaginary", imaginary[:, order].contiguous(), persistent=False)
        for name, window in (("synth", v.synth_window), ("noise", v.noise_window)):
            analysis, synthesis, quarters, weighted, edge = _transform_matrices(window)
            for group, (forward, inverse) in enumerate(zip(analysis, synthesis)):
                self.register_buffer(f"{name}_analysis_{group}", forward, persistent=False)
                self.register_buffer(f"{name}_synthesis_{group}", inverse, persistent=False)
            self.register_buffer(f"{name}_quarters", quarters, persistent=False)
            self.register_buffer(f"{name}_weighted", weighted, persistent=False)
            self.register_buffer(f"{name}_edge", edge, persistent=False)
        self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
        # The AI-generated mark (watermark.py): the pattern's spectrum on the noise grid, in the graph's bin order,
        # scaled to its level; and for every noise bin the column of the harmonic bin at the same frequency.
        noise_order, harmonic_order = torch.cat(_bin_groups(c.noise_fft)), torch.cat(_bin_groups(c.synth_fft))
        table = watermark.pattern_spectrum(c.noise_fft, c.noise_hop, v.noise_window)[:, noise_order] * 10 ** (watermark.LEVEL_DB / 20)
        self.register_buffer("mark_real", table.real.contiguous(), persistent=False)
        self.register_buffer("mark_imaginary", table.imag.contiguous(), persistent=False)
        position = torch.empty_like(harmonic_order)
        position[harmonic_order] = torch.arange(len(harmonic_order))
        self.register_buffer("mark_columns", position[2 * noise_order], persistent=False)
        self.phase_steps = 1 << 24
        # Lifters (and the one half of the harmonic interpolation) folded into the heads.
        # The gain is added to cepstral coefficient 0, whose transform is all ones.
        for name, head, lifter in (("harmonic", v.harmonic, 0.5 * torch.cat((v.causal_lifter, v.anti_lifter))), ("noise", v.noise, v.noise_lifter)):
            scale = torch.cat((lifter, torch.ones(head.out_features - len(lifter))))
            self.register_buffer(f"{name}_weight", (head.weight.detach() * scale[:, None]).contiguous(), persistent=False)
            self.register_buffer(f"{name}_bias", (head.bias.detach() * scale).contiguous(), persistent=False)
        for name in ("encoder", "prosody_stack", "acoustic_stack"):
            self._fold_stack(name, getattr(model, name))

    def _filter(self, source, real, imaginary, name, hop, extra=None):
        """Multiply the STFT of ``source`` [1, samples] by a response given as
        real and imaginary parts [frames, bins] (bins in ``_bin_groups`` order),
        and resynthesize. Window length is four hops, see ``_transform_matrices``."""
        blocks = F.pad(source, (2 * hop, 4 * hop)).reshape(-1, hop)      # frame t is blocks t .. t + 3
        window = getattr(self, f"{name}_quarters")
        q0, q1, q2, q3 = blocks[:-3] * window[0], blocks[1:-2] * window[1], blocks[2:-1] * window[2], blocks[3:] * window[3]
        even, odd = q0 + q2, q1 + q3
        groups = ((even + odd) @ getattr(self, f"{name}_analysis_0"), (even - odd) @ getattr(self, f"{name}_analysis_1"),
                  torch.cat((q0 - q2, q1 - q3), dim=1) @ getattr(self, f"{name}_analysis_2"))
        halves = [group.split(group.shape[1] // 2, dim=1) for group in groups]
        s_real, s_imaginary = torch.cat([half[0] for half in halves], dim=1), torch.cat([half[1] for half in halves], dim=1)
        sizes = [group.shape[1] // 2 for group in groups]
        p_real, p_imaginary = s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real
        if extra is not None:
            p_real, p_imaginary = p_real + extra[0], p_imaginary + extra[1]
        p_real, p_imaginary = p_real.split(sizes, dim=1), p_imaginary.split(sizes, dim=1)
        z0, z2, z13 = (torch.cat((p_real[group], p_imaginary[group]), dim=1) @ getattr(self, f"{name}_synthesis_{group}") for group in range(3))
        z1_real, z1_imaginary = z13.split(hop, dim=1)
        even, odd = z0 + z2, z0 - z2
        # Overlap-add. Output block j is quarter 2 of frame j, quarter 1 of frame j + 1,
        # quarter 0 of frame j + 2 and quarter 3 of frame j - 1.
        window = getattr(self, f"{name}_weighted")
        body = (even - z1_real)[:-3] * window[2] + (odd - z1_imaginary)[1:-2] * window[1] + (even + z1_real)[2:-1] * window[0]
        late = (odd + z1_imaginary)[:-4] * window[3]
        return (body + torch.cat((body[:1] * getattr(self, f"{name}_edge"), late), dim=0)).reshape(1, -1)

    def _pulses(self, f0):
        """``pulse_train`` for one utterance, without 64-bit floats (the web
        runtime has none). The phase is summed inside each frame in float32,
        where it stays below a few cycles, and across frames as 24-bit integer
        fractions of a cycle, which wrap exactly however long the utterance is."""
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        frequency = torch.exp(low * (1 - self.ramp) + high * self.ramp)
        within = torch.cumsum(frequency / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        frequency = frequency.reshape(1, -1)
        harmonics = (c.harmonic_limit * c.sample_rate / frequency).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denominator = 2 * torch.sin(theta / 2)
        tiny = denominator.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def _vocoder(self, hidden, f0, total, noise):
        """``hidden`` [frames, channels], ``f0`` [1, frames] -> audio [1, samples]."""
        c = self.model.config
        v = self.model.vocoder
        last = total - 1
        # Both responses are exp(F(cepstrum)), and F is linear, so the two products
        # with the Fourier matrices run once per frame; sub-frames are looked up.
        # Harmonic branch: envelope halfway between frames, one gain per sub-frame.
        h = F.linear(hidden, self.harmonic_weight, self.harmonic_bias)
        split = c.cep_causal + c.cep_anti
        steps = v.harmonic_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        here = torch.div(sub, steps, rounding_mode="floor")
        following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
        gain = h[:, split:].flatten().index_select(0, sub)[:, None]
        log_magnitude, angle = h[:, :split] @ self.harmonic_real, h[:, :split] @ self.harmonic_imaginary
        magnitude = torch.exp((log_magnitude.index_select(0, here) + log_magnitude.index_select(0, following) + gain).clamp(-14, 6))
        angle = angle.index_select(0, here) + angle.index_select(0, following)
        harmonic_real, harmonic_imaginary = magnitude * torch.cos(angle), magnitude * torch.sin(angle)
        # Noise branch: one envelope per frame, so its phase is per frame too.
        n = F.linear(hidden, self.noise_weight, self.noise_bias)
        steps = v.noise_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        here = torch.div(sub, steps, rounding_mode="floor")
        gain = n[:, c.noise_cep:].flatten().index_select(0, sub)[:, None]
        log_magnitude, angle = n[:, :c.noise_cep] @ self.noise_real, n[:, :c.noise_cep] @ self.noise_imaginary
        magnitude = torch.exp((log_magnitude.index_select(0, here) + gain).clamp(-14, 6))
        noise_real, noise_imaginary = magnitude * torch.cos(angle).index_select(0, here), magnitude * torch.sin(angle).index_select(0, here)
        # The mark: the pattern spectrum times the speech envelope (both responses), added after the noise filter.
        frames = torch.arange(noise_real.shape[0], device=hidden.device)
        harmonic_power = (harmonic_real ** 2 + harmonic_imaginary ** 2).index_select(0, torch.div(frames, 2, rounding_mode="floor"))
        envelope = torch.sqrt(noise_real ** 2 + noise_imaginary ** 2 + harmonic_power.index_select(1, self.mark_columns))
        rows = torch.remainder(frames, self.mark_real.shape[0])
        mark = (envelope * self.mark_real.index_select(0, rows), envelope * self.mark_imaginary.index_select(0, rows))
        pulses = self._pulses(f0)
        if noise is None:
            noise = torch.randn_like(pulses)
        else:
            noise = noise.index_select(1, torch.arange(c.hop * total, device=hidden.device))
        return (self._filter(pulses, harmonic_real, harmonic_imaginary, "synth", c.synth_hop)
                + self._filter(noise, noise_real, noise_imaginary, "noise", c.noise_hop, mark))

    def _fold_stack(self, name, stack):
        """Constants for ``_stack``: per block the query/key/value projection with
        its rows reordered to [first of each rotary pair | second of each pair | values]
        (queries then keys, head by head, inside the first two groups) and the
        attention scale folded into the query and key rows. A dot product does not
        care in which order its terms are summed, so the scores are unchanged, and
        the rotation becomes two contiguous halves instead of strided slices."""
        channels = stack.norm.normalized_shape[0]
        heads = stack.blocks[0].attention.heads
        even = torch.arange(0, channels, 2)
        order = torch.cat((even, channels + even, even + 1, channels + even + 1, 2 * channels + torch.arange(channels)))
        scale = torch.cat((torch.full((2 * channels,), float(stack.width) ** -0.25), torch.ones(channels)))
        for number, block in enumerate(stack.blocks):
            weight, bias = block.attention.qkv.weight.detach(), block.attention.qkv.bias.detach()
            self.register_buffer(f"{name}_{number}_weight", (weight[order] * scale[:, None]).contiguous(), persistent=False)
            self.register_buffer(f"{name}_{number}_bias", (bias[order] * scale).contiguous(), persistent=False)
        return heads

    def _stack(self, name, x):
        """``Stack.forward`` for one unpadded utterance, x [T, channels]. Without
        padding there is no attention mask, and two-dimensional states let each
        linear layer run as a single Gemm."""
        stack = getattr(self.model, name)
        length, channels = x.shape[0], x.shape[1]
        heads, half = stack.blocks[0].attention.heads, stack.width // 2
        cos, sin = rotary_table(length, stack.width, x.device)
        cos, sin = cos[:, None], sin[:, None]
        for number, block in enumerate(stack.blocks):
            y = F.linear(block.norm1(x), getattr(self, f"{name}_{number}_weight"), getattr(self, f"{name}_{number}_bias"))
            a, b, values = y.split(channels, dim=1)
            a, b = a.reshape(length, 2 * heads, half), b.reshape(length, 2 * heads, half)
            queries, keys = torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).split(heads, dim=1)    # [T, heads, width] each
            queries, keys, values = queries.permute(1, 0, 2), keys.permute(1, 2, 0), values.reshape(length, heads, 2 * half).permute(1, 0, 2)
            y = torch.softmax(queries @ keys, dim=-1) @ values
            x = x + block.attention.out(y.permute(1, 0, 2).reshape(length, channels))
            y = block.depthwise(block.norm2(x).t()[None])[0].t()
            x = x + block.project(F.gelu(block.expand(y)))
        return stack.norm(x)

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.model
        c = m.config
        tokens = tokens[0]
        hidden = self._stack("encoder", m.tokens(tokens) + m.stress(stress[0]) + m.voices(voice))
        # Durations.
        output = m.duration(hidden[None], torch.ones_like(tokens, dtype=torch.bool)[None])[0]
        frames = torch.round((torch.exp(output[:, 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        present = m.phone_tokens[tokens] | (output[:, 1] > 0)
        durations = torch.where(present, frames, torch.zeros_like(frames))
        # Repeat token states by duration.
        ends = durations.cumsum(0)
        total = ends[-1]
        frame = torch.arange(total, device=tokens.device)
        index = (ends[None, :] <= frame[:, None]).sum(-1)
        length = durations.index_select(0, index)
        owned = length.clamp_min(1)
        offset = frame - (ends.index_select(0, index) - length)
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        expanded = hidden.index_select(0, index) + m.frame_position(features) + m.frame_voices(voice)
        # Pitch, voicing, energy.
        prosody_hidden = self._stack("prosody_stack", expanded)
        prosody = m.prosody_head(prosody_hidden)
        vowel = m.vowel_tokens[tokens].index_select(0, index)
        voicing = torch.where(vowel, prosody[:, 1].clamp_min(2.0), prosody[:, 1])
        voiced = (voicing > 0).to(prosody.dtype)
        mean = (prosody[:, 0] * voiced).sum() / voiced.sum().clamp_min(1)
        pitch = mean + (prosody[:, 0] - mean) * pitch_range
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[:, 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = self._stack("acoustic_stack", prosody_hidden + m.prosody_projection(condition))
        f0 = (c.pitch_reference_hz * torch.exp(pitch + pitch_shift)).clamp(c.f0_min, c.f0_max)
        return self._vocoder(acoustic, f0[None], total, noise), durations[None]


def example_inputs(length=24):
    tokens = torch.randint(5, len(SYMBOLS), (1, length))
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    return tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1.0), one(0.0), one(1.0)


def export(model, path, external_noise=False, opset=17):
    wrapper = Exportable(model, external_noise).eval()
    inputs = example_inputs()
    names = list(INPUTS)
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if external_noise:
        inputs = (*inputs, torch.randn(1, model.config.hop * model.config.max_frames))
        names.append("noise")
        axes["noise"] = {1: "noise_samples"}
    with torch.no_grad():
        torch.onnx.export(wrapper, inputs, str(path), input_names=names, output_names=list(OUTPUTS), dynamic_axes=axes,
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


INT8_SCOPES = {"acoustic": ("acoustic_stack",), "all": ("encoder", "prosody_stack", "acoustic_stack")}


def quantize(model, path, scope="acoustic"):
    """Rewrite the export at ``path`` with 8-bit weights and integer products in
    the linear layers of the named stacks (ONNX Runtime dynamic quantization).

    This changes the sound slightly and is never done by default. ``acoustic``
    leaves durations and pitch bit-identical to the float graph, because the
    encoder and the prosody stack keep their float weights; ``all`` is smaller
    and faster still but also moves durations and pitch."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    wrapper = Exportable(model)
    wanted = set()
    for name in INT8_SCOPES[scope]:
        for number, block in enumerate(getattr(model, name).blocks):
            for weight in (getattr(wrapper, f"{name}_{number}_weight"), block.attention.out.weight, block.expand.weight, block.project.weight):
                wanted.add(weight.detach().numpy().tobytes())
    graph = onnx.load(str(path))
    constants = {node.output[0]: node for node in graph.graph.node if node.op_type == "Constant"}
    initializers = {tensor.name: tensor for tensor in graph.graph.initializer}
    nodes, chosen, dropped = [], [], set()
    for node in graph.graph.node:
        source = None
        if node.op_type == "Gemm":
            source = initializers.get(node.input[1]) or (constants[node.input[1]].attribute[0].t if node.input[1] in constants else None)
        weight = numpy_helper.to_array(source) if source is not None else None
        if weight is None or weight.tobytes() not in wanted:
            nodes.append(node)
            continue
        # Gemm(x, W, b) -> MatMul(x, W^T) + b, the form the quantizer knows.
        attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}
        if attributes.get("transB", 0) != 1 or attributes.get("alpha", 1.0) != 1.0 or attributes.get("beta", 1.0) != 1.0:
            raise ValueError(f"unexpected Gemm attributes on {node.name}")
        value, product = node.input[0], node.output[0] + "_product"
        if attributes.get("transA", 0):
            nodes.append(helper.make_node("Transpose", [value], [value + "_rows"], perm=[1, 0], name=node.name + "_rows"))
            value = value + "_rows"
        graph.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(weight.T), node.input[1] + "_int8"))
        nodes.append(helper.make_node("MatMul", [value, node.input[1] + "_int8"], [product], name=node.name + "_product"))
        nodes.append(helper.make_node("Add", [product, node.input[2]], [node.output[0]], name=node.name + "_bias"))
        chosen.append(node.name + "_product")
        dropped.add(node.input[1])
    if len(chosen) != len(wanted):
        raise ValueError(f"found {len(chosen)} of {len(wanted)} layers to quantize")
    used = {name for node in nodes for name in node.input}
    nodes = [node for node in nodes if not (node.op_type == "Constant" and node.output[0] in dropped and node.output[0] not in used)]
    kept = [tensor for tensor in graph.graph.initializer if tensor.name not in dropped or tensor.name in used]
    del graph.graph.node[:], graph.graph.initializer[:]
    graph.graph.node.extend(nodes)
    graph.graph.initializer.extend(kept)
    float_path = path.with_name(path.name + ".float")
    onnx.save(graph, str(float_path))
    try:
        quantize_dynamic(str(float_path), str(path), nodes_to_quantize=chosen, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    finally:
        float_path.unlink()
    return path


def metadata(model, checkpoint):
    c = model.config
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {"sample_rate": c.sample_rate, "hop": c.hop, "voices": list(c.speakers), "symbols": list(SYMBOLS),
            "max_tokens": c.max_tokens, "max_frames": c.max_frames, "step": state.get("step"),
            "frontend": frontend_identity().get("phonemizer", "espeak"), "frontend_fingerprint": frontend_fingerprint(),
            "inputs": list(INPUTS), "outputs": list(OUTPUTS)}


def main():
    parser = argparse.ArgumentParser(description="Export a tiny-voca inference checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-noise", action="store_true", help="Take the noise signal as an input (for exact comparisons)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--int8", choices=sorted(INT8_SCOPES), help="8-bit linear layers: faster and smaller, but the sound changes "
                        "slightly (acoustic: timing and pitch stay exact; all: they move too). Listen before shipping.")
    args = parser.parse_args()
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output, args.external_noise, args.opset)
    details = metadata(model, args.checkpoint)
    if args.int8:
        quantize(model, args.output, args.int8)
        details["int8"] = args.int8
    args.output.with_suffix(".json").write_text(json.dumps(details, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and {args.output.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
