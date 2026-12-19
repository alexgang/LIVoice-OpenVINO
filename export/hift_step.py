"""CosyVoice3 CausalHiFTGenerator conv body for OpenVINO export (LIV-009).

HiFTBodyOV = upstream `CausalHiFTGenerator.decode` between the source STFT and the iSTFT, i.e. conv_pre ->
[leaky_relu, ups[i], (reflection pad), + source_downs[i](s_stft) -> source_resblocks[i], mean of resblocks] ->
leaky_relu -> conv_post.  Inputs x [1, n_mel, Tb] and s_stft [1, n_fft+2, Tb*up+1]; output the conv_post
activations [1, n_fft+2, Tb*up+1] (up = prod(upsample_rates)).

Kept on the host (runtime/ov_hift.py, torch CPU, bit-exact upstream code paths):
  * f0_predictor in float64 (upstream: "f0_predictor precision is crucial for causal inference"), the sine/noise
    source (`m_source`, or BoundedCausalHiFT._source with its F0 phase / absolute noise position state), the
    source STFT (`_stft`), exp/sin + iSTFT (`_istft`), the finalize trims and the clamp.
  * The graph always runs conv_pre in finalize mode (zero right padding).  Streaming (finalize=False) =
    upstream conv_pre(x[:-look_right], context=x[-look_right:]) = the first T-look_right outputs of the finalize
    run on the full x; everything after conv_pre is left-causal, so the host just keeps the first
    (T-look_right)*up+1 frames.  The same argument makes END padding to a static bucket exact.

GPU note (LIV-010): upstream `CausalConv1dUpsample` = nn.Upsample(nearest) -> left pad -> Conv1d.  Traced as is it
becomes a rank-3 `Interpolate` feeding a `Convolution`; the OV 2026.5 GPU plugin fails to build that pair once the
shapes are static ("Data batch and filters rank do not match ([1,C,T*u] vs [Co,C,k,1])", reproduced on Iris Xe),
while dynamic shapes and CPU/NPU are fine.  `upsample_conv` below computes the same thing with a shape-agnostic
nearest repeat (Unsqueeze -> Broadcast -> flatten) + F.pad + F.conv1d on the module's own (weight-normed) weight;
no Interpolate is left in the graph and the result is bit-identical to the module (nearest repeat is a copy).
"""
import torch
import torch.nn.functional as F
from torch import nn


def nearest_repeat(x, u):
    """[B,C,T] -> [B,C,T*u], x[..., t] repeated u times (= nn.Upsample(scale_factor=u, mode='nearest'))."""
    return x.unsqueeze(-1).expand(-1, -1, -1, u).flatten(2)


def upsample_conv(m, x):
    """= upstream CausalConv1dUpsample.forward(x) (no cache), without Interpolate (see module docstring)."""
    u = int(round(float(m.upsample.scale_factor)))
    x = nearest_repeat(x, u)
    x = F.pad(x, (int(m.causal_padding), 0), value=0.0)
    return F.conv1d(x, m.weight, m.bias, stride=1, padding=0, dilation=m.dilation, groups=m.groups)


class HiFTBodyOV(nn.Module):
    def __init__(self, hift):
        super().__init__()
        self.h = hift
        self.n_fft = int(hift.istft_params['n_fft'])
        self.up = 1
        for u in hift.upsample_rates:
            self.up *= int(u)
        self.n_mel = int(hift.conv_pre.in_channels)

    @staticmethod
    def input_names():
        return ['x', 's_stft']

    @staticmethod
    def output_names():
        return ['y']

    def input_shapes(self, T):
        return [(1, self.n_mel, int(T)), (1, self.n_fft + 2, int(T) * self.up + 1)]

    def example_inputs(self, T=40):
        return torch.randn(1, self.n_mel, T), torch.randn(1, self.n_fft + 2, T * self.up + 1) * 0.1

    def forward(self, x, s_stft):
        h = self.h
        x = h.conv_pre(x)                                    # CausalConv1d(right): zero look-ahead pad
        for i in range(h.num_upsamples):
            x = F.leaky_relu(x, h.lrelu_slope)
            x = upsample_conv(h.ups[i], x)
            if i == h.num_upsamples - 1:
                x = h.reflection_pad(x)
            si = h.source_resblocks[i](h.source_downs[i](s_stft))
            x = x + si
            xs = None
            for j in range(h.num_kernels):
                r = h.resblocks[i * h.num_kernels + j](x)
                xs = r if xs is None else xs + r
            x = xs / h.num_kernels
        x = F.leaky_relu(x)
        return h.conv_post(x)
