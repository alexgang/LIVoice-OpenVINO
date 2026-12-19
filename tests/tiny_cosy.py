"""Tiny random CosyVoice3 Flow / CausalHiFT built from the vendored upstream classes (LIV-009 tests)."""
import torch

from export.upstream_load import cosy_path

cosy_path()


def tiny_flow(seed=0, chunk=8, vocab=100, depth=2):
    from omegaconf import DictConfig
    from cosyvoice.flow.DiT.dit import DiT
    from cosyvoice.flow.flow import CausalMaskedDiffWithDiT
    from cosyvoice.flow.flow_matching import CausalConditionalCFM
    from cosyvoice.transformer.upsample_encoder import PreLookaheadLayer
    torch.manual_seed(seed)
    dit = DiT(dim=32, depth=depth, heads=2, dim_head=16, ff_mult=2, mel_dim=80, mu_dim=80, spk_dim=80,
              out_channels=80, static_chunk_size=chunk, num_decoding_left_chunks=-1)
    cfm = CausalConditionalCFM(in_channels=240, n_spks=1, spk_emb_dim=80, estimator=dit,
                               cfm_params=DictConfig(dict(sigma_min=1e-6, solver='euler', t_scheduler='cosine',
                                                          training_cfg_rate=0.2, inference_cfg_rate=0.7,
                                                          reg_loss_type='l1')))
    pre = PreLookaheadLayer(in_channels=80, channels=64, pre_lookahead_len=3)
    flow = CausalMaskedDiffWithDiT(input_size=80, output_size=80, spk_embed_dim=192, vocab_size=vocab,
                                   token_mel_ratio=2, pre_lookahead_len=3, pre_lookahead_layer=pre, decoder=cfm)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in dit.named_parameters():          # DiT zero-inits its modulation; make every path non-trivial
            if p.dim() > 1:
                p.normal_(0, 0.08)
            else:
                p.normal_(0, 0.02)
    return flow.eval()


def tiny_hift(seed=0):
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.hifigan.generator import CausalHiFTGenerator
    torch.manual_seed(seed)
    f0 = CausalConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=32)
    h = CausalHiFTGenerator(in_channels=80, base_channels=32, nb_harmonics=8, sampling_rate=24000, nsf_alpha=0.1,
                            nsf_sigma=0.003, nsf_voiced_threshold=10, upsample_rates=[8, 5, 3],
                            upsample_kernel_sizes=[16, 11, 7], istft_params=dict(n_fft=16, hop_len=4),
                            resblock_kernel_sizes=[3, 7, 11],
                            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                            source_resblock_kernel_sizes=[7, 7, 11],
                            source_resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                            lrelu_slope=0.1, audio_limit=0.99, conv_pre_look_right=4, f0_predictor=f0)
    with torch.no_grad():                            # f0 in a voiced range (> nsf_voiced_threshold) for real sines
        f0.classifier.bias.fill_(150.0)
    return h.eval()
