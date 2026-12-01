"""Nod detector: head encoder + optional self/partner Mimi encoders -> chunked Conformer -> frame heads.

One set of weights serves every latency: the attention mask decides how far into the future each frame
may look (chunk size C frames -> up to C-1 frames of lookahead; C=None -> full-sequence offline).
All convolutions are causal so they never add latency.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    def __init__(self, cin, cout, k, groups=1):
        super().__init__(cin, cout, k, groups=groups)
        self.pad = k - 1

    def forward(self, x):  # (B, C, T)
        return super().forward(F.pad(x, (self.pad, 0)))


def chunk_mask(T, chunk, left, device):
    """(T, T) bool, True = may attend. chunk=None -> full attention."""
    if chunk is None:
        return None
    i = torch.arange(T, device=device)
    c = i // chunk
    hi = (c + 1) * chunk  # end of own chunk (exclusive)
    lo = c * chunk - left
    j = i[None, :]
    return (j < hi[:, None]) & (j >= lo[:, None])


def rope(x, base=10000.0, pos=None):  # (B, H, T, Dh); pos (T,) frame positions, default 0..T-1
    T, dh = x.shape[-2], x.shape[-1]
    freqs = 1.0 / base ** (torch.arange(0, dh, 2, device=x.device).float() / dh)
    if pos is None:
        pos = torch.arange(T, device=x.device)
    ang = pos.float()[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dropout = heads, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class CrossFusion(nn.Module):
    """Head frames (queries) attend over self + partner audio frames (keys), under the same chunk mask as the
    backbone so online mode never sees future audio. A learned null key lets a frame attend to "no audio"."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dropout = heads, dropout
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(dropout),
                                nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x, audio, present, mask):
        """x (B,T,d); audio (B,2T,d) = [self; partner]; present (B,2T) bool; mask (T,T) bool or None."""
        B, T, D = x.shape
        dh = D // self.h
        q = self.q(self.norm_q(x)).view(B, T, self.h, dh).transpose(1, 2)
        kv = self.kv(torch.cat([self.null.expand(B, 1, D), self.norm_kv(audio)], 1))
        k, v = kv.view(B, 1 + 2 * T, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        t = torch.arange(T, device=x.device)
        k = torch.cat([k[:, :, :1], rope(k[:, :, 1:], pos=torch.cat([t, t]))], 2)  # null key has no position
        tm = torch.ones(T, T, dtype=torch.bool, device=x.device) if mask is None else mask
        allowed = torch.cat([tm, tm], 1)[None] & present[:, None, :]
        allowed = torch.cat([torch.ones(B, T, 1, dtype=torch.bool, device=x.device), allowed], 2)
        y = F.scaled_dot_product_attention(rope(q), k, v, attn_mask=allowed[:, None],
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, T, D)))
        return x + self.ff(x)


class ConvModule(nn.Module):
    def __init__(self, d, k, dropout):
        super().__init__()
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = CausalConv1d(d, d, k, groups=d)
        self.norm = nn.LayerNorm(d)  # LayerNorm instead of BatchNorm: streaming-friendly
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = F.glu(self.pw1(x.transpose(1, 2)), dim=1)
        y = self.norm(self.dw(y).transpose(1, 2)).transpose(1, 2)
        return self.drop(self.pw2(F.silu(y)).transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, ff, k, dropout):
        super().__init__()

        def ffn():
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(ff, d), nn.Dropout(dropout))

        self.ff1, self.ff2 = ffn(), ffn()
        self.norm_att, self.att, self.drop = nn.LayerNorm(d), Attention(d, heads, dropout), nn.Dropout(dropout)
        self.norm_conv, self.conv = nn.LayerNorm(d), ConvModule(d, k, dropout)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        x = x + self.drop(self.att(self.norm_att(x), mask))
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


class HeadEncoder(nn.Module):
    def __init__(self, din, d):
        super().__init__()
        self.inp = nn.Linear(din, d)
        self.convs = nn.ModuleList([CausalConv1d(d, d, 5) for _ in range(2)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.inp(x).transpose(1, 2)
        for conv in self.convs:
            x = x + F.gelu(conv(x))
        return self.norm(x.transpose(1, 2))


class FaceEncoder(nn.Module):
    """Per-frame CNN over a grayscale face crop and its difference to the previous frame (motion)."""

    def __init__(self, d, width=32):
        super().__init__()
        c = width
        self.cnn = nn.Sequential(
            nn.Conv2d(2, c, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * c, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, face):  # (B, T, S, S) uint8
        x = face.float() / 255.0
        diff = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1) * 4.0
        B, T, S, _ = x.shape
        y = self.cnn(torch.stack([x - 0.5, diff], 2).flatten(0, 1))
        return self.norm(y.view(B, T, -1))


class AudioEncoder(nn.Module):
    """Mimi latents (12.5 Hz) -> model rate (25 Hz), delayed so frame i only sees fully received audio."""

    def __init__(self, din, d):
        super().__init__()
        self.norm_in = nn.LayerNorm(din)
        self.inp = nn.Linear(din, d)
        self.conv = CausalConv1d(d, d, 3)
        self.norm = nn.LayerNorm(d)

    def forward(self, m, T):
        x = self.inp(self.norm_in(m)).transpose(1, 2)
        x = self.norm((x + F.gelu(self.conv(x))).transpose(1, 2))
        x = x.repeat_interleave(2, dim=1)
        # Mimi frame k covers [2k, 2k+2) model frames and is complete at the end of frame 2k+1.
        x = F.pad(x, (0, 0, 1, 0))[:, :T]
        return x


class NodDetector(nn.Module):
    def __init__(self, head_dim, mimi_dim=512, d=128, layers=4, heads=4, ff=512, conv_kernel=15, dropout=0.1,
                 left_context=200, start_head=False, fusion="add", face=False, reg_head=False, tr3_head=False,
                 n_gest=0, kato_aux=False):
        """fusion: "add" sums head and audio embeddings; "xattn" fuses audio into head frames by cross-attention.
        tr3_head: regress MediaPipe's head translation (training-only target appended after head_dim columns)."""
        super().__init__()
        self.head_dim = head_dim
        self.tr3_head = nn.Linear(d, 6) if tr3_head else None
        self.left_context, self.fusion = left_context, fusion
        self.head_enc = HeadEncoder(head_dim, d)
        self.face_enc = FaceEncoder(d) if face else None
        self.audio_enc = AudioEncoder(mimi_dim, d)
        self.role = nn.Parameter(torch.zeros(2, d))  # self, partner
        self.missing = nn.Parameter(torch.zeros(2, d))  # replaces an absent audio stream
        self.missing_head = nn.Parameter(torch.zeros(d))
        self.fuse_norm = nn.LayerNorm(d)
        self.cross = CrossFusion(d, heads, dropout) if fusion == "xattn" else None
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, ff, conv_kernel, dropout) for _ in range(layers)])
        self.nod_head = nn.Linear(d, 1)
        self.self_head = nn.Linear(d, 3)  # silent / backchannel / other speech
        self.partner_head = nn.Linear(d, 1)  # partner VAD
        self.start_head = nn.Linear(d, 1) if start_head else None  # nod onset, to split back-to-back nods
        self.reg_head = nn.Linear(d, 2) if reg_head else None  # log-distance to event start / end
        self.gest_head = nn.Linear(d, n_gest) if n_gest else None  # other head gestures (shake, tilt, other)
        # Kato et al. auxiliary heads: VAP (256-way joint future voice activity), VAD of self / partner,
        # own backchannel prediction (500 ms ahead) and detection
        self.kato_heads = nn.ModuleDict(dict(vap256=nn.Linear(d, 256), vad2=nn.Linear(d, 2), bp=nn.Linear(d, 1),
                                             bd=nn.Linear(d, 1))) if kato_aux else None

    def forward(self, head, mimi_self=None, mimi_partner=None, has_self=None, has_partner=None, chunk=None,
                has_head=None, face=None):
        """head (B,T,Dh); mimi_* (B,T/2,512) or None; has_* (B,) bool per sample; chunk: int or None."""
        B, T, _ = head.shape
        head = head[..., :self.head_dim]  # drop training-only target columns
        x = self.head_enc(head)
        if self.face_enc is not None:
            x = x + self.face_enc(face)
        if has_head is not None:
            x = torch.where(has_head[:, None, None], x, self.missing_head.expand_as(x))
        mask = chunk_mask(T, chunk, self.left_context, x.device)
        streams, present = [], []
        for r, (m, has) in enumerate([(mimi_self, has_self), (mimi_partner, has_partner)]):
            if m is None:
                a = self.missing[r].expand(B, T, -1)
                has = torch.zeros(B, dtype=torch.bool, device=x.device)
            else:
                a = self.audio_enc(m, T) + self.role[r]
                if has is None:
                    has = torch.ones(B, dtype=torch.bool, device=x.device)
                a = torch.where(has[:, None, None], a, self.missing[r].expand_as(a))
            streams.append(a)
            present.append(has[:, None].expand(B, T))
        if self.cross is None:
            x = x + streams[0] + streams[1]
        else:
            x = self.cross(x, torch.cat(streams, 1), torch.cat(present, 1), mask)
        x = self.fuse_norm(x)
        for blk in self.blocks:
            x = blk(x, mask)
        out = dict(nod=self.nod_head(x)[..., 0], self_cls=self.self_head(x), partner_vad=self.partner_head(x)[..., 0])
        if self.start_head is not None:
            out["start"] = self.start_head(x)[..., 0]
        if self.reg_head is not None:
            out["dist"] = self.reg_head(x)  # log1p(frames)
        if self.tr3_head is not None:
            out["tr3"] = self.tr3_head(x)
        if self.gest_head is not None:
            out["gest"] = self.gest_head(x)
        if self.kato_heads is not None:
            for k, h in self.kato_heads.items():
                out[k] = h(x)[..., 0] if k in ("bp", "bd") else h(x)
        return out


class StreamCrossAttention(nn.Module):
    """VAP-style cross-attention: each speaker stream attends over the other stream (same chunk mask)."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dropout = heads, dropout
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, other, mask):
        B, T, D = x.shape
        dh = D // self.h
        q = self.q(self.norm_q(x)).view(B, T, self.h, dh).transpose(1, 2)
        k, v = self.kv(self.norm_kv(other)).view(B, T, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class DualNodDetector(nn.Module):
    """Two symmetric speaker streams (own head + own audio each), VAP-style.

    Per-stream Conformer blocks (shared weights) are followed by blocks that add cross-attention between the
    streams. Every stream predicts its own nods and a VAP target (future voice activity of both speakers).
    Stream 0 is the target person; any of the four inputs may be missing (learned replacement embeddings).
    """

    def __init__(self, head_dim, mimi_dim=512, d=128, layers=4, cross_layers=2, heads=4, ff=512, conv_kernel=15,
                 dropout=0.1, left_context=200, n_vap_bins=4, start_head=False):
        super().__init__()
        self.left_context = left_context
        self.head_enc = HeadEncoder(head_dim, d)
        self.audio_enc = AudioEncoder(mimi_dim, d)
        self.missing_head = nn.Parameter(torch.zeros(d))
        self.missing_audio = nn.Parameter(torch.zeros(d))
        self.fuse_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, ff, conv_kernel, dropout)
                                     for _ in range(layers - cross_layers)])
        self.cross_blocks = nn.ModuleList([ConformerBlock(d, heads, ff, conv_kernel, dropout)
                                           for _ in range(cross_layers)])
        self.cross_att = nn.ModuleList([StreamCrossAttention(d, heads, dropout) for _ in range(cross_layers)])
        self.nod_head = nn.Linear(d, 1)
        self.vap_head = nn.Linear(2 * d, 2 * n_vap_bins)  # from both streams: [own, other] x bins
        self.start_head = nn.Linear(d, 1) if start_head else None
        self.n_vap_bins = n_vap_bins

    def _stream(self, head, has_head, mimi, has_audio, T):
        B = head.shape[0]
        x = self.head_enc(head)
        if has_head is not None:
            x = torch.where(has_head[:, None, None], x, self.missing_head.expand_as(x))
        if mimi is None:
            a = self.missing_audio.expand(B, T, -1)
        else:
            a = self.audio_enc(mimi, T)
            if has_audio is not None:
                a = torch.where(has_audio[:, None, None], a, self.missing_audio.expand_as(a))
        return self.fuse_norm(x + a)

    def forward(self, head, mimi_self=None, mimi_partner=None, has_self=None, has_partner=None, chunk=None,
                has_head=None, face=None, partner_head=None, has_partner_head=None):
        B, T, _ = head.shape
        if partner_head is None:
            partner_head = torch.zeros_like(head)
            has_partner_head = torch.zeros(B, dtype=torch.bool, device=head.device)
        a = self._stream(head, has_head, mimi_self, has_self, T)
        b = self._stream(partner_head, has_partner_head, mimi_partner, has_partner, T)
        mask = chunk_mask(T, chunk, self.left_context, head.device)
        x = torch.cat([a, b], 0)  # both streams through shared blocks
        for blk in self.blocks:
            x = blk(x, mask)
        for blk, ca in zip(self.cross_blocks, self.cross_att):
            other = torch.cat([x[B:], x[:B]], 0)
            x = x + ca(x, other, mask)
            x = blk(x, mask)
        a, b = x[:B], x[B:]
        vap_a = self.vap_head(torch.cat([a, b], -1)).view(B, T, 2, self.n_vap_bins)  # [self, partner] from a's view
        out = dict(nod=self.nod_head(a)[..., 0], partner_nod=self.nod_head(b)[..., 0], vap=vap_a)
        if self.start_head is not None:
            out["start"] = self.start_head(a)[..., 0]
        return out


class TransformerBlock(nn.Module):
    """Pre-norm self-attention + feed-forward (the Transformer layers of VAP / Kato et al.)."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.norm_att, self.norm_ff = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.att(self.norm_att(x), mask))
        return x + self.drop(self.ff(self.norm_ff(x)))


class KatoNodDetector(nn.Module):
    """Kato et al. (ICMI'26) dyadic timing model, extended with the target person's head motion.

    Kato et al.: both speakers' continuous Mimi features -> per-channel Self-attention Transformer (shared
    weights) -> Cross-attention Transformer between the channels (VAP) -> frame heads for nodding, VAP (256-class
    joint future voice activity), VAD (both), backchannel prediction (BP) and detection (BD).
    Extension: the head-motion embedding is added to the target person's channel ("self"); head, own audio and
    partner audio may each be missing (learned replacement embeddings), so one model serves every input set.
    block="conformer" swaps the Transformer layers for causal Conformer layers.
    """

    def __init__(self, head_dim, mimi_dim=512, d=256, self_layers=1, cross_layers=3, heads=4, ff=1024,
                 dropout=0.1, left_context=200, block="transformer", conv_kernel=15, start_head=True,
                 use_head=True):
        super().__init__()
        self.left_context, self.use_head = left_context, use_head
        mk = (lambda: TransformerBlock(d, heads, ff, dropout)) if block == "transformer" else \
             (lambda: ConformerBlock(d, heads, ff, conv_kernel, dropout))
        self.audio_enc = AudioEncoder(mimi_dim, d)
        self.head_enc = HeadEncoder(head_dim, d) if use_head else None
        self.missing_audio = nn.Parameter(torch.zeros(2, d))  # self, partner
        self.missing_head = nn.Parameter(torch.zeros(d))
        self.in_norm = nn.LayerNorm(d)
        self.self_blocks = nn.ModuleList([mk() for _ in range(self_layers)])
        self.cross_att = nn.ModuleList([StreamCrossAttention(d, heads, dropout) for _ in range(cross_layers)])
        self.cross_blocks = nn.ModuleList([mk() for _ in range(cross_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.nod_head = nn.Linear(d, 1)
        self.start_head = nn.Linear(d, 1) if start_head else None
        self.vap_head = nn.Linear(2 * d, 256)
        self.vad_head = nn.Linear(d, 1)  # applied to each channel
        self.bp_head, self.bd_head = nn.Linear(d, 1), nn.Linear(d, 1)

    def _audio(self, m, has, r, B, T, device):
        if m is None:
            return self.missing_audio[r].expand(B, T, -1)
        a = self.audio_enc(m, T)
        if has is not None:
            a = torch.where(has[:, None, None], a, self.missing_audio[r].expand_as(a))
        return a

    def forward(self, head, mimi_self=None, mimi_partner=None, has_self=None, has_partner=None, chunk=None,
                has_head=None, face=None):
        B, T, _ = head.shape
        a = self._audio(mimi_self, has_self, 0, B, T, head.device)
        b = self._audio(mimi_partner, has_partner, 1, B, T, head.device)
        if self.use_head:
            h = self.head_enc(head)
            if has_head is not None:
                h = torch.where(has_head[:, None, None], h, self.missing_head.expand_as(h))
            a = a + h
        mask = chunk_mask(T, chunk, self.left_context, head.device)
        x = self.in_norm(torch.cat([a, b], 0))  # both channels through shared layers
        for blk in self.self_blocks:
            x = blk(x, mask)
        for ca, blk in zip(self.cross_att, self.cross_blocks):
            other = torch.cat([x[B:], x[:B]], 0)
            x = blk(x + ca(x, other, mask), mask)
        x = self.out_norm(x)
        a, b = x[:B], x[B:]
        out = dict(nod=self.nod_head(a)[..., 0], vap256=self.vap_head(torch.cat([a, b], -1)),
                   vad2=torch.stack([self.vad_head(a)[..., 0], self.vad_head(b)[..., 0]], -1),
                   bp=self.bp_head(a)[..., 0], bd=self.bd_head(a)[..., 0])
        if self.start_head is not None:
            out["start"] = self.start_head(a)[..., 0]
        return out


class LSTMDetector(nn.Module):
    """Simple baseline: per-frame Linear(head) + audio embeddings (summed, as fusion="add") -> stacked LSTM -> heads.
    bidirectional=True for offline use only (it sees the whole window); False is causal (real time)."""

    def __init__(self, head_dim, mimi_dim=512, d=128, layers=2, dropout=0.1, bidirectional=True, start_head=False,
                 n_gest=0, **_):
        super().__init__()
        self.head_dim = head_dim
        self.head_enc = nn.Sequential(nn.Linear(head_dim, d), nn.LayerNorm(d))
        self.audio_enc = AudioEncoder(mimi_dim, d)
        self.role = nn.Parameter(torch.zeros(2, d))
        self.missing = nn.Parameter(torch.zeros(2, d))
        self.missing_head = nn.Parameter(torch.zeros(d))
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.LSTM(d, d, layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        h = d * (2 if bidirectional else 1)
        self.nod_head = nn.Linear(h, 1)
        self.self_head = nn.Linear(h, 3)
        self.partner_head = nn.Linear(h, 1)
        self.start_head = nn.Linear(h, 1) if start_head else None
        self.gest_head = nn.Linear(h, n_gest) if n_gest else None

    def forward(self, head, mimi_self=None, mimi_partner=None, has_self=None, has_partner=None, chunk=None,
                has_head=None, face=None):
        B, T, _ = head.shape
        x = self.head_enc(head[..., :self.head_dim])
        if has_head is not None:
            x = torch.where(has_head[:, None, None], x, self.missing_head.expand_as(x))
        for r, (m, has) in enumerate([(mimi_self, has_self), (mimi_partner, has_partner)]):
            if m is None:
                x = x + self.missing[r]
                continue
            a = self.audio_enc(m, T) + self.role[r]
            if has is not None:
                a = torch.where(has[:, None, None], a, self.missing[r].expand_as(a))
            x = x + a
        x, _ = self.rnn(self.drop(x))
        x = self.drop(x)
        out = dict(nod=self.nod_head(x)[..., 0], self_cls=self.self_head(x), partner_vad=self.partner_head(x)[..., 0])
        if self.start_head is not None:
            out["start"] = self.start_head(x)[..., 0]
        if self.gest_head is not None:
            out["gest"] = self.gest_head(x)
        return out


class WindowLSTMDetector(nn.Module):
    """Small-window baseline (as the earlier OpenFace head-gesture models: window 5 frames centred, 2-layer
    bidirectional LSTM with few units, prediction for the centre frame). Head input only (audio ignored)."""

    def __init__(self, head_dim, window=5, units=16, layers=2, dropout=0.1, start_head=False, n_gest=0, **_):
        super().__init__()
        self.head_dim, self.window = head_dim, window
        self.rnn = nn.LSTM(head_dim, units, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0,
                           bidirectional=True)
        h = 2 * units
        self.nod_head = nn.Linear(h, 1)
        self.self_head = nn.Linear(h, 3)
        self.partner_head = nn.Linear(h, 1)
        self.start_head = nn.Linear(h, 1) if start_head else None
        self.gest_head = nn.Linear(h, n_gest) if n_gest else None

    def forward(self, head, mimi_self=None, mimi_partner=None, has_self=None, has_partner=None, chunk=None,
                has_head=None, face=None):
        B, T, _ = head.shape
        x = head[..., :self.head_dim]
        if has_head is not None:
            x = x * has_head[:, None, None]
        h = self.window // 2
        xp = F.pad(x.transpose(1, 2), (h, h)).transpose(1, 2)  # zero padding at the ends
        win = xp.unfold(1, self.window, 1).permute(0, 1, 3, 2).reshape(B * T, self.window, -1)
        y, _ = self.rnn(win)
        y = y[:, h].reshape(B, T, -1)
        out = dict(nod=self.nod_head(y)[..., 0], self_cls=self.self_head(y), partner_vad=self.partner_head(y)[..., 0])
        if self.start_head is not None:
            out["start"] = self.start_head(y)[..., 0]
        if self.gest_head is not None:
            out["gest"] = self.gest_head(y)
        return out


def build_model(cfg):
    """cfg as saved in checkpoints; "arch": single-stream (default), dual-stream (VAP-style with partner video),
    or "kato" (Kato et al. dyadic audio model + head)."""
    cfg = dict(cfg)
    arch = cfg.pop("arch", "single")
    return {"dual": DualNodDetector, "kato": KatoNodDetector, "lstm": LSTMDetector, "winlstm": WindowLSTMDetector}.get(arch, NodDetector)(**cfg)
