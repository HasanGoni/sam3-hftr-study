"""SAM3-HFTR — reproduction of arXiv 2612.33088 (AAAI-27) from the paper text.

No official code was released (the repo is a README-only stub), so every component
below was implemented from the paper and verified step-by-step against the real SAM3
encoder (see notebooks/hftr_from_paper.ipynb). Each docstring cites the paper equation
and the check that validated it.

Verified properties (GB10, torch 2.13.0+cu130):
  - Haar DWT: round-trip ~1e-6, Parseval energy, HL/LH directional selectivity.
  - Semantic gate: opens on foreground (~0.98), closes on background (~0.04).
  - Residual adapters zero-init => output bit-identical to vanilla SimpleFPN until trained.
  - External path touches only P0/P1; internal path (via S4) changes all pyramid levels.

Usage:
    from sam3_hftr import SAM3HFTR, hftr_enhance
    modules = SAM3HFTR(c_s0=1024, c_s4=1024, c_p=256).cuda().eval()
    pyramid = modules(image, s0, s4, neck_convs)          # enhanced P0..P3
    # or the one-call helper:
    pyramid = hftr_enhance(image, s0, s4, neck_convs, modules)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Orthonormal Haar DWT (paper Eq. 2 / 3)
# --------------------------------------------------------------------------- #
def haar_dwt(x):
    """Orthonormal 2-D Haar DWT (Eq. 2). pixel_unshuffle channel order = c*4 + (r*2+col).

    Verified: round-trip max err ~4.8e-07, Parseval energy preserved, and a vertical
    edge concentrates in HL while a horizontal edge concentrates in LH.
    """
    B, C, H, W = x.shape
    p = F.pixel_unshuffle(x, 2).view(B, C, 4, H // 2, W // 2)   # (B,C,4,h,w)
    a, b, c_, d = p.unbind(2)
    s = 0.5
    LL = s * (a + b + c_ + d)
    HL = s * (a - b + c_ - d)
    LH = s * (a + b - c_ - d)
    HH = s * (a - b - c_ + d)
    return LL, HL, LH, HH


def haar_idwt(ll, hl, lh, hh):
    """Inverse of haar_dwt (Eq. 3). Verified: exact inverse of haar_dwt."""
    s = 0.5
    a = s * (ll + hl + lh + hh)
    b = s * (ll - hl + lh - hh)
    c = s * (ll + hl - lh - hh)
    d = s * (ll - hl - lh + hh)
    B, C, h, w = ll.shape
    p = torch.stack([a, b, c, d], dim=1)
    p = p.permute(0, 2, 1, 3, 4).reshape(B, 4 * C, h, w)
    return F.pixel_shuffle(p, 2)


# --------------------------------------------------------------------------- #
# 2. Internal HF extractor W_in (Eqs. 2-4)
# --------------------------------------------------------------------------- #
class InternalHFExtractor(nn.Module):
    """W_in: Conv1x1 -> Haar DWT -> IDWT reconstructions -> concat -> psi_f.

    Verified: keeps S0 spatial size, near-zero on flat input, edge-localized response,
    gradients reach S0.
    """

    def __init__(self, c_in, c_e, c_out):
        super().__init__()
        self.compress = nn.Conv2d(c_in, c_e, 1)
        self.psi_f = nn.Sequential(
            nn.Conv2d(4 * c_e, c_e, 3, padding=1), nn.GELU(), nn.Conv2d(c_e, c_out, 1)
        )

    def forward(self, s0):
        e = self.compress(s0)
        ll, hl, lh, hh = haar_dwt(e)
        z = torch.zeros_like(ll)
        r_all = haar_idwt(z, hl, lh, hh)
        r_hl = haar_idwt(z, hl, z, z)
        r_lh = haar_idwt(z, z, lh, z)
        r_hh = haar_idwt(z, z, z, hh)
        return self.psi_f(torch.cat([r_all, r_hl, r_lh, r_hh], dim=1))


# --------------------------------------------------------------------------- #
# 3. Shared semantic gate G(S4, H) (Eqs. 5-9)
# --------------------------------------------------------------------------- #
class SemanticGate(nn.Module):
    """Regional fg/bg prototypes from S4, cosine gate on an HF candidate.

    Verified: opens on the foreground side (~0.98), closes on the background side
    (~0.04); gradients reach both H and S4.
    """

    def __init__(self, c_sem, c_hf, d=64, m=12, rho=0.3, alpha=4.0):
        super().__init__()
        self.m, self.rho, self.alpha = m, rho, alpha
        self.proj_sem = nn.Conv2d(c_sem, d, 1)
        self.proj_hf = nn.Conv2d(c_hf, d, 1)

    def forward(self, s4, h):
        B, _, hs, ws = h.shape
        zd = F.adaptive_avg_pool2d(s4, self.m)
        z = self.proj_sem(zd).flatten(2).transpose(1, 2)
        N = z.shape[1]
        p = F.normalize(z, dim=-1)
        e = z.norm(dim=-1)                                  # energy BEFORE normalization
        k = max(1, int(round(self.rho * N)))
        idx = e.topk(k, dim=-1).indices
        fg = torch.zeros_like(e, dtype=torch.bool).scatter_(1, idx, True)
        fm = fg[:, :, None].float()
        p_fg = F.normalize((p * fm).sum(1) / k, dim=-1)
        p_bg = F.normalize((p * (1 - fm)).sum(1) / (N - k), dim=-1)
        q = F.normalize(self.proj_hf(h).flatten(2).transpose(1, 2), dim=-1)
        s_in = (q * p_fg[:, None]).sum(-1) - (q * p_bg[:, None]).sum(-1)
        g = torch.sigmoid(self.alpha * s_in).view(B, 1, hs, ws)
        # internal math runs in fp32 (promotion above); return in h's dtype so a bf16
        # downstream conv never receives an fp32 input (no-op when h is fp32)
        return (g * h).to(h.dtype), g.to(h.dtype)


# --------------------------------------------------------------------------- #
# 4. Internal path (Eq. 10)
# --------------------------------------------------------------------------- #
class InternalPath(nn.Module):
    """W_in(S0) -> gate -> adapter A_in -> residual into S4. Zero-init A_in => identity."""

    def __init__(self, c_s0, c_s4, d=64, alpha=4.0):
        super().__init__()
        self.w_in = InternalHFExtractor(c_s0, c_s0 // 2, c_s4)
        self.gate = SemanticGate(c_s4, c_s4, d=d, alpha=alpha)
        self.a_in = nn.Conv2d(c_s4, c_s4, 3, padding=1)
        nn.init.zeros_(self.a_in.weight)
        nn.init.zeros_(self.a_in.bias)

    def forward(self, s0, s4):
        s0r = (
            F.interpolate(s0, size=s4.shape[-2:], mode="bilinear", align_corners=False)
            if s0.shape[-2:] != s4.shape[-2:]
            else s0
        )
        h_in = self.w_in(s0r)
        h_tilde, _ = self.gate(s4, h_in)
        return s4 + self.a_in(h_tilde), h_tilde


# --------------------------------------------------------------------------- #
# 5. External HF prior (Eqs. 11-12)
# --------------------------------------------------------------------------- #
def to_luminance(img):
    """BT.601 luminance. Verified: pure R/G/B -> 0.299/0.587/0.114."""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def gabor_bank(img, thetas=(0, 45, 90, 135), sigma=2.0, lam=5.0):
    """Multi-orientation Gabor filtering (Eq. 11), device-aware, fixed 7x7 kernels.

    Verified: dominant orientation tracks the edge-line direction on sinusoidal gratings.
    """
    dev, dt = img.device, img.dtype
    grid = torch.arange(-3, 4, dtype=torch.float32, device=dev)
    xx, yy = torch.meshgrid(grid, grid, indexing="xy")
    ks = []
    for th in thetas:
        t = torch.tensor(th * 3.141592653589793 / 180, device=dev)
        xp = xx * t.cos() + yy * t.sin()
        yp = -xx * t.sin() + yy * t.cos()
        ks.append(
            torch.exp(-(xp ** 2 + yp ** 2) / (2 * sigma ** 2))
            * torch.cos(2 * 3.141592653589793 * xp / lam)
        )
    K = torch.stack(ks).to(dt)
    B, _, H, W = img.shape
    X = img.reshape(B * 3, 1, H, W)
    R = F.conv2d(X, K.reshape(len(thetas), 1, 7, 7), padding=3)
    return R.reshape(B, 3, len(thetas), H, W).mean(1)


def freq_hf(img_y, cutoff=0.1):
    """Frequency-domain HF response (Eq. 11): FFT, kill low-freq disk, IFFT real.

    Device- AND dtype-aware: the FFT runs in fp32 and is cast back, because cuFFT rejects
    bf16/fp16. For fp32 input this is a no-op cast.
    Verified: constant image -> ~0; thin line -> localized.
    """
    dt = img_y.dtype
    y = img_y[:, 0].float()
    H, W = y.shape[-2], y.shape[-1]
    Fk = torch.fft.fft2(y)
    fy = torch.fft.fftfreq(H, device=Fk.device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=Fk.device).view(1, -1)
    mask = ((fy ** 2 + fx ** 2) > cutoff ** 2).to(Fk.dtype)
    return torch.fft.ifft2(Fk * mask).real.unsqueeze(1).to(dt)


class ExternalHFPrior(nn.Module):
    """F_b = E_hf(Concat[F_gab, F_freq]) (Eq. 12)."""

    def __init__(self, c_out=16, n_theta=4):
        super().__init__()
        self.n_theta = n_theta
        self.e_hf = nn.Sequential(
            nn.Conv2d(n_theta + 1, c_out, 3, padding=1), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )

    def forward(self, img):
        y = to_luminance(img)
        gab = gabor_bank(img)
        frq = freq_hf(y)
        return self.e_hf(torch.cat([gab, frq], dim=1)), y, gab, frq


# --------------------------------------------------------------------------- #
# 6. External path (Eqs. 13-15)
# --------------------------------------------------------------------------- #
class ExternalPath(nn.Module):
    """Image HF prior -> per-branch W_out -> shared gate -> residual into P0, P1 (P2 untouched).

    Verified: zero-init => P0'/P1' identical; gradients reach image/S4/P0/P1.
    """

    def __init__(self, c_p, d=64, alpha=4.0, c_prior=16):
        super().__init__()
        self.prior = ExternalHFPrior(c_out=c_prior)
        self.gate = SemanticGate(c_p, c_p, d=d, alpha=alpha)
        self.w_out = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_prior + 1, c_p, 3, padding=1), nn.GELU(), nn.Conv2d(c_p, c_p, 3, padding=1)
            )
            for _ in range(2)
        ])
        self.a_out = nn.ModuleList([nn.Conv2d(c_p, c_p, 3, padding=1) for _ in range(2)])
        for a in self.a_out:
            nn.init.zeros_(a.weight)
            nn.init.zeros_(a.bias)

    def forward(self, img, s4, p0, p1):
        f_b, y, _, _ = self.prior(img)
        outs = []
        for i, p in enumerate([p0, p1]):
            fr = F.interpolate(f_b, size=p.shape[-2:], mode="bilinear", align_corners=False)
            yr = F.interpolate(y, size=p.shape[-2:], mode="bilinear", align_corners=False)
            h_i = self.w_out[i](torch.cat([fr, yr], dim=1))
            h_t, _ = self.gate(s4, h_i)
            outs.append(p + self.a_out[i](h_t))
        return outs[0], outs[1]


# --------------------------------------------------------------------------- #
# 8. Multi-scale gate supervision loss (Eqs. 16-18)
# --------------------------------------------------------------------------- #
class GateSupervisionLoss(nn.Module):
    """L_msg from boundary-band (L_pos) and far-background (L_bg) + margin terms.

    Verified: a "good" gate (fires on the boundary) scores lower than an inverted gate.
    """

    def __init__(self, boundary=5, far=15, margin=0.5, lp=1.0, lb=1.0, lm=0.5):
        super().__init__()
        self.boundary, self.far, self.margin = boundary, far, margin
        self.lp, self.lb, self.lm = lp, lb, lm

    @staticmethod
    def _dilate(m, k):
        return F.max_pool2d(m, k, stride=1, padding=k // 2)

    @staticmethod
    def _erode(m, k):
        return -F.max_pool2d(-m, k, stride=1, padding=k // 2)

    def forward(self, gt, gates):
        total = 0.0
        logs = []
        for g in gates:
            gt_s = F.interpolate(gt, size=g.shape[-2:], mode="nearest")
            E = (self._dilate(gt_s, self.boundary) - self._erode(gt_s, self.boundary)).clamp(0, 1)
            Fbg = (1 - self._dilate(gt_s, self.far)).clamp(0, 1)
            ne = E.sum().clamp(min=1.0)
            nf = Fbg.sum().clamp(min=1.0)
            mean_E = (g * E).sum() / ne
            mean_F = (g * Fbg).sum() / nf
            L_pos = ((1 - g) ** 2 * E).sum() / ne
            L_bg = (g ** 2 * Fbg).sum() / nf
            L_mar = F.relu(self.margin - (mean_E - mean_F))
            total = total + self.lp * L_pos + self.lb * L_bg + self.lm * L_mar
            logs.append(dict(
                E_px=int(E.sum().item()), F_px=int(Fbg.sum().item()),
                mean_E=round(mean_E.item(), 3), mean_F=round(mean_F.item(), 3),
                L_pos=round(L_pos.item(), 4), L_bg=round(L_bg.item(), 4),
                L_margin=round(L_mar.item(), 4),
            ))
        return total, logs


# --------------------------------------------------------------------------- #
# 9. Consolidated module + one-call helper
# --------------------------------------------------------------------------- #
class SAM3HFTR(nn.Module):
    """Full SAM3-HFTR: internal DWT path into S4 + external image-prior path into P0/P1,
    shared semantic gate, residual adapters zero-init (bit-identical to vanilla until trained).

    Args:
        c_s0, c_s4: channel counts of the encoder's shallow / deep taps (SAM3 ViT: 1024 / 1024).
        c_p: pyramid feature channels (SAM3 SimpleFPN: 256).
        d: gate token dim.  alpha: gate sigmoid sharpness.  c_prior: external prior channels.
    """

    def __init__(self, c_s0, c_s4, c_p, d=64, alpha=4.0, c_prior=16):
        super().__init__()
        self.c_prior = c_prior
        self.w_in = InternalHFExtractor(c_s0, c_s0 // 2, c_s4)
        self.gate_int = SemanticGate(c_s4, c_s4, d=d, alpha=alpha)
        self.a_in = nn.Conv2d(c_s4, c_s4, 3, padding=1)
        self.prior = ExternalHFPrior(c_out=c_prior)
        self.gate_ext = SemanticGate(c_s4, c_p, d=d, alpha=alpha)
        self.w_out = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_prior + 1, c_p, 3, padding=1), nn.GELU(), nn.Conv2d(c_p, c_p, 3, padding=1)
            )
            for _ in range(2)
        ])
        self.a_out = nn.ModuleList([nn.Conv2d(c_p, c_p, 3, padding=1) for _ in range(2)])
        for m in [self.a_in] + list(self.a_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # shared gate: external path reuses the internal gate's S4 prototype side
        self.gate_ext.proj_sem.load_state_dict(self.gate_int.proj_sem.state_dict())

    def forward(self, image, s0, s4, neck_convs):
        s0r = (
            F.interpolate(s0, size=s4.shape[-2:], mode="bilinear", align_corners=False)
            if s0.shape[-2:] != s4.shape[-2:]
            else s0
        )
        h_in = self.w_in(s0r)
        h_t, _ = self.gate_int(s4, h_in)
        s4_t = s4 + self.a_in(h_t)
        pyr = [conv(s4_t) for conv in neck_convs]            # SimpleFPN on enhanced S4
        f_b, y, _, _ = self.prior(image)
        for i in range(2):                                   # external path: P0, P1 only
            fr = F.interpolate(f_b, size=pyr[i].shape[-2:], mode="bilinear", align_corners=False)
            yr = F.interpolate(y, size=pyr[i].shape[-2:], mode="bilinear", align_corners=False)
            h_i = self.w_out[i](torch.cat([fr, yr], dim=1))
            h_t2, _ = self.gate_ext(s4, h_i)
            pyr[i] = pyr[i] + self.a_out[i](h_t2)
        return pyr


def hftr_enhance(image, s0, s4, neck_convs, modules):
    """One-call helper: run a SAM3HFTR module over encoder taps.

    Args:
        image: (B,3,H,W) input image (used by the external prior).
        s0: shallow encoder tap (SAM3 ViT block-7 output).
        s4: deep encoder tap (SAM3 ViT block-31 output, ln_post-applied).
        neck_convs: the frozen SimpleFPN branch convs (SAM3 `neck.convs`).
        modules: an initialized SAM3HFTR instance.
    Returns:
        Enhanced pyramid list [P0', P1', P2', P3'].
    """
    return modules(image, s0, s4, neck_convs)
