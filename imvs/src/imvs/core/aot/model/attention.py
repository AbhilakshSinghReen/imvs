import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiheadAttention(nn.Module):
    """Global multi-head attention over [T, bs, C] sequences."""

    def __init__(self, d_model, num_head=8, use_linear=True):
        super().__init__()
        self.d_model = d_model
        self.num_head = num_head
        self.hidden_dim = d_model // num_head
        self.T = self.hidden_dim**0.5
        self.use_linear = use_linear

        if use_linear:
            self.linear_Q = nn.Linear(d_model, d_model)
            self.linear_K = nn.Linear(d_model, d_model)
            self.linear_V = nn.Linear(d_model, d_model)

        self.projection = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V):
        num_head = self.num_head
        hidden_dim = self.hidden_dim
        bs = Q.size()[1]

        if self.use_linear:
            Q = self.linear_Q(Q)
            K = self.linear_K(K)
            V = self.linear_V(V)

        Q = Q / self.T

        Q = Q.view(-1, bs, num_head, hidden_dim).permute(1, 2, 0, 3)
        K = K.view(-1, bs, num_head, hidden_dim).permute(1, 2, 3, 0)
        V = V.view(-1, bs, num_head, hidden_dim).permute(1, 2, 0, 3)

        attn = torch.softmax(Q @ K, dim=-1)

        outputs = (attn @ V).permute(2, 0, 1, 3)
        outputs = outputs.reshape(-1, bs, self.d_model)
        return self.projection(outputs)


class MultiheadLocalAttention(nn.Module):
    """Local (windowed) attention over [n, C, h, w] maps, pure PyTorch.

    Port of the original MultiheadLocalAttentionV3 - the variant the original
    code uses when spatial_correlation_sampler is not installed, which is the
    case in the environment the golden outputs were captured in.
    """

    def __init__(self, d_model, num_head, max_dis=7):
        super().__init__()
        self.window_size = 2 * max_dis + 1
        self.max_dis = max_dis
        self.num_head = num_head
        self.T = ((d_model / num_head)**0.5)

        self.relative_emb_k = nn.Conv2d(d_model, num_head * self.window_size * self.window_size,
                                        kernel_size=1, groups=num_head)
        self.relative_emb_v = nn.Parameter(
            torch.zeros([self.num_head, d_model // self.num_head,
                         self.window_size * self.window_size]))

        self.projection = nn.Linear(d_model, d_model)

        self.padded_local_mask = None
        self.last_size_2d = None

    def forward(self, q, k, v):
        n, c, h, w = q.size()
        hidden_dim = c // self.num_head

        relative_emb = self.relative_emb_k(q)
        relative_emb = relative_emb.view(n, self.num_head, self.window_size * self.window_size,
                                         h * w)
        padded_local_mask = self.compute_mask(h, w, device=q.device)
        qk_mask = (~padded_local_mask).float()

        q = q / self.T

        q = q.view(-1, self.num_head, hidden_dim, h * w)
        k = k.view(-1, self.num_head, hidden_dim, h * w)
        v = v.view(-1, self.num_head, hidden_dim, h * w)

        qk = q.transpose(-1, -2) @ k  # [B, nH, kL, qL]

        pad_pixel = self.max_dis
        padded_qk = F.pad(qk.view(-1, self.num_head, h * w, h, w),
                          (pad_pixel, pad_pixel, pad_pixel, pad_pixel),
                          mode='constant',
                          value=-1e+8 if qk.dtype == torch.float32 else -1e+4)

        qk_mask = qk_mask * 1e+8 if padded_qk.dtype == torch.float32 else qk_mask * 1e+4
        padded_qk = padded_qk - qk_mask

        local_index = padded_local_mask.expand(n, self.num_head, -1, -1, -1)
        padded_qk[local_index] += relative_emb.transpose(-1, -2).reshape(-1)

        local_qk = padded_qk[local_index]

        global_qk = padded_qk[:, :, :, self.max_dis:-self.max_dis,
                              self.max_dis:-self.max_dis].reshape(n, self.num_head, h * w, h * w)

        local_attn = torch.softmax(
            local_qk.reshape(n, self.num_head, h * w, self.window_size * self.window_size), dim=3)
        global_attn = torch.softmax(global_qk, dim=3)

        agg_bias = torch.einsum('bhnw,hcw->bhnc', local_attn, self.relative_emb_v)

        agg_value = (global_attn @ v.transpose(-2, -1))

        output = (agg_value + agg_bias).permute(2, 0, 1, 3).reshape(h * w, n, c)
        output = self.projection(output)

        self.last_size_2d = (h, w)
        return output

    def compute_mask(self, height, width, device=None):
        if self.padded_local_mask is not None and (height, width) == self.last_size_2d:
            return self.padded_local_mask

        pad_height = height + 2 * self.max_dis
        pad_width = width + 2 * self.max_dis
        ky, kx = torch.meshgrid([torch.arange(0, pad_height, device=device),
                                 torch.arange(0, pad_width, device=device)], indexing='ij')
        qy, qx = torch.meshgrid([torch.arange(0, height, device=device),
                                 torch.arange(0, width, device=device)], indexing='ij')

        offset_y = qy.reshape(-1, 1) - ky.reshape(1, -1) + self.max_dis
        offset_x = qx.reshape(-1, 1) - kx.reshape(1, -1) + self.max_dis
        padded_local_mask = (offset_y.abs() <= self.max_dis) & (offset_x.abs() <= self.max_dis)
        self.padded_local_mask = padded_local_mask.view(1, 1, height * width,
                                                        pad_height, pad_width)
        return self.padded_local_mask
