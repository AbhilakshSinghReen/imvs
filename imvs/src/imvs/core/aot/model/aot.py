import torch.nn as nn

from .fpn import FPNSegmentationHead
from .norm import FrozenBatchNorm2d
from .position import PositionEmbeddingSine
from .resnet import ResNet50
from .transformer import LongShortTermTransformer


class AOT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.encoder = ResNet50(FrozenBatchNorm2d)
        self.encoder_projector = nn.Conv2d(cfg.encoder_dim[-1], cfg.embedding_dim, kernel_size=1)

        self.LSTT = LongShortTermTransformer(cfg.lstt_num, cfg.embedding_dim,
                                             cfg.self_heads, cfg.att_heads)

        self.decoder = FPNSegmentationHead(in_dim=cfg.embedding_dim * (cfg.lstt_num + 1),
                                           out_dim=cfg.max_obj_num + 1,
                                           hidden_dim=cfg.embedding_dim,
                                           shortcut_dims=cfg.encoder_dim,
                                           align_corners=cfg.align_corners)

        if cfg.align_corners:
            self.patch_wise_id_bank = nn.Conv2d(cfg.max_obj_num + 1, cfg.embedding_dim,
                                                kernel_size=17, stride=16, padding=8)
        else:
            self.patch_wise_id_bank = nn.Conv2d(cfg.max_obj_num + 1, cfg.embedding_dim,
                                                kernel_size=16, stride=16, padding=0)

        self.pos_generator = PositionEmbeddingSine(cfg.embedding_dim // 2, normalize=True)

    def get_pos_emb(self, x):
        return self.pos_generator(x)

    def get_id_emb(self, x):
        return self.patch_wise_id_bank(x)

    def encode_image(self, img):
        xs = self.encoder(img)
        xs[-1] = self.encoder_projector(xs[-1])
        return xs

    def decode_id_logits(self, lstt_emb, shortcuts):
        n, c, h, w = shortcuts[-1].size()
        decoder_inputs = [shortcuts[-1]]
        for emb in lstt_emb:
            decoder_inputs.append(emb.view(h, w, n, c).permute(2, 3, 0, 1))
        return self.decoder(decoder_inputs, shortcuts)

    def LSTT_forward(self, curr_embs, long_term_memories, short_term_memories,
                     curr_id_emb=None, pos_emb=None, size_2d=(30, 30)):
        n, c, h, w = curr_embs[-1].size()
        curr_emb = curr_embs[-1].view(n, c, h * w).permute(2, 0, 1)
        lstt_embs, lstt_memories = self.LSTT(curr_emb, long_term_memories, short_term_memories,
                                             curr_id_emb, pos_emb, size_2d)
        lstt_curr_memories, lstt_long_memories, lstt_short_memories = zip(*lstt_memories)
        return lstt_embs, lstt_curr_memories, lstt_long_memories, lstt_short_memories
