"""Single-object propagation engine, ported from networks/engines/aot_engine.py.

The original AOTInferEngine split >10 objects across several AOTEngines and
merged their logits; with one object there is always exactly one engine, so
this is the AOTEngine inference path alone, with no object bookkeeping.
"""
import torch
import torch.nn.functional as F

from .model.basic import seq_to_2d


class AOTEngine:
    def __init__(self, aot_model, long_term_mem_gap):
        self.AOT = aot_model
        self.max_obj_num = aot_model.cfg.max_obj_num
        self.align_corners = aot_model.cfg.align_corners
        self.long_term_mem_gap = long_term_mem_gap
        self.reset()

    def reset(self):
        self.frame_step = 0
        self.last_mem_step = -1
        self.pos_emb = None
        self.enc_size_2d = None
        self.enc_hw = None
        self.input_size_2d = None
        self.long_term_memories = None
        self.short_term_memories = None
        self.curr_enc_embs = None
        self.curr_lstt_output = None

    def _id_emb(self, fg):
        """(1, 1, H, W) 0/1 mask -> ID embedding [enc_hw, 1, C].

        The ID bank expects background + 10 ID slots; the single object
        always takes slot 1, so the input is [1-fg, fg, 0 x 9].
        """
        ids = torch.arange(0, self.max_obj_num + 1, device=fg.device).view(1, -1, 1, 1)
        one_hot = (fg == ids).float().to(self.AOT.patch_wise_id_bank.weight.dtype)
        return self.AOT.get_id_emb(one_hot).view(1, -1, self.enc_hw).permute(2, 0, 1)

    def add_reference(self, img, fg):
        """img: (1, 3, H, W) at network size; fg: (1, 1, H, W) 0/1 float."""
        curr_enc_embs = self.AOT.encode_image(img)
        self.input_size_2d = img.size()[2:]
        self.enc_size_2d = curr_enc_embs[-1].size()[2:]
        self.enc_hw = self.enc_size_2d[0] * self.enc_size_2d[1]
        self.curr_enc_embs = curr_enc_embs

        self.pos_emb = self.AOT.get_pos_emb(curr_enc_embs[-1]).expand(1, -1, -1, -1).view(
            1, -1, self.enc_hw).permute(2, 0, 1).to(img.dtype)

        self.curr_lstt_output = self.AOT.LSTT_forward(curr_enc_embs, None, None,
                                                      self._id_emb(fg),
                                                      pos_emb=self.pos_emb,
                                                      size_2d=self.enc_size_2d)
        _, _, lstt_long_memories, lstt_short_memories = self.curr_lstt_output
        self.long_term_memories = lstt_long_memories
        self.short_term_memories = lstt_short_memories
        self.last_mem_step = self.frame_step

    def propagate(self, img):
        self.frame_step += 1
        self.curr_enc_embs = self.AOT.encode_image(img)
        self.curr_lstt_output = self.AOT.LSTT_forward(self.curr_enc_embs,
                                                      self.long_term_memories,
                                                      self.short_term_memories,
                                                      None,
                                                      pos_emb=self.pos_emb,
                                                      size_2d=self.enc_size_2d)

    def decode(self, output_size):
        """Background/foreground logits (1, 2, *output_size) for the current frame."""
        pred_id_logits = self.AOT.decode_id_logits(self.curr_lstt_output[0], self.curr_enc_embs)
        # Channels 2.. are ID slots no object uses; the original masked them
        # to -1e10 before the argmax, which is the same as dropping them.
        pred_id_logits = pred_id_logits[:, :2]
        return F.interpolate(pred_id_logits, size=output_size, mode="bilinear",
                             align_corners=self.align_corners)

    def update_memory(self, fg):
        """fg: (1, 1, H, W) 0/1 float at network size - the current prediction."""
        curr_id_emb = self._id_emb(fg)

        lstt_curr_memories = self.curr_lstt_output[1]
        lstt_curr_memories_2d = []
        for layer_idx in range(len(lstt_curr_memories)):
            curr_k, curr_v = self.AOT.LSTT.layers[layer_idx].fuse_key_value_id(
                lstt_curr_memories[layer_idx][0], lstt_curr_memories[layer_idx][1], curr_id_emb)
            lstt_curr_memories[layer_idx][0], lstt_curr_memories[layer_idx][1] = curr_k, curr_v
            lstt_curr_memories_2d.append([seq_to_2d(curr_k, self.enc_size_2d),
                                          seq_to_2d(curr_v, self.enc_size_2d)])
        self.short_term_memories = lstt_curr_memories_2d

        if self.frame_step - self.last_mem_step >= self.long_term_mem_gap:
            self._extend_long_term_memory(lstt_curr_memories)
            self.last_mem_step = self.frame_step

    def _extend_long_term_memory(self, new_long_term_memories):
        self.long_term_memories = [
            [torch.cat([new_e, last_e], dim=0) for new_e, last_e in zip(new_mem, last_mem)]
            for new_mem, last_mem in zip(new_long_term_memories, self.long_term_memories)
        ]
