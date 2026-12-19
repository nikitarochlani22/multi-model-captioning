"""
models/cnn_lstm/model.py
Show-and-Tell style captioner: image vector -> LSTM -> words.
The ResNet50 is NOT here: its features are precomputed (frozen encoder).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, embed_dim=256,
                 hidden_dim=512, dropout=0.5, pad_id=0, use_bn=False):
        super().__init__()
        self.img_proj = nn.Linear(feat_dim, embed_dim)           # 2048 -> 256
        self.img_bn = nn.BatchNorm1d(embed_dim) if use_bn else nn.Identity()          # 2048 -> 256
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)              # 512 -> vocab scores

    def forward(self, feats, caps):
        """
        Training with teacher forcing.
        feats: [B, 2048]   caps: [B, L] = <start> w1 ... wn <end> <pad>...
        LSTM inputs:  image, <start>, w1, ..., (everything except the last token)
        Predictions:  ignore step 0 (image), then w1, ..., <end>
        Returns logits [B, L-1, vocab] to compare with caps[:, 1:].
        """
        img = self.dropout(self.img_bn(self.img_proj(feats))).unsqueeze(1)    # [B, 1, 256]
        words = self.dropout(self.embed(caps[:, :-1]))           # [B, L-1, 256]
        out, _ = self.lstm(torch.cat([img, words], dim=1))       # [B, L, 512]
        return self.fc(self.dropout(out[:, 1:]))                 # [B, L-1, vocab]

    # ---------- generation ----------
    def _next_logprobs(self, token_id, state, device):
        emb = self.embed(torch.tensor([[token_id]], device=device))
        out, state = self.lstm(emb, state)
        return F.log_softmax(self.fc(out[:, -1]), dim=-1)[0], state

    @torch.no_grad()
    def generate(self, feats, vocab, beam_size=3, max_len=30):
        """feats: [N, 2048] -> list of N caption strings (beam search, <unk> blocked)."""
        self.eval()
        return [self._beam(f, vocab, beam_size, max_len) for f in feats]

    def _beam(self, feat, vocab, k, max_len):
        device = feat.device
        img = self.img_bn(self.img_proj(feat.float().unsqueeze(0))).unsqueeze(1)   # [1, 1, 256]
        _, state = self.lstm(img)                                     # the LSTM "sees" the image
        blocked = [vocab.unk_id, vocab.pad_id, vocab.start_id]

        beams = [(0.0, [vocab.start_id], state)]   # (total log-prob, tokens, LSTM state)
        finished = []
        for _ in range(max_len):
            candidates = []
            for score, seq, st in beams:
                logp, new_st = self._next_logprobs(seq[-1], st, device)
                logp[blocked] = float("-inf")                         # never write <unk>
                top = logp.topk(k)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    candidates.append((score + lp, seq + [idx], new_st))
            candidates.sort(key=lambda c: c[0], reverse=True)
            beams = []
            for c in candidates:
                if c[1][-1] == vocab.end_id:
                    finished.append(c)
                else:
                    beams.append(c)
                if len(beams) == k:
                    break
            if len(finished) >= k or not beams:
                break

        pool = finished or beams
        best = max(pool, key=lambda c: c[0] / (len(c[1]) - 1))       # length-normalized
        return vocab.decode(best[1])