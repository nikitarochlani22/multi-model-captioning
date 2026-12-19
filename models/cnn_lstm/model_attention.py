"""
models/cnn_lstm/model_attention.py
Show, Attend and Tell (Xu et al., 2015): at every word the LSTM looks at the
7x7 = 49 ResNet50 regions with soft attention. The ResNet50 is frozen (features precomputed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionCaptionModel(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, proj_dim=512, embed_dim=256,
                 hidden_dim=512, attn_dim=256, dropout=0.5, pad_id=0, alpha_c=1.0):
        super().__init__()
        self.alpha_c = alpha_c
        self.feat_proj = nn.Linear(feat_dim, proj_dim)          # 2048 -> 512 per region
        self.init_h = nn.Linear(proj_dim, hidden_dim)
        self.init_c = nn.Linear(proj_dim, hidden_dim)
        self.att_v = nn.Linear(proj_dim, attn_dim)               # attention: regions
        self.att_h = nn.Linear(hidden_dim, attn_dim)             # attention: LSTM memory
        self.att_out = nn.Linear(attn_dim, 1)
        self.f_beta = nn.Linear(hidden_dim, proj_dim)            # gate: how much to look
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTMCell(embed_dim + proj_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.last_alphas = None

    # ----- building blocks -----
    def encode(self, feats):
        """feats [B, 49, 2048] -> V [B, 49, 512], Vp [B, 49, attn_dim], initial (h, c)"""
        V = self.dropout(F.relu(self.feat_proj(feats.float())))
        mean = V.mean(dim=1)
        state = (torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean)))
        return V, self.att_v(V), state

    def attend(self, V, Vp, h):
        """-> context [B, 512] (gated weighted mix of regions), weights [B, 49]"""
        e = self.att_out(torch.tanh(Vp + self.att_h(h).unsqueeze(1))).squeeze(2)
        alpha = torch.softmax(e, dim=1)
        context = (alpha.unsqueeze(2) * V).sum(dim=1)
        return torch.sigmoid(self.f_beta(h)) * context, alpha

    # ----- training (teacher forcing) -----
    def forward(self, feats, caps):
        """feats [B, 49, 2048], caps [B, L] -> logits [B, L-1, vocab] (predicts caps[:, 1:])"""
        V, Vp, (h, c) = self.encode(feats)
        words = self.dropout(self.embed(caps[:, :-1]))
        logits, alphas = [], []
        for t in range(words.size(1)):
            context, alpha = self.attend(V, Vp, h)
            h, c = self.lstm(torch.cat([words[:, t], context], dim=1), (h, c))
            logits.append(self.fc(self.dropout(h)))
            alphas.append(alpha)
        self.last_alphas = torch.stack(alphas, dim=1)            # [B, T, 49]
        return torch.stack(logits, dim=1)

    def aux_loss(self):
        """Doubly stochastic attention: each region should get ~1 total attention over the caption."""
        return self.alpha_c * ((1.0 - self.last_alphas.sum(dim=1)) ** 2).mean()

    # ----- generation (beam search, <unk> blocked) -----
    def _step(self, token_id, state, V, Vp):
        emb = self.embed(torch.tensor([token_id], device=V.device))
        context, alpha = self.attend(V, Vp, state[0])
        h, c = self.lstm(torch.cat([emb, context], dim=1), state)
        return F.log_softmax(self.fc(h), dim=-1)[0], (h, c), alpha[0]

    @torch.no_grad()
    def generate(self, feats, vocab, beam_size=3, max_len=30, return_attention=False):
        """feats [N, 49, 2048] -> list of captions (and attention maps [words, 49] if asked)."""
        self.eval()
        out = [self._beam(f, vocab, beam_size, max_len) for f in feats]
        return out if return_attention else [cap for cap, _ in out]

    def _beam(self, feat, vocab, k, max_len):
        V, Vp, state = self.encode(feat.unsqueeze(0))
        blocked = [vocab.unk_id, vocab.pad_id, vocab.start_id]
        beams = [(0.0, [vocab.start_id], state, [])]   # (log-prob, tokens, state, attention maps)
        finished = []
        for _ in range(max_len):
            candidates = []
            for score, seq, st, maps in beams:
                logp, new_st, alpha = self._step(seq[-1], st, V, Vp)
                logp[blocked] = float("-inf")
                top = logp.topk(k)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    candidates.append((score + lp, seq + [idx], new_st, maps + [alpha.cpu()]))
            candidates.sort(key=lambda c: c[0], reverse=True)
            beams = []
            for cand in candidates:
                (finished if cand[1][-1] == vocab.end_id else beams).append(cand)
                if len(beams) == k:
                    break
            if len(finished) >= k or not beams:
                break
        pool = finished or beams
        best = max(pool, key=lambda c: c[0] / (len(c[1]) - 1))
        return vocab.decode(best[1]), torch.stack(best[3]) if best[3] else None