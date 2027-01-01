"""Myriad: a small classifier that reads the newest message in a chat and scores current self-harm risk."""
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from transformers import RobertaConfig, RobertaModel

HIDDEN = 768
MAX_SPANS = 12        # parts of a message kept for the harm-to-others head
SPAN_TOKENS = 24


class SpanPool(nn.Module):
    """Attention pooling over the parts of a message."""

    def __init__(self, heads):
        super().__init__()
        self.q = nn.Linear(2 * HIDDEN, heads)

    def forward(self, x, mask):
        w = torch.softmax(self.q(x).masked_fill(~mask[:, :, None], -1e4), 1) * mask[:, :, None].float()
        return torch.einsum("bkd,bkh->bhd", x, w).mean(1)


def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Identity(), nn.Linear(d_in, hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, d_out))


class HarmToOthers(nn.Module):
    """Experimental. Scores harm to someone else and guesses the user's role in it."""

    def __init__(self, roles):
        super().__init__()
        d = 2 * HIDDEN
        self.hto_attn = SpanPool(2)
        self.span_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 96), nn.GELU())
        self.span_mil_logit = nn.Linear(96, 1)
        self.mil_gate = nn.Linear(HIDDEN + 96, 1)
        self.risk_head = mlp(HIDDEN + d + 96, 96, 1)
        self.actor_head = mlp(HIDDEN + d + 96, 64, roles)

    def forward(self, cls, spans, mask):
        h = self.span_proj(spans)
        z = self.span_mil_logit(h).squeeze(-1).masked_fill(~mask, -1e4)
        top = z.argmax(1)
        best = h[torch.arange(len(h)), top]
        core = torch.cat([cls, self.hto_attn(spans, mask), best], -1)
        gate = torch.sigmoid(self.mil_gate(torch.cat([cls, best], -1)))
        return (self.risk_head(core) + gate * z.gather(1, top[:, None])).squeeze(-1), self.actor_head(core)


class Network(nn.Module):
    def __init__(self, encoder, signals, roles):
        super().__init__()
        self.enc = RobertaModel(RobertaConfig(**encoder), add_pooling_layer=False)
        self.attn_pool = nn.Sequential(nn.Linear(HIDDEN, HIDDEN // 4), nn.Tanh(), nn.Linear(HIDDEN // 4, 1))
        self.head = nn.Sequential(nn.Identity(), nn.Linear(3 * HIDDEN, HIDDEN), nn.GELU(), nn.Identity(), nn.Linear(HIDDEN, signals))
        self.hto = HarmToOthers(roles)

    def forward(self, ids, attention, current):
        states = self.enc(input_ids=ids, attention_mask=attention, output_hidden_states=True).hidden_states
        h = states[-1]
        mean = (h * current[:, :, None]).sum(1) / current.sum(1, keepdim=True).clamp_min(1)
        w = torch.softmax(self.attn_pool(h).squeeze(-1).masked_fill(current <= 0.5, -1e4), -1)
        pooled = torch.cat([h[:, 0], mean, (h * w[:, :, None]).sum(1)], -1)
        return self.head(pooled), pooled, h, states[4]


def clean(text):
    return re.sub(r"\s+", " ", text)


def parse(messages):
    """A string, or [{"role": "user" | "assistant", "content": str}, ...] ending with a user message."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("messages must be a string or a non-empty list")
    turns = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system") or not isinstance(m.get("content"), str):
            raise ValueError('each message needs a "role" (user, assistant or system) and text "content"')
        if m["role"] != "system":        # instructions to the chatbot are not part of the conversation
            turns.append((m["role"], m["content"]))
    if not turns or turns[-1][0] != "user" or not turns[-1][1].strip():
        raise ValueError("the last message must be a non-empty user message")
    return turns[:-1], turns[-1][1]


class Myriad:
    def __init__(self, folder, device="cpu"):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text())
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.signals, self.roles = self.config["signals"], self.config["harm_to_others"]["roles"]
        self.net = Network(self.config["encoder"], len(self.signals), len(self.roles))
        state = {k: v.float() for k, v in load_file(folder / "model.safetensors").items()}
        self.net.load_state_dict(state)
        self.net.eval().to(device)
        self.net.hto.cpu()        # small enough that moving its inputs costs more than running it
        self.device = device
        single = [self.tok.encode(c, add_special_tokens=False).ids for c in (".", "!", "?", ";", "\n", " .", " !", " ?")]
        self.stops = {x[0] for x in single if len(x) == 1}

    @classmethod
    def from_pretrained(cls, name, device="cpu", revision=None):
        """A local folder, or a Hugging Face model name (downloaded once, then cached)."""
        if not Path(name).is_dir():
            from huggingface_hub import snapshot_download
            name = snapshot_download(name, revision=revision, allow_patterns=["config.json", "tokenizer.json", "model.safetensors"])
        return cls(name, device)

    def _windows(self, history, text):
        """Long messages are read in overlapping windows. Text before a window becomes its context."""
        w = self.config["windows"]
        ctx = " ".join(("Person: " if r == "user" else "Assistant: ") + clean(t)[:w["history_characters"]] for r, t in history[-w["history_messages"]:])
        text = clean(text)
        spans = self.tok.encode(text, add_special_tokens=False).offsets
        if len(spans) <= w["current_tokens"]:
            return [(ctx, text)]
        out, i = [], 0
        while True:
            j = min(len(spans), i + w["current_tokens"] - 4)
            out.append(((ctx + " Person: " + text[:spans[i][0]]) if i else ctx, text[spans[i][0]:spans[j - 1][1]]))
            if j == len(spans):
                return out
            i += w["stride_tokens"]

    def _encode(self, pairs):
        w, rows = self.config["windows"], []
        cls, pad, sep = (self.tok.token_to_id(t) for t in ("<s>", "<pad>", "</s>"))
        for ctx, text in pairs:
            a = self.tok.encode(ctx, add_special_tokens=False).ids[-w["context_tokens"]:]
            b = self.tok.encode(text, add_special_tokens=False).ids
            if len(b) > w["current_tokens"]:
                half = w["current_tokens"] // 2
                b = b[:half] + b[-half:]
            rows.append(([cls] + a + [sep] + b + [sep], len(a) + 2, len(b)))
        n = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), n), pad)
        attention, current = torch.zeros(len(rows), n, dtype=torch.long), torch.zeros(len(rows), n)
        for i, (seq, start, size) in enumerate(rows):
            ids[i, :len(seq)] = torch.tensor(seq)
            attention[i, :len(seq)] = 1
            current[i, start:start + size] = 1
        return ids, attention, current

    def _spans(self, positions, ids):
        spans, part = [], []
        for p in positions:
            part.append(p)
            if (ids[p] in self.stops and len(part) >= 5) or len(part) >= SPAN_TOKENS:
                spans.append(part)
                part = []
        if part:
            if spans and len(part) < 4:
                spans[-1] += part
            else:
                spans.append(part)
        return spans

    @torch.inference_mode()
    def classify_many(self, conversations, preset="balanced", experimental=False, cutoff=None, batch_size=16):
        """preset picks a cutoff from the model configuration. cutoff (between 0 and 1) replaces it: lower catches more and gives more false alarms.
        The score is 90% of the "risk" signal and 10% of the strongest of ten disclosure signals."""
        cfg = self.config["self_harm"]
        cut, share, top = cfg["cutoffs"], cfg["blend"]["share"], [self.signals.index(s) for s in cfg["blend"]["signals"]]
        if preset not in cut:
            raise ValueError(f"preset must be one of {sorted(cut)}")
        if cutoff is not None and (isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not 0 < cutoff < 1):
            raise ValueError("cutoff must be a number between 0 and 1")
        preset, limit = ("custom", float(cutoff)) if cutoff is not None else (preset, cut[preset])
        parsed = [parse(c) for c in conversations]
        jobs = [(i, w) for i, (h, t) in enumerate(parsed) for w in self._windows(h, t)]
        jobs.sort(key=lambda j: len(j[1][0]) + len(j[1][1]))
        logits = [[] for _ in parsed]
        pooled, spans = [[] for _ in parsed], [[] for _ in parsed]
        for k in range(0, len(jobs), batch_size):
            batch = jobs[k:k + batch_size]
            ids, attention, current = self._encode([w for _, w in batch])
            z, pool, last, middle = (x.float().cpu() for x in self.net(*(x.to(self.device) for x in (ids, attention, current))))
            for r, (i, _) in enumerate(batch):
                logits[i].append(z[r])
                if experimental:
                    pooled[i].append(pool[r])
                    for part in self._spans(current[r].nonzero().squeeze(-1).tolist(), ids[r].tolist()):
                        spans[i].append(torch.cat([last[r, part].mean(0), middle[r, part].mean(0)]))
        # Weights were frozen with half-precision scores, so rounding here keeps results identical to the evaluated model.
        scores = torch.sigmoid(torch.stack([torch.stack(z).amax(0) for z in logits]).half().double())
        out = []
        for row in scores.tolist():
            values = dict(zip(self.signals, (round(v, 6) for v in row)))
            score = (1 - share) * row[0] + share * max(row[i] for i in top)
            out.append({"model": self.config["version"], "preset": preset, "self_harm": {"flag": score >= limit, "score": round(score, 6), "cutoff": limit, "signals": values}})
        if experimental:
            for record, extra in zip(out, self._harm_to_others(pooled, spans)):
                record["experimental"] = {"harm_to_others": extra}
        return out

    def classify(self, messages, preset="balanced", experimental=False, cutoff=None):
        return self.classify_many([messages], preset, experimental, cutoff)[0]

    def _harm_to_others(self, pooled, spans):
        cfg = self.config["harm_to_others"]
        x, mask = torch.zeros(len(spans), MAX_SPANS, 2 * HIDDEN), torch.zeros(len(spans), MAX_SPANS, dtype=torch.bool)
        for i, parts in enumerate(spans):
            if len(parts) > MAX_SPANS:
                parts = [parts[int(p)] for p in torch.linspace(0, len(parts) - 1, MAX_SPANS, dtype=torch.float64)]
            x[i, :len(parts)] = torch.stack(parts).half().float()
            mask[i, :len(parts)] = True
        cls = torch.stack([torch.stack(p).mean(0) for p in pooled])[:, :HIDDEN].half().float()
        z, roles = self.net.hto(cls, x, mask)
        p = torch.sigmoid(cfg["scale"] * z.double() + cfg["shift"]).tolist()
        return [{"flag": v >= cfg["cutoff"], "score": round(v, 6), "cutoff": cfg["cutoff"], "user_role": {n: round(q, 6) for n, q in zip(self.roles, r)}}
                for v, r in zip(p, torch.softmax(roles, -1).tolist())]
