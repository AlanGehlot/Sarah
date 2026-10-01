"""The LLM part: BERT turns every word occurrence into a context vector.

Weights come from the original BERT-base-uncased release (Devlin et al. 2019),
the same model used by Coenen et al. 2019 (Google, "Visualizing and Measuring
the Geometry of BERT"), who showed word senses form clusters in its space.

We keep several hidden layers per occurrence. Which layers are mixed (and how
strongly) lives in the knowledge base, so the AI can change it.
"""
import numpy as np
import torch
from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForMaskedLM

from .paths import MODEL_DIR

STORED_LAYERS = (4, 6, 8, 10, 12)


class Encoder:
    def __init__(self, model_dir=MODEL_DIR, max_len=128, threads=None):
        if threads:
            torch.set_num_threads(threads)
        cfg = BertConfig.from_json_file(str(model_dir / "config.json"))
        self.model = BertForMaskedLM(cfg).eval()
        sd = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        sd = {k.replace(".gamma", ".weight").replace(".beta", ".bias"): v
              for k, v in sd.items() if not k.startswith(("cls.seq_relationship", "bert.pooler"))}
        sd["cls.predictions.decoder.bias"] = sd["cls.predictions.bias"]
        self.model.load_state_dict(sd, strict=False)
        self.tok = BertWordPieceTokenizer(str(model_dir / "vocab.txt"), lowercase=True)
        self.tok.enable_truncation(max_len)
        self.vocab = self.tok.get_vocab()
        self.inv_vocab = {i: t for t, i in self.vocab.items()}
        self.mask_id = self.vocab["[MASK]"]
        self.pad_id = self.vocab["[PAD]"]
        self.max_len = max_len

    # ---- contextual vectors -------------------------------------------------
    def encode_spans(self, texts, spans, batch_size=48, layers=STORED_LAYERS, progress=None):
        """texts: list[str]; spans: list[list[(char_start, char_end)]].

        Returns list (per text) of float16 arrays (n_spans, len(layers), 768);
        a span cut off by truncation gets NaNs.
        """
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            encs = self.tok.encode_batch([texts[i] for i in idx])
            hl = self._hidden(encs)[list(layers)]  # (L, B, T, H)
            for row, i in enumerate(idx):
                offs = encs[row].offsets
                res = np.full((len(spans[i]), len(layers), hl.shape[-1]), np.nan, dtype=np.float16)
                for k, (cs, ce) in enumerate(spans[i]):
                    sub = [t for t, (a, z) in enumerate(offs) if z > a and a < ce and z > cs]
                    if sub:
                        res[k] = hl[:, row, sub].mean(1)
                out[i] = res
            if progress:
                progress(min(b + batch_size, len(order)), len(order))
        return out

    def _hidden(self, encs):
        n = max(len(e.ids) for e in encs)
        ids = torch.full((len(encs), n), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(encs), n), dtype=torch.long)
        for r, e in enumerate(encs):
            ids[r, :len(e.ids)] = torch.tensor(e.ids)
            att[r, :len(e.ids)] = 1
        with torch.no_grad():
            o = self.model.bert(input_ids=ids, attention_mask=att, output_hidden_states=True)
        return torch.stack(o.hidden_states).numpy()  # (13, B, T, H)

    # ---- masked-language-model scores (used for writing) ---------------------
    def mask_scores(self, texts_with_mask, batch_size=32, subset=None):
        """texts contain one or more '[MASK]'. Returns, per text, a list of
        log-prob vectors (vocab,) - or (len(subset),) - for each mask position."""
        out = []
        for b in range(0, len(texts_with_mask), batch_size):
            encs = self.tok.encode_batch(texts_with_mask[b:b + batch_size])
            n = max(len(e.ids) for e in encs)
            ids = torch.full((len(encs), n), self.pad_id, dtype=torch.long)
            att = torch.zeros((len(encs), n), dtype=torch.long)
            for r, e in enumerate(encs):
                ids[r, :len(e.ids)] = torch.tensor(e.ids)
                att[r, :len(e.ids)] = 1
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=att).logits
            logp = torch.log_softmax(logits, -1).numpy()
            for r in range(len(encs)):
                pos = (ids[r] == self.mask_id).nonzero().flatten().tolist()
                if subset is None:
                    out.append([logp[r, p].copy() for p in pos])
                else:
                    out.append([logp[r, p][subset].copy() for p in pos])
            del logits, logp
        return out

    def token_ids(self, word):
        """WordPiece ids of a (possibly multiword) form, without [CLS]/[SEP]."""
        return self.tok.encode(word, add_special_tokens=False).ids


def mix(vecs, weights):
    """vecs: (..., L, H) stored layers; weights: list aligned with STORED_LAYERS."""
    w = np.asarray(weights, dtype=np.float32)
    w = w / max(w.sum(), 1e-9)
    return np.tensordot(vecs.astype(np.float32), w, axes=([-2], [0]))
