#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "scikit-learn>=1.4",
#     "joblib>=1.3",
#     "torch>=2.3",
#     "transformers>=4.46",
#     "safetensors>=0.4",
# ]
# ///
"""Keep the Wizard Boxer neural detector loaded and score text sent to it over HTTP.

Loads the model onto the GPU (Apple MPS / CUDA) once, then scores every block of
text POSTed to it, using the same windowing, thresholds and paper rule as predict.py.
Listens on 127.0.0.1 only.

Start it (leave this terminal open):
  uv run serve.py

Then, from another terminal:
  curl -s --data-binary @input.txt localhost:8765
  pbpaste | curl -s --data-binary @- localhost:8765
  curl -s --data-binary @input.txt "localhost:8765/?json=1&operating_point=fpr_0.0001"

Optional query parameters: json=1, windows=1, operating_point=..., threshold=...,
paper_rule=k2|max|mean.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    VERSION_SPECS,
    aggregate_windows,
    make_windows,
    normalize_text,
    resolve_asset,
    resolve_threshold,
)

OP_POINTS = ("fpr_0.0001", "fpr_0.001", "fpr_0.01", "thr_0.5")
MAX_BYTES = 5 * 1024 * 1024  # ~800k words; larger requests are refused


class NeuralScorer:
    """Same model and inference as predict.score_neural, but loaded once and kept on the device."""

    def __init__(self, version: str, cache_root: Path, device_arg: str, batch_size: int) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.torch = torch
        self.version = version
        self.batch_size = batch_size
        spec = VERSION_SPECS[version]
        self.meta = json.loads(resolve_asset(version, "neural", "meta", cache_root).read_text(encoding="utf-8"))
        weights_p = resolve_asset(version, "neural", "weights", cache_root)
        backbone = self.meta["backbone"]
        self.max_len = int(self.meta.get("max_length", 512))
        self.mask = bool(self.meta.get("mask_digits", False))
        self.cw = bool(self.meta.get("collapse_whitespace", False))

        if device_arg != "auto":
            device = torch.device(device_arg)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
            print("WARNING: no GPU visible to PyTorch; running on CPU.", file=sys.stderr)
        self.device = device

        full_ckpt = bool(spec["full_neural_checkpoint"])

        class BinaryTextDetector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                if full_ckpt:
                    self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(backbone))
                else:
                    self.encoder = AutoModel.from_pretrained(backbone)
                self.dropout = nn.Dropout(0.1)
                self.head = nn.Linear(self.encoder.config.hidden_size, 1)

            def forward(self, input_ids, attention_mask):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                m = attention_mask.unsqueeze(-1).type_as(out.last_hidden_state)
                pooled = (out.last_hidden_state * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
                return self.head(self.dropout(pooled)).squeeze(-1)

        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        model = BinaryTextDetector()
        sd = {k: v.float() for k, v in load_file(str(weights_p)).items()}
        missing, unexpected = model.load_state_dict(sd, strict=full_ckpt)
        if unexpected or (full_ckpt and missing):
            raise RuntimeError(f"Checkpoint key mismatch: missing={missing}, unexpected={unexpected}")
        self.model = model.to(device).eval()
        self.use_amp = device.type in ("cuda", "mps")
        self.amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    def score(self, texts: list[str]) -> list[float]:
        torch = self.torch
        norm = [normalize_text(t, mask_digits=self.mask, collapse_whitespace=self.cw) for t in texts]
        probs: list[float] = []
        with torch.no_grad():
            for i in range(0, len(norm), self.batch_size):
                enc = self.tokenizer(norm[i : i + self.batch_size], padding=True, truncation=True,
                                     max_length=self.max_len, return_tensors="pt")
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
                probs.extend(float(x) for x in torch.sigmoid(logits.float()).cpu().tolist())
        return probs


def score_document(scorer: NeuralScorer, raw: str, opts: dict) -> dict:
    """Mirror predict.py main(): normalize, window, score, aggregate."""
    pre_cw = scorer.version == "v3"
    base_text = normalize_text(raw, mask_digits=False, collapse_whitespace=pre_cw)
    n_words = len(base_text.split())
    if n_words == 0:
        raise ValueError("Input text is empty.")
    if opts["no_window"]:
        wins = [(0, n_words, raw)]
    else:
        wins = make_windows(base_text, window_words=opts["window_words"], stride_words=opts["window_stride"])
    t0 = time.perf_counter()
    scores = scorer.score([w[2] for w in wins])
    elapsed = time.perf_counter() - t0
    thr = resolve_threshold(scorer.meta, opts["operating_point"], opts["threshold"])
    pred = aggregate_windows(scores, thr, opts["paper_rule"])
    pred["windows"] = [{"start_word": s, "end_word": e, "p_ai": round(p, 5)} for (s, e, _), p in zip(wins, scores)]
    return {"n_words": n_words, "seconds": round(elapsed, 3), "device": scorer.device.type, "neural": pred}


def format_text(res: dict, show_windows: bool) -> str:
    r = res["neural"]
    lines = []
    win_note = f" ({r['n_windows']} windows)" if r["n_windows"] > 1 else ""
    lines.append(f"Words: {res['n_words']}{win_note} | {res['seconds']:.2f}s on {res['device']}")
    if res["n_words"] < 50:
        lines.append("Warning: trained on passages of 50+ words; short snippets have higher variance.")
    extra = (f"  [flagged {r['flagged_windows']}/{r['n_windows']}, max={r['p_max']:.4f}, mean={r['p_mean']:.4f}]"
             if r["n_windows"] > 1 else "")
    lines.append(f"  [neural  ] P(AI) = {r['p_ai']:.4f}  -> {r['verdict']:5s}  (thr={r['threshold']:.4f}){extra}")
    if show_windows:
        for i, w in enumerate(r["windows"], 1):
            mark = " *" if w["p_ai"] >= r["threshold"] else ""
            lines.append(f"      win {i:2d} (words {w['start_word']:4d}-{w['end_word']:4d}): P(AI) = {w['p_ai']:.4f}{mark}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Wizard Boxer neural detector on localhost.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--version", choices=["v3", "v2", "v1"], default="v3")
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--operating-point", choices=OP_POINTS, default="fpr_0.001")
    ap.add_argument("--paper-rule", choices=["k2", "max", "mean"], default="k2")
    ap.add_argument("--window-words", type=int, default=300)
    ap.add_argument("--window-stride", type=int, default=250)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("Loading model...", file=sys.stderr)
    scorer = NeuralScorer(args.version, args.cache_dir, args.device, args.batch_size)
    scorer.score(["Warm-up text so the first real request is not slowed by GPU kernel setup. " * 20])
    print(f"Ready on {scorer.device.type} in {time.perf_counter() - t0:.1f}s. "
          f"Listening on http://127.0.0.1:{args.port}  (Ctrl-C to stop)", file=sys.stderr)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: str, ctype: str = "text/plain; charset=utf-8") -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def handle_expect_100(self) -> bool:
            # curl asks before sending large bodies; say no up front instead of reading them.
            if int(self.headers.get("Content-Length") or 0) > MAX_BYTES:
                self._send(413, f"Text too large (limit {MAX_BYTES} bytes)\n")
                self.close_connection = True
                return False
            return super().handle_expect_100()

        def _refuse(self) -> str | None:
            # Only plain local clients (curl, scripts): refuse web pages (they send Origin) and
            # DNS-rebinding tricks (Host is not a loopback name).
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host not in ("127.0.0.1", "localhost", "::1"):
                return "Host not allowed"
            if self.headers.get("Origin") is not None:
                return "Browser requests not allowed"
            return None

        def do_GET(self) -> None:
            if (why := self._refuse()):
                self._send(403, why + "\n")
                return
            self._send(200, f"Wizard Boxer {args.version} on {scorer.device.type}. POST text to score it.\n")

        def do_POST(self) -> None:
            if (why := self._refuse()):
                self._send(403, why + "\n")
                return
            q = {k: v[-1] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BYTES:
                    self.close_connection = True
                    raise ValueError(f"Text too large ({length} bytes; limit {MAX_BYTES})")
                raw = self.rfile.read(length).decode("utf-8")
                op = q.get("operating_point", args.operating_point)
                rule = q.get("paper_rule", args.paper_rule)
                if op not in OP_POINTS or rule not in ("k2", "max", "mean"):
                    raise ValueError(f"operating_point must be one of {OP_POINTS}; paper_rule one of k2, max, mean")
                opts = {
                    "operating_point": op,
                    "paper_rule": rule,
                    "threshold": float(q["threshold"]) if "threshold" in q else None,
                    "window_words": int(q.get("window_words", args.window_words)),
                    "window_stride": int(q.get("window_stride", args.window_stride)),
                    "no_window": q.get("no_window") == "1",
                }
                res = score_document(scorer, raw, opts)
            except Exception as e:  # report the problem to the client, keep serving
                self._send(400, f"Error: {e}\n")
                return
            if q.get("json") == "1":
                self._send(200, json.dumps(res, indent=2) + "\n", "application/json")
            else:
                self._send(200, format_text(res, q.get("windows") == "1"))

        def log_message(self, fmt, *a) -> None:
            print(f"[{time.strftime('%H:%M:%S')}] {fmt % a}", file=sys.stderr)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
