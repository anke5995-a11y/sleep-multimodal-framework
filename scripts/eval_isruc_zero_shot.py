# -*- coding: utf-8 -*-
"""Zero-shot external evaluation on ISRUC-Sleep Cohort I (inference only).

Loads three multi-seed trimodal sleep staging checkpoints (eeg+ecg+resp),
reconstructing each model architecture from its saved checkpoint args, and
evaluates domain-shift generalization on the 100-record ISRUC-Sleep cohort.

Output: results/isruc_zero_shot.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in ("src/analysis", "src", str(ROOT / "scripts")):
    sys.path.insert(0, _p)

import train_sleep_staging as T  # noqa: E402

MODS = ["eeg", "ecg", "resp"]
DATA = ROOT / "data" / "processed" / "isruc_epoch"
SPLITS = DATA / "splits.json"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    recs = splits["test"]
    print(f"ISRUC external cohort: {len(recs)} records (split='test')",
          flush=True)

    out = {"note": "Zero-shot external evaluation on ISRUC-Sleep (domain-shift evaluation)",
           "cohort": "ISRUC-Sleep cohort I", "n_records": len(recs), "runs": {}}
    store = None
    for k in (0, 1, 2):
        run = f"e1_eeg-ecg-resp_a1init_seed{k}"
        ckpt = ROOT / "results" / "stage_e1" / run / "best.pt"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck.get("args", {})
        model = T.StageNet(MODS, a.get("fuse_dim", 128), a.get("seq_hidden", 128),
                           a.get("dropout", 0.1), fusion=a.get("fusion", "concat"),
                           mods_dropout=0.0, crf=bool(a.get("crf", False)),
                           fusion_residual=bool(a.get("fusion_residual", False)),
                           eeg_multiscale=bool(a.get("eeg_multiscale", False))).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        if store is None:      # load once and share across all seeds
            t0 = __import__("time").time()
            store = T.SeqStore(DATA / "train", recs, MODS)
            print(f"  Loaded {store.n_epochs} epochs ({__import__('time').time()-t0:.0f}s)", flush=True)
        m = T.eval_store(model, store, device, device == "cuda")
        out["runs"][run] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                            "kappa": m["kappa"],
                            "per_stage_recall": m["per_stage_recall"],
                            "n_epochs": m["n_epochs"]}
        print(f"  {run}: acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} kappa={m['kappa']:.4f}",
              flush=True)
        del model
        torch.cuda.empty_cache()

    accs = [v["accuracy"] for v in out["runs"].values()]
    out["mean_accuracy"] = float(np.mean(accs))
    out["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in out["runs"].values()]))
    out["mean_kappa"] = float(np.mean([v["kappa"] for v in out["runs"].values()]))
    p = ROOT / "results" / "isruc_zero_shot.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n== ISRUC zero-shot mean acc={out['mean_accuracy']:.4f} "
          f"F1={out['mean_macro_f1']:.4f} kappa={out['mean_kappa']:.4f}")
    print(f"   Output: {p}")


if __name__ == "__main__":
    main()
