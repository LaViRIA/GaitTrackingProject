# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Candidate architectures of the architecture search (TCN Lite, MultiTask Transformer, TTL Lite).

Every candidate is named by an id whose grammar fixes its constructor arguments, so a run can
be reproduced from its name alone (env GAIT_ARCH_ID=<family>:<id>, read by
models/targets3d.arch_overrides; the run directory is runs/3d/<net>_aug15_leg_arch_<id>_s<seed>).
The id "base" is the architecture of the paper (no overrides; its runs are the main runs).

  tcn:   d<depth>_w<width>[_k<kernel>][_h<head>][_p<dropout>][_dil1]
         depth 3-6 blocks of [8,16,32,32,32,32][:depth] channels x width (05 = 0.5),
         kernels [7,7,5,5,5,5][:depth] (or k everywhere), dilations 2^i (or all 1),
         head hidden 48, dropout 0.2 (p01 = 0.1, p03 = 0.3)
  trans: h<lstm hidden>_a<attention layers>[_l<lstm layers>][_c<cnn width>][_k<cnn kernel>][_n<heads>]
         CNN [4,8,16] x width, kernel 7, BiLSTM with 3 layers, heads 4 (8 if hidden >= 48),
         head hidden = lstm hidden; a0 = no self-attention, l0 = no LSTM
  ttl:   w<tcn width>_h<lstm hidden>_a<attention layers>
         TCN [16,16,32] x width, kernels [7,7,5], dilations [1,2,4], 1 BiLSTM layer, 2 heads

Usage: .venv/bin/python -m revision.arch_grid [stage1a|<family>:<id> ...]
         prints each candidate with its parameter count;
       .venv/bin/python -m revision.arch_grid jobs SEEDS <family>:<id> ...|stage1a
         prints the job lines of revision/queue_arch.sh ("<net> <tag> <seeds> <env...>"),
         skipping the ids equal to the paper architecture (their runs are the main runs).
"""
import re
import sys

NET = {"tcn": "tcn", "trans": "trans", "ttl": "ttl"}

# Stage 1a: capacity grid of each family (stage 1b is generated around the two best ids).
STAGE1A = {
    "tcn": [f"d{d}_w{w}" for d in (3, 4, 5, 6) for w in ("05", "1", "2", "4")],
    "trans": [f"h{h}_a{a}" for h in (12, 24, 48) for a in (1, 2, 3, 4)],
    "ttl": [f"w{w}_h{h}_a{a}" for w in ("05", "1", "2") for h in (16, 32, 64) for a in (1, 2)],
}
# Stage 1b (after the stage-1a screen on the validation subjects, arch_screen.md):
#   refinements around the two best stage-1a ids of TCN (d6_w1, base) and Transformer
#   (h12_a2, h12_a3), plus extensions past the grid edge where the best stage-1a id lies on it
#   (Transformer: smallest LSTM; TTL: narrowest TCN, smallest LSTM; TTL: 3 attention layers).
STAGE1B_BEST = {"tcn": ["d6_w1", "base"], "trans": ["h12_a2", "h12_a3"]}
STAGE1B_EDGES = {"trans": ["h8_a2", "h8_a3", "h6_a2"],
                 "ttl": ["w025_h16_a2", "w05_h8_a2", "w025_h8_a2", "w05_h16_a3"]}
# Stage 2 (finalists, seeds 3 and 4 added; chosen from the stage-1 report arch_stage1.md):
STAGE2 = {"tcn": ["d6_w1_h24", "d4_w1_p01", "d6_w1_k3"],
          "trans": ["h12_a3_l1", "h12_a2_l2", "h12_a2_n12"],
          "ttl": ["w05_h8_a2", "w05_h16_a3", "w05_h16_a2"]}
# ids equal to the paper architecture are run as "base" (the existing main runs)
BASE_EQUIV = {"tcn": "d4_w1", "trans": "h12_a3_n12", "ttl": "w1_h32_a2"}


def stage1b(family, best):
    """Refinements around the given stage-1a ids (the two best by validation MPJPE)."""
    out = []
    for b in best:
        b = BASE_EQUIV[family] if b == "base" else b
        if family == "tcn":
            out += [f"{b}_k{k}" for k in (3, 5, 7)] + [f"{b}_h{h}" for h in (24, 96)] + [f"{b}_p{p}" for p in ("01", "03")]
        elif family == "trans":
            out += [f"{b}_l{n}" for n in (1, 2)] + [f"{b}_c2", f"{b}_k5", f"{b}_n12"]
    return out


def _w(s):
    """Width factor: "05" = 0.5, "025" = 0.25, "2" = 2."""
    return float("0." + s[1:]) if s.startswith("0") else float(s)


def arch_of(fid):
    """Constructor overrides of candidate '<family>:<id>' ({} for the paper architecture)."""
    family, aid = fid.split(":", 1)
    if aid == "base":
        return {}
    opts = dict(re.findall(r"([a-z]+)(\d+)", aid))
    flags = set(aid.split("_"))
    if family == "tcn":
        d, w = int(opts["d"]), _w(opts["w"])
        ch = [max(2, int(round(c * w))) for c in [8, 16, 32, 32, 32, 32][:d]]
        k = [int(opts["k"])] * d if "k" in opts else [7, 7, 5, 5, 5, 5][:d]
        dil = [1] * d if "dil1" in flags else [2**i for i in range(d)]
        a = {"tcn_channels": ch, "tcn_kernel_sizes": k, "tcn_dilations": dil}
        if "h" in opts:
            a["head_hidden_dim"] = int(opts["h"])
        if "p" in opts:
            a["dropout"] = int(opts["p"]) / 10
        return a
    if family == "trans":
        h, na = int(opts["h"]), int(opts["a"])
        a = {"lstm_hidden": h, "n_attn_layers": na, "lstm_layers": int(opts.get("l", 3)),
             "cnn_channels": [int(c * _w(opts.get("c", "1"))) for c in (4, 8, 16)],
             "cnn_kernel": int(opts.get("k", 7)),
             "n_heads": int(opts.get("n", 8 if h >= 48 else 4))}
        if (2 * h) % a["n_heads"]:
            raise ValueError(f"{fid}: d_model {2 * h} not divisible by {a['n_heads']} heads")
        return a
    if family == "ttl":
        w = _w(opts["w"])
        return {"tcn_channels": [int(c * w) for c in (16, 16, 32)], "tcn_kernel_sizes": [7, 7, 5],
                "tcn_dilations": [1, 2, 4], "lstm_hidden": int(opts["h"]), "lstm_layers": 1,
                "n_heads": 2, "n_attn_layers": int(opts["a"])}
    raise ValueError(f"unknown family in {fid!r}")


def build(fid):
    family = fid.split(":", 1)[0]
    if family == "tcn":
        from models.nn_tcn_lite import GaitMultiTaskNetTCN as M
    elif family == "trans":
        from models.nn_transformer_multitask import GaitMultiTaskNet as M
    else:
        from models.nn_ttl_lite import GaitMultiTaskNetTTLLite as M
    return M(**arch_of(fid))


def n_params(fid):
    return sum(p.numel() for p in build(fid).parameters() if p.requires_grad)


def ids(stage):
    if stage == "stage1a":
        return [f"{f}:{i}" for f in STAGE1A for i in STAGE1A[f]]
    if stage == "stage2":
        return [f"{f}:{i}" for f in STAGE2 for i in STAGE2[f]]
    if stage == "stage1b":
        out = [f"{f}:{i}" for f, best in STAGE1B_BEST.items() for i in stage1b(f, best)]
        return out + [f"{f}:{i}" for f in STAGE1B_EDGES for i in STAGE1B_EDGES[f]]
    return [stage]


def is_base(fid):
    family, aid = fid.split(":", 1)
    return aid == "base" or aid == BASE_EQUIV[family]


def job_line(fid, seeds, extra_tag="", env=""):
    family, aid = fid.split(":", 1)
    tag = f"leg_arch_{aid}" + (f"_{extra_tag}" if extra_tag else "")
    return f"{NET[family]} {tag} {seeds.replace(' ', ',')} GAIT_LEG_SCALE=1 GAIT_ARCH_ID={fid} {env}".rstrip()


if __name__ == "__main__" and sys.argv[1:2] == ["jobs"]:
    seeds = sys.argv[2]
    for st in sys.argv[3:]:
        for fid in ids(st):
            if not is_base(fid):
                print(job_line(fid, seeds))
    sys.exit(0)

if __name__ == "__main__":
    for st in sys.argv[1:] or ["stage1a"]:
        for fid in ids(st):
            print(f"{fid:24s} {n_params(fid):>9,d}  {arch_of(fid)}")
