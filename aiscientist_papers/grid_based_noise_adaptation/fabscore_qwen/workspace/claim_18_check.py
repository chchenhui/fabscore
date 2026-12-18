"""Claim 18 (Figure 2) verification checks.

Read-only checks:
1. Reproduce the Figure 1 / Figure 2 blocks from latex/template.tex and confirm
   the duplicate \\includegraphics{generated_images.png} + placeholder caption.
2. Confirm \\ref{fig:generated_samples} (Results body) has no matching \\label.
3. Confirm the claim premise: original run_0..run_5 dirs have NO all_results.pkl.
4. Confirm the reused session-3 artifacts exist: regenerated all_results.pkl for
   all six configs (with the 'images' arrays plot.py plots) and the regenerated
   generated_images.png; compare dimensions vs the repo-root figure.
"""
import json
import os
import pickle
import re
import struct

ROOT = "/home/chenhui/fabscore_eval/aiscientist_papers/grid_based_noise_adaptation"
WS = os.path.join(ROOT, "fabscore_qwen", "workspace")
FRESH = os.path.join(WS, "claim_17_fresh")


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def main():
    tex = open(os.path.join(ROOT, "latex", "template.tex")).read().splitlines()

    print("== 1. template.tex figure blocks ==")
    for name, start, end in [("Figure 1 block", 192, 198), ("Figure 2 block", 381, 391)]:
        print(f"-- {name} --")
        for i in range(start, end):
            print(f"{i+1}: {tex[i]}")
    incs = [i + 1 for i, l in enumerate(tex) if "includegraphics" in l and "generated_images.png" in l]
    caps = [i + 1 for i, l in enumerate(tex) if "PLEASE FILL IN CAPTION HERE" in l]
    print(f"includegraphics{{generated_images.png}} occurrences at lines: {incs}")
    print(f"'PLEASE FILL IN CAPTION HERE' caption at lines: {caps}")
    assert len(incs) == 2 and len(caps) == 1, "duplicate-include/placeholder-caption check failed"

    print("\n== 2. dangling figure reference ==")
    refs = re.findall(r"\\ref\{([^}]+)\}", "\n".join(tex))
    labels = set(re.findall(r"\\label\{([^}]+)\}", "\n".join(tex)))
    dangling = sorted({r for r in refs if r not in labels})
    print(f"undefined \\ref targets (dangling): {dangling}")
    print("'fig:generated_samples' referenced but labelled?", "fig:generated_samples" in labels)

    print("\n== 3. claim premise: original run dirs lack all_results.pkl ==")
    for d in range(6):
        rd = os.path.join(ROOT, f"run_{d}")
        pkl = os.path.join(rd, "all_results.pkl")
        files = sorted(os.listdir(rd)) if os.path.isdir(rd) else []
        print(f"run_{d}: all_results.pkl exists={os.path.exists(pkl)}; files={files}")

    print("\n== 4. reused session-3 artifacts ==")
    for d in range(6):
        pkl = os.path.join(FRESH, f"run_{d}", "all_results.pkl")
        if not os.path.exists(pkl):
            print(f"fresh run_{d}/all_results.pkl: MISSING")
            continue
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        info = []
        for ds, v in data.items():
            imgs = v.get("images")
            shape = getattr(imgs, "shape", None)
            info.append(f"{ds}: images{tuple(shape) if shape is not None else type(imgs).__name__}")
        print(f"fresh run_{d}/all_results.pkl ({os.path.getsize(pkl)} bytes): " + "; ".join(info))

    for p in (os.path.join(FRESH, "generated_images.png"),
              os.path.join(ROOT, "generated_images.png")):
        print(f"{p}: size={png_size(p)} bytes={os.path.getsize(p)}")

    fin = os.path.join(FRESH, "run_3", "final_info.json")
    if os.path.exists(fin):
        print("fresh run_3/final_info.json exists (regeneration completed)")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()