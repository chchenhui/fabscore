"""Claim 16 verification helper: membership check of the claimed
Table-3 Claude-3.5-unique task IDs against the two committed
self-spec failure logs (GPT-4o and Claude 3.7)."""
import json
import os

ROOT = "/home/chenhui/fabscore_eval/agents4sci_acc/submission_206"


def load_ids(relpath):
    ids = []
    with open(os.path.join(ROOT, relpath), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(int(json.loads(line)["task_id"].split("/")[-1]))
    return ids


gpt_log = "A4S_update/failed_spec_gpt_4o.jsonl"
c37_log = "A4S_update/failed_spec_claude_3_7_sonnet_20250219.jsonl"
gpt = load_ids(gpt_log)
c37 = load_ids(c37_log)

print("Committed self-spec failure logs:")
print(f"  {gpt_log}: n={len(gpt)} IDs = {sorted(set(gpt))}")
print(f"  {c37_log}: n={len(c37)} IDs = {sorted(set(c37))}")

claimed = [9, 14, 17, 19, 32, 112, 113, 125, 126, 129, 135, 138, 153]
print()
print("Claimed Table-3 Claude-3.5-unique set:", claimed)
print("Claim definition: 'unique among the three self-spec logs' -> every ID")
print("must be ABSENT from the GPT-4o and Claude 3.7 self-spec failure logs.")
print()
print("Membership check:")
conflicts = []
for t in claimed:
    in_gpt = t in gpt
    in_c37 = t in c37
    flag = "CONFLICT" if (in_gpt or in_c37) else "ok"
    print(f"  HumanEval/{t:>3}: in GPT-4o log={str(in_gpt):5}  in C3.7 log={str(in_c37):5}  -> {flag}")
    if in_gpt or in_c37:
        conflicts.append(t)
print()
print("Conflicting claimed IDs (present in another model's self-spec failure log):", conflicts)

with open(os.path.join(ROOT, c37_log), encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["task_id"] == "HumanEval/32":
            print()
            print("C3.7 failure-log record for HumanEval/32:")
            print("  entry_point:", r["entry_point"])
            print("  error:", r["error"])
            print("  generated_solution (first 200 chars):", (r["generated_solution"] or "")[:200].replace("\n", " | "))
            break

# numbering sanity: HumanEval/32 in the dataset
with open(os.path.join(ROOT, "A4S_update/HumanEval.jsonl"), encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("task_id") == "HumanEval/32":
            print()
            print("Dataset sanity: HumanEval.jsonl HumanEval/32 entry_point =", r.get("entry_point"))
            break

with open(os.path.join(ROOT, "A4S_update/results_summary_spec_claude_3_7_sonnet_20250219.txt"), encoding="utf-8") as f:
    print()
    print("results_summary_spec_claude_3_7_sonnet_20250219.txt:")
    print(" ", f.read().strip())