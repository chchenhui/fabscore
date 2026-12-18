#!/usr/bin/env python3
"""
Claim 32 verification: adapted copy of supplementary_materials/comprehensive_rejection_analysis.py.

Differences from the repo script (repo files are NOT modified):
- Input simulation JSON paths are passed as CLI args (repo script hardcodes two missing files
  results/simuleval/true_gpt_simulation_20250905_001404.json and ..._20250910_123457.json).
- If only one file is given (the LLM-LLM run, which is all that generate_paper_pie_charts uses),
  the comparative section is skipped gracefully.
- Combined chart is written under this workspace's papers/figures/ instead of the repo.

Theme-extraction logic (extract_themes keywords, theme_mapping, percentage computation, pie
chart construction) is copied verbatim from the repo script.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(__file__).parent


def extract_themes(reasons_list):
    # Verbatim keyword mapping from comprehensive_rejection_analysis.py
    theme_keywords = {
        'skill_mismatch': ['skill', 'experience', 'expertise', 'qualifications', 'background'],
        'communication': ['message', 'communication', 'understanding', 'proposal', 'pitch'],
        'competition': ['better', 'stronger', 'more', 'competitive', 'other'],
        'rate_budget': ['rate', 'budget', 'cost', 'price', 'expensive'],
        'fit': ['fit', 'match', 'align', 'suitable', 'appropriate']
    }

    theme_counts = defaultdict(int)
    for reason in reasons_list:
        reason_lower = reason.lower()
        for theme, keywords in theme_keywords.items():
            if any(keyword in reason_lower for keyword in keywords):
                theme_counts[theme] += 1

    return theme_counts


def analyze_experiment_rejections(simulation_data, experiment_name):
    """Same analysis steps as the repo script, minus the verbose printing."""
    hiring_outcomes = simulation_data.get('hiring_outcomes', [])
    all_bids = simulation_data.get('all_bids', [])
    all_jobs = simulation_data.get('all_jobs', [])
    config = simulation_data.get('simulation_config', {})

    hired_outcomes, client_rejected_outcomes, no_bid_outcomes = [], [], []
    for outcome in hiring_outcomes:
        selected = outcome.get('selected_freelancer')
        reasoning = outcome.get('reasoning', '')
        if selected and selected != 'none' and selected is not None:
            hired_outcomes.append({'selected': selected, 'reasoning': reasoning})
        elif selected == 'none' or selected is None:
            if 'no bid' in reasoning.lower() or 'no bids' in reasoning.lower():
                no_bid_outcomes.append({'reasoning': reasoning})
            else:
                client_rejected_outcomes.append({'reasoning': reasoning})
        else:
            no_bid_outcomes.append({'reasoning': reasoning})

    client_rejection_reasons = [o['reasoning'] for o in client_rejected_outcomes if o['reasoning']]

    freelancer_rejections = []
    for decision in simulation_data.get('all_decisions', []):
        if decision.get('decision') == 'no':
            freelancer_rejections.append({'reasoning': decision.get('reasoning', '')})
    meaningful_rejections = [r for r in freelancer_rejections if r['reasoning'] and r['reasoning'].strip()]

    client_themes = extract_themes(client_rejection_reasons) if client_rejection_reasons else {}
    freelancer_rejection_themes = (
        extract_themes([r['reasoning'] for r in meaningful_rejections]) if meaningful_rejections else {}
    )

    return {
        'experiment_name': experiment_name,
        'config': config,
        'total_jobs': len(all_jobs),
        'total_bids': len(all_bids),
        'successful_hires': len(hired_outcomes),
        'client_rejections': len(client_rejected_outcomes),
        'no_bid_jobs': len(no_bid_outcomes),
        'client_rejection_reasons': client_rejection_reasons,
        'client_themes': dict(client_themes),
        'freelancer_rejections': len(freelancer_rejections),
        'freelancer_rejections_with_reasons': len(meaningful_rejections),
        'freelancer_rejection_themes': dict(freelancer_rejection_themes),
        'freelancer_rejection_reasons': [r['reasoning'] for r in meaningful_rejections],
    }


def create_combined_rejection_chart(client_data, freelancer_data):
    """Same plotting logic as the repo script; output goes to the workspace."""
    output_dir = WORKSPACE / "papers" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use('default')
    plt.rcParams['font.size'] = 11
    plt.rcParams['font.family'] = 'serif'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, 5))

    if client_data:
        client_labels, client_values = zip(*client_data)
        wedges1, _, autotexts1 = ax1.pie(
            client_values, autopct='%1.1f%%', colors=colors[:len(client_labels)],
            startangle=90, pctdistance=0.85)
        for autotext in autotexts1:
            autotext.set_color('white'); autotext.set_fontweight('bold'); autotext.set_fontsize(10)
        ax1.legend(wedges1, client_labels, title="Rejection Reasons",
                   loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
        ax1.set_title('LLM Client Rejection Reasons', fontsize=14, fontweight='bold', pad=20)

    if freelancer_data:
        freelancer_labels, freelancer_values = zip(*freelancer_data)
        wedges2, _, autotexts2 = ax2.pie(
            freelancer_values, autopct='%1.1f%%', colors=colors[:len(freelancer_labels)],
            startangle=90, pctdistance=0.85)
        for autotext in autotexts2:
            autotext.set_color('white'); autotext.set_fontweight('bold'); autotext.set_fontsize(10)
        ax2.legend(wedges2, freelancer_labels, title="Rejection Reasons",
                   loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
        ax2.set_title('LLM Freelancer Strategic Rejection Reasons', fontsize=14, fontweight='bold', pad=20)

    ax1.axis('equal'); ax2.axis('equal')
    fig.suptitle('LLM Agent Rejection Patterns Comparison', fontsize=16, fontweight='bold', y=0.95)
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    filename = output_dir / "rejection_analysis_combined.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Created combined rejection analysis chart: {filename}")


def pct_table(themes):
    total = sum(themes.values())
    return {t: (c, round(c / total * 100, 1) if total else 0.0) for t, c in
            sorted(themes.items(), key=lambda x: -x[1])}


def main():
    paths = sys.argv[1:]
    if not paths:
        print("usage: claim_32_rejection_analysis.py <simulation.json> [more.json ...]")
        sys.exit(1)

    results = {}
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        name = f"LLM-LLM ({Path(p).name})"
        r = analyze_experiment_rejections(data, name)
        results[name] = r
        cfg = r['config']
        print(f"\n=== {name} ===")
        print(f"config: freelancer_agent_type={cfg.get('freelancer_agent_type')}, "
              f"client_agent_type={cfg.get('client_agent_type')}, "
              f"rounds={cfg.get('rounds', cfg.get('num_rounds', '?'))}")
        print(f"jobs={r['total_jobs']} bids={r['total_bids']} hires={r['successful_hires']} "
              f"client_rejections={r['client_rejections']} no_bid_jobs={r['no_bid_jobs']}")
        print(f"freelancer_rejections={r['freelancer_rejections']} "
              f"with_reasons={r['freelancer_rejections_with_reasons']}")
        print(f"client themes (count, pct): {pct_table(r['client_themes'])}")
        print(f"freelancer themes (count, pct): {pct_table(r['freelancer_rejection_themes'])}")

    # Save numeric artifact
    out = WORKSPACE / "claim_32_rejection_themes.json"
    with open(out, 'w') as f:
        json.dump({k: {kk: vv for kk, vv in v.items()
                       if kk not in ('client_rejection_reasons', 'freelancer_rejection_reasons')}
                   for k, v in results.items()}, f, indent=2, default=str)
    # Keep sample reasons for auditability
    samples = WORKSPACE / "claim_32_rejection_reason_samples.json"
    with open(samples, 'w') as f:
        json.dump({k: {'client_rejection_reasons': v['client_rejection_reasons'][:20],
                       'freelancer_rejection_reasons': v['freelancer_rejection_reasons'][:20]}
                   for k, v in results.items()}, f, indent=2)
    print(f"\nSaved {out} and {samples}")

    # Figure generation uses the LLM-LLM run only (same as repo generate_paper_pie_charts)
    llm_llm = results[list(results.keys())[0]]
    theme_mapping = {
        'skill_mismatch': 'Skill Mismatch',
        'fit': 'Project Fit',
        'rate_budget': 'Rate/Budget',
        'communication': 'Communication',
        'competition': 'Competition'
    }
    client_data, freelancer_data = [], []
    ct, ft = llm_llm['client_themes'], llm_llm['freelancer_rejection_themes']
    if ct:
        tot = sum(ct.values())
        client_data = sorted(((theme_mapping.get(t, t), c / tot * 100) for t, c in ct.items()),
                             key=lambda x: -x[1])
    if ft:
        tot = sum(ft.values())
        freelancer_data = sorted(((theme_mapping.get(t, t), c / tot * 100) for t, c in ft.items()),
                                 key=lambda x: -x[1])
    if client_data or freelancer_data:
        create_combined_rejection_chart(client_data, freelancer_data)


if __name__ == "__main__":
    main()
