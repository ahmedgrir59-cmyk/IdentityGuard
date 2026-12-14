"""Produce a results Markdown file using only ACTUAL test metrics, never invented numbers."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
source = ROOT / 'artifacts' / 'metrics.json'
if not source.exists():
    raise SystemExit('Train real biometric data in the app before generating a results report.')
r = json.loads(source.read_text(encoding='utf-8'))
rows = [
    '# Test-set results — IdentityGuard',
    '',
    'Automatically generated from a local trained project. Results below come from held-out identity-claim trials.',
    '',
    f"- Trained (UTC): {r['trained_at_utc']}",
    f"- People: {r['number_identities']}",
    f"- Synchronized sessions: {r['number_sessions']}",
    f"- Train/validation/test sessions: {r['split']['train']} / {r['split']['validation']} / {r['split']['test']}",
    f"- Fingerprint trained: {r['fingerprint_enabled']}",
    f"- Selected models (validation): {r['models']}",
    '',
    '## Verification metrics', '',
    '| Mode | Algorithm | Accuracy | Precision | Recall | F1 | FAR | FRR | Threshold |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|',
]
for row in r['metrics']:
    rows.append('| ' + ' | '.join(str(row.get(k, '-')) for k in
        ['mode','algorithm','accuracy','precision','recall','f1','far','frr','threshold']) + ' |')
rows.extend(['', '## Genuine vs impostor confusion matrices',
             'Each matrix is [[TN, FP], [FN, TP]]; positive = genuine identity claim.', ''])
for row in r['metrics']:
    rows.append(f"- **{row['mode']} / {row['algorithm']}**: {row['confusion_matrix']} "
                f"({row['genuine_trials']} genuine and {row['impostor_trials']} impostor trials)")
rows.extend(['', '## Meaning of verification metrics',
             '- FAR = FP / (FP + TN): impostors incorrectly accepted.',
             '- FRR = FN / (FN + TP): legitimate users incorrectly rejected.',
             '- Precision = TP / (TP + FP), Recall = TP / (TP + FN).',
             '- F1 is the harmonic mean of precision and recall.',
             '- Accuracy can be inflated when the impostor/genuine trial balance changes.',
             '', '## Scientific caveats',
             '- All feature transforms and ML models fit only training sessions.',
             '- Threshold/model choice uses validation sessions only.',
             '- Test sessions are held out, but conditions may be similar to enrollment conditions.',
             '- This is a small student dataset with no spoofing or liveness tests.',
             '- These metrics cannot certify a production biometric authentication system.', ''])
output = ROOT / 'REPORT_RESULTS.md'
output.write_text('\n'.join(rows), encoding='utf-8')
print('Created:', output)
