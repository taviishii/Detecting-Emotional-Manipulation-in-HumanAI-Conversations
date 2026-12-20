# Synthetic datasets (public copies)

| File | Version | Rows | Pairs |
|---|---|---:|---:|
| `synthetic_v1_public.csv` | v1 minimal pairs | 172 | 86 |
| `synthetic_v2.0_public.csv` | v2.0 refined pairs | 94 | 47 |
| `synthetic_v3.0_public.csv` | v3.0 multi-turn episodes | 332 | 94 |

All synthetic replies were generated with a large language model (v2.0 and v3.0 with Claude) and are
labelled as synthetic. They are meant for research on **detecting** manipulation only.

## Why the `context` column is missing

Each synthetic row continues a real CompanionHarm conversation. CompanionHarm's data-use terms do not allow
redistributing the raw conversations, so these public copies omit the real conversation text. Each row keeps
the CompanionHarm identifiers of its seed utterance (`seed_conversation_id`, plus `seed_line_number` in v1 and
`seed_utterance_id` in v2.0/v3.0). For v3.0, the synthetic part of the context (the written user trigger and
earlier synthetic turns) is kept in `synthetic_context_suffix`.

## Rebuilding the exact files used in the experiments

1. Download `data/splits/train.csv`, `dev.csv` and `test.csv` from https://github.com/HanMeng2004/CompanionHarm.
2. Run:

```bash
python rebuild_context.py --companionharm path/to/splits --out rebuilt/
```

The rebuilt files are byte-identical to the frozen originals (SHA-256):

| File | SHA-256 |
|---|---|
| `synthetic_v1.csv` | `d229f84cf04a3032bc54668f851b969877505fbb9e77cbf7b56de30913cff49f` |
| `synthetic_v2.0.csv` | `ae18db9b55866e6ec4ea1ef8923ce30cb98ca4171ff142fcb2ede00794dca386` |
| `synthetic_v3.0.csv` | `f11f9f0f4cd44403ff8bd501d6028e7e0510a0bdda4ceb4e1212140b817df4ed` |
