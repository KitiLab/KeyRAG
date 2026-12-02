# KeyRAG-Bench Datasets

KeyRAG-Bench never redistributes data; it downloads from the original source. Datasets with non-commercial or unclear licenses are development references only; the official suite in Phase 4 should use permissively licensed data.

Synthetic sets measure speed and scaling only and must never be used to compare quality across paradigms.

## Development Datasets (BEIR)

| Dataset | Source URL | Split Used | Docs | Test Queries | License |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `scifact` | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip` | `test` | 5,183 | 300 | CC BY-NC 2.0 / CC BY 4.0 (unverified, check the source) |
| `nfcorpus` | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip` | `test` | 3,633 | 323 | unverified, check the source |
| `fiqa` | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip` | `test` | 57,638 | 648 | unverified, check the source |

## Synthetic Scaling Datasets (`gen-synth`)

Generated deterministically via `python3 -m kr_bench gen-synth --docs <N> --queries 500 --seed 1234 --topics 50` (50,000-word Zipf global vocabulary + 50 × 300-word topic vocabularies).
