# Certified abstention for conformal KGQA after knowledge-graph updates

Code and results for the paper *"When the Graph Changes Underneath: Certified Abstention for Conformal Knowledge-Graph Question Answering after Knowledge Updates"* (Bhushan S. Chaudhari, PCET's Pimpri Chinchwad University, Pune).

The study asks what happens to conformal answer sets for knowledge-graph question answering when the graph is updated after calibration. On WebQSP (4,507 questions) and CWQ (5,696 questions) with their Freebase subgraphs, it applies retractions of supporting facts, random deletions, object replacements and additions, and compares six calibration rules over 20 random calibration/test splits.

## Layout
| Path | Contents |
|---|---|
| `code/kgcp.py` | relation-path beam search, graph updates, answer sets, abstention signals, Learn-then-Test certification and evaluation |
| `code/kgcp2.py` | stage 1: per-question statistics for every graph update |
| `code/analyze.py` | stage 2: random calibration/test splits and all calibration rules |
| `code/t2v2_kaggle.ipynb` | notebook used to run stage 1 on a Kaggle CPU session |
| `results/v2_*.csv.gz` | per-question statistics (510,150 rows; beams 8/64 for WebQSP, 6/32 for CWQ) |
| `results/t2v2_calibration_runs.csv.gz` | every split-level evaluation (36,000 rows) |
| `results/t2v2_summary_wide_beam.csv` | averages reported in the paper's tables |
| `results/tab_*.tex` | LaTeX table rows |
| `figures/fig_t2_retraction.png` | Figure 1 |
| `dataset_links.txt` | sources of every dataset and model used |

## Reproduce
1. Stage 1 (about 3 hours on a CPU): run `code/t2v2_kaggle.ipynb`. It downloads the RoG subgraph releases of WebQSP and CWQ and the `all-MiniLM-L6-v2` encoder from Hugging Face and writes `v2_*.csv.gz`.
2. Stage 2 (under a minute):
   ```
   pip install -r requirements.txt
   cd code && python analyze.py ../t2v2_calibration_runs.csv ../results/v2_*.csv.gz
   ```

## Data
WebQSP and CWQ subgraphs: `rmanluo/RoG-webqsp` and `rmanluo/RoG-cwq` on Hugging Face. See `dataset_links.txt` for the original sources.

## Licence
Code and derived results: MIT (see `LICENSE`). The underlying datasets keep their own licences.

## Citation
See `CITATION.cff`.
