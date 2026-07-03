# RED_ROB Intelligent Candidate Discovery & Ranking Engine

A high-performance offline cascade candidate ranking pipeline designed for the RED_ROB recruitment discovery challenge. The system is engineered to handle 100,000+ candidates locally on standard CPU hardware, fully complying with the **5-minute wall-clock budget** and achieving **0% honeypot presence** in the final recommendation pool.

---

## 1. Quick Start & Setup

### System Prerequisites
* **Python version**: `3.11.x` (or `3.12.x`)
* **Hardware**: Minimum 8 GB RAM (16 GB recommended), CPU-only (no GPU needed)

### Installation
From the project root directory, install all required dependencies:
```bash
pip install -r requirements.txt
```

---

## 2. Reproduction Command
To reproduce the final top-100 candidate ranking CSV (`team_submission.csv`) from the raw dataset, run the following single command:

```bash
python rank_candidates.py --candidates candidates.jsonl --preloads preloads --jd job_description.docx --out team_submission.csv
```

### Argument Reference:
* `--candidates`: Path to the candidate dataset file (`candidates.jsonl`).
* `--preloads`: Path to the directory containing precomputed offline artifacts.
* `--jd`: Path to the job description file (supports native `.docx` and `.txt` parsing).
* `--out`: Output filename of the ranking CSV (e.g. `team_submission.csv`).

*Note: The script runs fully offline and finishes in **25–35 seconds**.*

---

## 3. Pre-computation Strategy
To comply with the 5-minute CPU constraint, all expensive model inference is computed offline:
1. **Dense Model**: `BAAI/bge-large-en-v1.5` is used to embed candidate profiles into 1024-dimensional vectors. The resulting matrix is saved as `preloads/candidate_embeddings.npy` (approx. 400 MB).
2. **Lexical Index**: A tokenized BM25 index is generated over searchable profile fields and saved as `preloads/bm25_index.pkl` (approx. 600 MB).

During the online ranking step, the pipeline only runs model inference on the **single input Job Description query** (takes < 0.1s on CPU) and performs a fast matrix dot-product for cosine similarity.

### Generating Pre-computed Artifacts
If you need to regenerate these preloads from the raw `candidates.jsonl` file, run:
```bash
python build_preloads.py --candidates candidates.jsonl --out preloads
```
*(Note: Pre-computation takes ~2 hours on CPU, but is much faster on GPU if CUDA is available. This step is a one-time pre-computation and is not part of the 5-minute online budget.)*

---

## 4. Anomaly Filtering & Honeypot Detection
Our pipeline applies strict hard filters in Step 2 to guarantee a **0% honeypot rate** and protect the submission from disqualification:
* **Sarvam AI / Krutrim Founding Date Violation**: Identifies and drops candidates who claim to have worked at these startups before their founding year of **2023** (e.g., in 2018 or 2020).
* **Zero-Duration Expert Skills**: Drops candidates who claim `advanced` or `expert` proficiency in skills but have exactly `0` months of duration.
* **Logical Checks**: Filters out profiles where `signup_date > last_active_date` or `expected_salary_min > max`.
* **Deduplication (Career Twins)**: Groups identical career histories and retains only the single best profile based on engagement metrics.
* **Consulting-Only Exclusion**: Drops candidates who have only worked at consulting/IT services firms (TCS, Wipro, Infosys, Accenture, Cognizant, Capgemini, Tech Mahindra, Genpact AI) throughout their career.

---

## 5. Methodology Summary
The engine operates on a multi-stage selection funnel:
1. **Job Description Parsing**: Scans job description text to identify required/preferred skills, preferred locations, and target experience bands.
2. **Hard Filtering**: Reduces the 100k candidate pool down to a clean set of ~15,200 eligible profiles by enforcing experience minimums, title domain checks, consulting-only exclusions, and honeypot filters.
3. **Lexical Retrieval (BM25)**: Queries the BM25 index to retrieve the top 5,000 candidate IDs.
4. **Dense Semantic Matching**: Compares the JD embedding against the candidate embeddings on CPU using cosine similarity, selecting the top 1,000.
5. **Unified Feature Scoring**: Calculates a weighted score combining Dense similarity (25%), BM25 (15%), Skill Match (20%), Semantic Career Relevance (15%), Product Company Experience ratio (10%), Avg Tenure (5%), Engagement Signals (5%), and Education Tier (5%), with unverified contact penalties.
6. **Deterministic Tie-Breaking**: Sorts candidates on the 4-decimal rounded score descending, and tie-breaks by `candidate_id` ascending, ensuring 100% compliance with the validator test suite.
