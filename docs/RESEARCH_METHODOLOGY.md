# Research Methodology & Alignment with IEEE.pdf

Reference Paper: *"Active Learning Based Framework for Reducing Annotation Cost in Large Medical Imaging Datasets"* ([IEEE.pdf](IEEE.pdf)).

## 1. Mathematical Formulations Implemented

### A. Uncertainty-Based Sampling (`ml_engine/uncertainty/strategies.py`)
- **Least Confidence (Eq. 1):** $U_{LC}(x) = 1 - \max_c P_\theta(y_c \mid x)$
- **Margin Sampling (Eq. 2):** $U_{Margin}(x) = 1 - (P_\theta(y_1 \mid x) - P_\theta(y_2 \mid x))$, where $y_1, y_2$ are the top two predicted classes.
- **Entropy Sampling (Eq. 3):** $H(x) = -\sum_{c=1}^C P_\theta(y_c \mid x)\log P_\theta(y_c \mid x)$, normalized by $\log C$ for multi-class comparability with probability clipping at $\epsilon = 10^{-12}$.
- **MC Dropout Extension:** $T$ stochastic forward passes with dropout enabled in eval mode, computing Predictive Entropy and BALD Mutual Information ($H(\bar{p}) - \frac{1}{T}\sum_t H(p_t)$).

### B. Diversity-Based Core-Set Selection (`ml_engine/diversity/coreset.py`)
- **K-Center Greedy (Eq. 4):** Extracts penultimate embeddings $\phi(x)$ and selects $x^* = \arg\max_{x_i \in U} \min_{x_j \in L \cup S} d(\phi(x_i), \phi(x_j))$ using FAISS `IndexFlatL2` (Euclidean) or `IndexFlatIP` (Cosine), updating running minimum distances after every batch pick to prevent redundant clusters.

### C. Query-by-Committee (`ml_engine/committee/qbc.py`)
- **Committee Ensemble:** Trains $|C| \ge 3$ models with distinct random seeds, 85% bootstrap subsampling, and backbone diversity (`resnet18`, `conv_lite`, `efficientnet_b0`).
- **Vote Entropy (Eq. 5):** $V(x) = -\sum_{c=1}^C \frac{V_c}{|C|} \log \frac{V_c}{|C|}$, normalized by $\log(\min(|C|, C))$.
- **KL / Jensen-Shannon Divergence (Eq. 6):** $\frac{1}{|C|}\sum_{m=1}^{|C|} D_{KL}(P_{\theta_m} \| \bar{P})$, normalized by $\log C$.

### D. Hybrid Acquisition (`ml_engine/hybrid/selector.py`)
- Component scores are converted to comparable $[0, 1]$ scales via tie-aware **percentile-rank normalization**.
- Combined acquisition score: $H(x) = \alpha U(x) + \beta D(x) + \gamma Q(x)$ (default $\alpha=0.40, \beta=0.30, \gamma=0.30$, $\alpha+\beta+\gamma=1$) with batch-aware diversity updates and optional minority-class priority boost.

## 2. Leakage-Safe Splitting & Verification Boundaries
- Datasets are partitioned once upon ingestion into `train_pool` (70%), `val` (15%), and `test` (15%) using `GroupShuffleSplit` on pseudonymized patient IDs whenever available.
- `test` and `val` images are never queried by Active Learning.
- Unverified AI predictions (`provisional_unverified`), pseudo-labels (`pseudo_label`), and graph-propagated labels (`propagated_unverified`) are strictly isolated from doctor-verified ground truth (`doctor_verified`, `doctor_corrected`).

## 3. Experimental Integrity & Limitations
- No literature-reported figures (e.g., 40–70% reduction cited in survey studies) are displayed as results of this software.
- All charts and tables report measurements recorded from actual training and experiment runs executed on the uploaded datasets.
- Current CPU-compatible default settings (`resnet18` / `conv_lite` at `128x128`) prioritize rapid iterative feedback on local hardware; full high-resolution 3D volumetric DICOM segmentation remains an architectural extension.
