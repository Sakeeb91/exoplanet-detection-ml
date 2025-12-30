# Exoplanet Detection and Characterization - Implementation Plan

## Expert Role

**ML Engineer with Astrophysics Domain Expertise**

This role is optimal because the project requires:
- Deep understanding of time-series ML techniques (transit detection is fundamentally a signal processing problem)
- Domain knowledge of stellar photometry and transit physics
- Experience with imbalanced classification (exoplanets are rare events)
- Familiarity with astronomical data formats and tools (FITS, Lightkurve)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        EXOPLANET DETECTION PIPELINE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐ │
│  │ Data Sources │───▶│ Preprocessor │───▶│   Feature    │───▶│  Model    │ │
│  │              │    │              │    │  Extractor   │    │  Trainer  │ │
│  │ - Kaggle     │    │ - Detrend    │    │              │    │           │ │
│  │ - NASA API   │    │ - Normalize  │    │ - Transit    │    │ - RF      │ │
│  │ - Lightkurve │    │ - Clip       │    │   features   │    │ - XGBoost │ │
│  │              │    │ - Fill gaps  │    │ - Periodic   │    │ - CNN     │ │
│  └──────────────┘    └──────────────┘    │   features   │    └─────┬─────┘ │
│                                          └──────────────┘          │       │
│                                                                    ▼       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐ │
│  │   Outputs    │◀───│  Evaluator   │◀───│   Predictor  │◀───│  Trained  │ │
│  │              │    │              │    │              │    │   Model   │ │
│  │ - Candidates │    │ - Precision  │    │ - Classify   │    │           │ │
│  │ - Reports    │    │ - Recall     │    │ - Confidence │    │ - Saved   │ │
│  │ - Viz        │    │ - ROC/AUC    │    │ - Explain    │    │   .pkl    │ │
│  └──────────────┘    └──────────────┘    └──────────────┘    └───────────┘ │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Ingestion**: Download light curves from Kaggle (development) or NASA APIs (production)
2. **Preprocessing**: Remove systematic trends, normalize flux, handle missing data
3. **Feature Engineering**: Extract transit-specific and periodicity features
4. **Training**: Train classification models on labeled TCE data
5. **Inference**: Classify new light curves with confidence scores
6. **Evaluation**: Track precision/recall, generate confusion matrices

---

## Technology Selection

| Component | Choice | Rationale | Fallback |
|-----------|--------|-----------|----------|
| Data Download | Lightkurve | NASA-official, handles FITS | astroquery + manual parsing |
| Preprocessing | NumPy + SciPy | Fast, well-documented | Pandas |
| Feature Extraction | Custom + tsfresh | Domain-specific + automated | All custom |
| ML Framework | Scikit-learn | Simple, interpretable | XGBoost |
| Deep Learning | PyTorch | If RF insufficient | TensorFlow |
| Experiment Tracking | MLflow (free) | Local logging | CSV + JSON |
| Testing | Pytest | Standard, good fixtures | Unittest |

### Tradeoffs

- **Scikit-learn vs PyTorch**: Start with Random Forest for interpretability. CNN only if baseline <0.9 AUC.
- **Lightkurve vs raw FITS**: Lightkurve abstracts complexity but adds dependency. Worth it for faster iteration.
- **tsfresh vs custom features**: tsfresh generates thousands of features automatically but may be slow. Use for exploration, then select important ones.

---

## Phased Implementation Plan

### Phase 1: Data Pipeline Foundation

**Scope**: Get data flowing from source to processed format

**Files to Create**:
- `src/data/__init__.py`
- `src/data/download.py` - Download functions
- `src/data/preprocess.py` - Cleaning functions
- `configs/data_config.yaml` - Paths and parameters

**Deliverables**:
- Script that downloads Kaggle subset (~5,000 stars)
- Preprocessed light curves saved as NumPy arrays
- Visualization of sample light curves before/after preprocessing

**Verification**:
```bash
python src/data/download.py --dataset kaggle
python src/data/preprocess.py --input data/raw --output data/processed
# Should produce: data/processed/light_curves.npy, data/processed/labels.npy
```

**Technical Challenges**:
- Kaggle API authentication (need kaggle.json in ~/.kaggle/)
- Missing data handling (Kepler has gaps from spacecraft issues)
- Memory management for large arrays

**Definition of Done**:
- [ ] Downloaded data in data/raw/
- [ ] Processed arrays in data/processed/
- [ ] At least 3 sample visualizations saved
- [ ] Preprocessing reproduces published detrending results

**Code Skeleton**:
```python
# src/data/download.py
import os
from pathlib import Path

def download_kaggle_dataset(output_dir: Path) -> Path:
    """Download the Kaggle exoplanet dataset.

    Returns:
        Path to downloaded data directory
    """
    # TODO: Implement Kaggle API download
    pass

def download_kepler_tce(output_dir: Path, limit: int = 1000) -> Path:
    """Download Kepler TCE data via Lightkurve.

    Args:
        output_dir: Where to save data
        limit: Max number of targets

    Returns:
        Path to downloaded data directory
    """
    # TODO: Implement Lightkurve download
    pass
```

---

### Phase 2: Feature Engineering

**Scope**: Extract meaningful features from light curves

**Files to Create**:
- `src/features/__init__.py`
- `src/features/transit_features.py` - Transit-specific features
- `src/features/periodic_features.py` - Periodicity detection
- `src/features/feature_pipeline.py` - Combined pipeline

**Deliverables**:
- Feature extraction pipeline producing tabular data
- Feature importance analysis notebook
- Documentation of each feature's physical meaning

**Key Features to Extract**:
1. **Transit Features**:
   - Transit depth (flux dip magnitude)
   - Transit duration
   - Ingress/egress slope
   - Transit signal-to-noise ratio

2. **Periodic Features**:
   - Dominant period (Box Least Squares)
   - Period significance
   - Secondary eclipse presence

3. **Statistical Features**:
   - Flux variance, skewness, kurtosis
   - Autocorrelation at transit period

**Verification**:
```bash
python -c "from src.features import extract_all_features; print(extract_all_features(test_curve).shape)"
# Should output: (1, 25) or similar
```

**Technical Challenges**:
- BLS period search is computationally expensive (use Astropy implementation)
- Distinguishing eclipsing binaries from planets requires careful feature design

**Definition of Done**:
- [ ] Feature matrix generated for all training data
- [ ] Features documented with physical interpretation
- [ ] Feature importance ranked by RF

---

### Phase 3: Baseline Model

**Scope**: Train and evaluate Random Forest classifier

**Files to Create**:
- `src/models/__init__.py`
- `src/models/random_forest.py` - RF model wrapper
- `src/models/train.py` - Training script
- `src/models/evaluate.py` - Evaluation metrics

**Deliverables**:
- Trained RF model achieving >0.85 AUC on validation set
- Confusion matrix and classification report
- Feature importance visualization

**Verification**:
```bash
python src/models/train.py --model rf --output models/rf_baseline.pkl
python src/models/evaluate.py --model models/rf_baseline.pkl --data data/processed/test.npy
# Should print: AUC: 0.XX, Precision: 0.XX, Recall: 0.XX
```

**Technical Challenges**:
- Class imbalance (planets are ~1% of candidates) - use SMOTE or class weights
- Hyperparameter tuning without overfitting - use cross-validation

**Definition of Done**:
- [ ] Model achieves >0.85 AUC on held-out test set
- [ ] Precision >0.7 at 0.5 recall threshold
- [ ] Model saved and reproducibly loadable

---

### Phase 4: Model Improvements (Optional)

**Scope**: If baseline insufficient, implement CNN on raw light curves

**Files to Create**:
- `src/models/cnn.py` - 1D CNN architecture
- `src/models/data_loader.py` - PyTorch DataLoader

**Deliverables**:
- CNN model with attention mechanism
- Comparison against RF baseline
- Grad-CAM visualizations of what CNN focuses on

**Definition of Done**:
- [ ] CNN outperforms RF by >0.02 AUC
- [ ] Training completes in <2 hours on CPU
- [ ] Interpretability visualizations generated

---

### Phase 5: Production Pipeline

**Scope**: End-to-end inference on new data

**Files to Create**:
- `src/predict.py` - Inference script
- `src/visualization/transit_viz.py` - Result visualization

**Deliverables**:
- CLI for running predictions on new light curves
- PDF report generation for candidates
- Integration with Lightkurve for direct Kepler ID queries

**Definition of Done**:
- [ ] Can process a Kepler ID and output classification
- [ ] Report includes light curve plot with transit highlighted
- [ ] Confidence calibration verified

---

## Risk Assessment

| Risk | Likelihood | Impact | Early Warning | Mitigation |
|------|------------|--------|---------------|------------|
| Kaggle data differs from production | High | Medium | Features don't generalize | Validate on TCE subset early |
| Class imbalance hurts recall | High | High | Recall <0.5 on val | Use SMOTE, focal loss, or sampling |
| BLS period search too slow | Medium | Low | >1 min per star | Parallelize or use GPU implementation |
| Model overfits to Kepler systematics | Medium | High | Train/val gap >0.05 AUC | Cross-validate across quarters |
| Lightkurve API changes | Low | Medium | Import errors | Pin version, have fallback |

---

## Testing Strategy

### Testing Framework: Pytest

### Test Categories

1. **Unit Tests** (`tests/unit/`)
   - Test individual preprocessing functions
   - Test feature extraction on synthetic data
   - Test model loading/saving

2. **Integration Tests** (`tests/integration/`)
   - Test full pipeline from raw data to prediction
   - Test with known confirmed planets (should classify correctly)

3. **Validation Tests** (`tests/validation/`)
   - Test model performance metrics
   - Test calibration of confidence scores

### First Three Tests to Write

```python
# tests/unit/test_preprocess.py
import numpy as np
from src.data.preprocess import normalize_flux, remove_outliers

def test_normalize_flux_range():
    """Normalized flux should have median ~1.0."""
    raw_flux = np.array([100, 101, 99, 100, 102])
    normalized = normalize_flux(raw_flux)
    assert 0.98 < np.median(normalized) < 1.02

def test_remove_outliers_preserves_transits():
    """Outlier removal should not remove transit dips."""
    flux = np.ones(100)
    flux[50:55] = 0.99  # 1% transit dip (real signal)
    flux[75] = 1.5  # Outlier (cosmic ray)
    cleaned = remove_outliers(flux, sigma=3)
    assert cleaned[52] < 1.0  # Transit preserved
    assert cleaned[75] < 1.2  # Outlier clipped

def test_feature_extraction_shape():
    """Feature extractor should return expected dimensions."""
    from src.features import extract_all_features
    flux = np.random.randn(1000) * 0.01 + 1.0
    features = extract_all_features(flux)
    assert features.shape[0] == 1  # One sample
    assert features.shape[1] >= 10  # At least 10 features
```

---

## First Concrete Task

### File to Create: `src/data/download.py`

### Function Signature:
```python
def download_kaggle_dataset(
    output_dir: str = "data/raw",
    dataset_name: str = "keplersmachines/kepler-labelled-time-series-data"
) -> Path:
    """Download the Kaggle exoplanet dataset.

    Args:
        output_dir: Directory to save downloaded files
        dataset_name: Kaggle dataset identifier

    Returns:
        Path to the downloaded CSV file

    Raises:
        FileNotFoundError: If Kaggle credentials not configured
    """
```

### Starter Code:
```python
# src/data/download.py
"""Data download utilities for exoplanet detection."""

import os
from pathlib import Path
import subprocess
import sys


def check_kaggle_credentials() -> bool:
    """Check if Kaggle API credentials are configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def download_kaggle_dataset(
    output_dir: str = "data/raw",
    dataset_name: str = "keplersmachines/kepler-labelled-time-series-data"
) -> Path:
    """Download the Kaggle exoplanet dataset.

    Args:
        output_dir: Directory to save downloaded files
        dataset_name: Kaggle dataset identifier

    Returns:
        Path to the downloaded data directory

    Raises:
        FileNotFoundError: If Kaggle credentials not configured
        subprocess.CalledProcessError: If download fails
    """
    if not check_kaggle_credentials():
        raise FileNotFoundError(
            "Kaggle credentials not found. Please place kaggle.json in ~/.kaggle/"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Download using kaggle CLI
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_name,
        "-p", str(output_path),
        "--unzip"
    ]

    print(f"Downloading {dataset_name}...")
    subprocess.run(cmd, check=True)
    print(f"Downloaded to {output_path}")

    return output_path


if __name__ == "__main__":
    download_kaggle_dataset()
```

### Verification:
```bash
# First, ensure kaggle is installed
pip install kaggle

# Run the download script
python src/data/download.py

# Verify files exist
ls data/raw/
# Should show: exoTest.csv, exoTrain.csv
```

### First Commit Message:
```
feat: Add Kaggle dataset download utility

- Implement download_kaggle_dataset() for fetching Kepler light curves
- Add credential checking for Kaggle API
- Create data/raw directory structure
```

---

## Learning Notes (for Junior Developer)

### Concepts to Understand Before Coding:

1. **Transit Photometry**: A planet passing in front of a star causes a periodic dip in brightness. The dip depth tells us the planet's size relative to the star.

2. **Light Curves**: Time series of stellar brightness measurements. Kepler observed stars every 30 minutes for years.

3. **Box Least Squares (BLS)**: Algorithm for finding periodic box-shaped signals (transits) in noisy data. More sensitive than Fourier methods for transit detection.

4. **Class Imbalance**: Only ~1% of Kepler candidates are confirmed planets. Models will learn to always predict "not a planet" unless we address this.

5. **Systematic Trends**: Spacecraft pointing variations cause slow brightness drifts that must be removed before transit search.

### Resources:
- Lightkurve tutorials: https://docs.lightkurve.org/tutorials/
- Transit detection paper: https://arxiv.org/abs/astro-ph/0206099 (BLS algorithm)
- Kepler data handbook: https://archive.stsci.edu/kepler/manuals/
