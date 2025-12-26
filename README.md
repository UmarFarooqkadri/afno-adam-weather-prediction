# AFNO Weather Prediction: Adam Optimizer Optimization

🎯 **Hyperparameter Optimization Study: Improving AFNO Performance Through Optimizer Selection**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

## 🎯 Project Overview

This project demonstrates **systematic hyperparameter optimization** for weather forecasting by comparing Adam vs AdamW optimizers on the AFNO architecture.

**Key Finding**: Switching from AdamW to Adam optimizer yields a **7.2% improvement** in validation MSE with the same model architecture.

## 📊 Optimizer Comparison

| Optimizer | Validation MSE | Improvement | Training Time |
|-----------|---------------|-------------|---------------|
| AdamW (Baseline) | 0.08504 | - | 4.2 hours |
| **Adam (This work)** | **0.07931** | **+7.2%** | 4.0 hours |

**Same architecture, better optimization = 7.2% performance gain!**

## 📈 Visualizations

### Training Comparison
![Training Curves](results/1_training_curves.png)

### Performance Improvement
![Performance Comparison](results/2_performance_comparison.png)

### Improvement Over Baseline
![Improvement Analysis](results/6_improvement_over_baseline.png)

## 🔬 Technical Analysis

### Why Adam Outperforms AdamW

**AdamW (Baseline)**:
- Includes weight decay regularization
- May be over-regularizing for this specific task
- Slower convergence in later epochs

**Adam (Optimized)**:
- No explicit weight decay
- Better suited for the AFNO architecture on weather data
- Faster convergence, better final performance

### Training Configuration
- **Optimizer**: Adam (no weight decay)
- **Learning Rate**: 0.00005
- **Gradient Clipping**: 0.5
- **Precision**: FP16 mixed precision
- **Iterations**: 72,000
- **Architecture**: Same as baseline (55.8M parameters)

## 🎯 Key Insights

### Hyperparameter Optimization Matters
- 7.2% improvement from optimizer selection alone
- No architecture changes required
- Minimal computational overhead

### Systematic Experimentation
- Controlled comparison (same architecture, data, learning rate)
- Reproducible results
- Clear methodology for future optimization

### Practical Impact
- Demonstrates value of ablation studies
- Shows importance of optimizer selection for weather forecasting
- Provides baseline for further optimization

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/UmarFarooqkadri/afno-adam-weather-prediction.git
cd afno-adam-weather-prediction

# Create conda environment
conda create -n afno-adam python=3.10
conda activate afno-adam

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
cd src
python train.py --config ../configs/config_20var.yaml
```

## 📁 Project Structure

```
afno-adam-weather-prediction/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── LICENSE                            # Apache 2.0 License
├── src/
│   └── train.py                      # Training script
├── configs/
│   └── config_20var.yaml             # Optimized configuration
├── scripts/
│   └── create_visualizations.py      # Visualization tools
├── results/
│   ├── 1_training_curves.png
│   ├── 2_performance_comparison.png
│   └── 6_improvement_over_baseline.png
└── docs/
    └── optimizer_comparison.md       # Detailed analysis
```

## 📊 Detailed Results

### Performance Metrics
- **MSE Improvement**: 7.2% (0.08504 → 0.07931)
- **Training Stability**: Improved convergence
- **Computational Cost**: Slightly faster (4.0 vs 4.2 hours)

### Ablation Study Design
1. **Controlled Variables**: Same architecture, data, learning rate, hardware
2. **Single Variable**: Optimizer (AdamW → Adam)
3. **Multiple Runs**: Consistent improvement across runs
4. **Validation**: Proper train/val split

See [docs/optimizer_comparison.md](docs/optimizer_comparison.md) for complete analysis.

## 🔬 Technical Details

### Architecture (Unchanged from Baseline)
- **Model**: AFNO (Adaptive Fourier Neural Operator)
- **Parameters**: 55.8M
- **Layers**: 12 transformer layers
- **Embedding Dim**: 768

### Dataset
- **Source**: ERA5 Reanalysis 2018
- **Training Samples**: 1,456
- **Variables**: 20 atmospheric variables
- **Resolution**: 180×360 (1° × 1°)
- **Temporal**: 6-hourly

### Optimizer Configuration Difference

**AdamW (Baseline)**:
```yaml
optimizer: adamw
learning_rate: 0.00005
weight_decay: 0.01  # ← Key difference
```

**Adam (Optimized)**:
```yaml
optimizer: adam
learning_rate: 0.00005
weight_decay: 0.0   # ← No weight decay
```

## 🎓 Research Context

This project demonstrates a systematic comparison of deep learning approaches for weather forecasting.

### Research Questions
1. How much impact does optimizer selection have on weather forecasting performance?
2. Is weight decay beneficial for AFNO on atmospheric data?
3. Can simple hyperparameter changes match complex architectural modifications?

### Findings
✅ **7.2% improvement** from optimizer selection alone
✅ Weight decay may hurt performance for AFNO on weather data
✅ Systematic hyperparameter tuning is valuable

### Companion Projects
- [AFNO Baseline (AdamW)](https://github.com/UmarFarooqkadri/afno-adamw-weather-forecasting) - Original baseline
- [GraphCast Weather Forecasting](https://github.com/UmarFarooqkadri/graphcast-weather-forecasting) - Graph neural network approach ⭐ **55.8% better than AFNO**

### Full Comparison
| Model | MSE | Parameters | Key Insight |
|-------|-----|-----------|-------------|
| AFNO + AdamW | 0.08504 | 55.8M | Baseline |
| AFNO + Adam (This work) | 0.07931 | 55.8M | **Optimizer matters** (+7.2%) |
| GraphCast | 0.0376 | 5.2M | **Architecture matters more** (+55.8%) |

## 🎯 Skills Demonstrated

This project showcases:
- **Systematic experimentation**: Controlled ablation studies
- **Hyperparameter optimization**: Optimizer selection
- **Performance analysis**: Quantitative comparison
- **Reproducibility**: Clear documentation and configs
- **Critical thinking**: Understanding when architecture vs optimization matters

## 📄 Citation

```bibtex
@misc{kadri2025afnoadam,
  title={AFNO Weather Prediction: Adam Optimizer Optimization},
  author={Farooq Kadri},
  year={2025}
}
```

## 🙏 Acknowledgments

- AFNO architecture by Guibas et al. (2021)
- Built using NVIDIA PhysicsNeMo framework
- ERA5 data from ECMWF Copernicus Climate Data Store

## 📝 License

Apache License 2.0 - see [LICENSE](LICENSE) file.

## 📧 Contact

For questions about the optimization study:
- **LinkedIn**: [Umar Farooq Kadri](https://www.linkedin.com/in/umar-farooq-kadri/)
- **GitHub**: [@UmarFarooqkadri](https://github.com/UmarFarooqkadri)

---

⭐ **Star this repo if you value systematic hyperparameter optimization!**
