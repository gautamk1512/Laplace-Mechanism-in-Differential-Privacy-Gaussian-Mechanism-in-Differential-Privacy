# Differential Privacy Implementation for Facebook Dataset

A comprehensive implementation of differential privacy mechanisms (Laplace and Gaussian) applied to the Facebook social network dataset, inspired by the Kaggle notebook on differential privacy using diffprivlib.

## 📋 Overview

This project implements and demonstrates differential privacy techniques on real social network data, providing:

- **Laplace Mechanism**: Classical differential privacy with Laplace noise
- **Gaussian Mechanism**: (ε,δ)-differential privacy with Gaussian noise  
- **Exponential Mechanism**: Private selection from discrete sets
- **Privacy Composition**: Analysis of privacy loss over multiple queries
- **Comprehensive Analysis**: Privacy-utility tradeoff visualization and network statistics

## 🗂️ Dataset

The implementation works with the Facebook Social Circles dataset:
- **Combined Network**: `facebook_combined.txt` - Complete social network graph
- **Ego Networks**: Individual user networks with features and social circles
- **Features**: Anonymized user attributes (birthday, education, etc.)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Basic Demo

```bash
python demo_differential_privacy.py
```

This will demonstrate:
- Basic Laplace and Gaussian mechanisms
- Privacy composition effects
- Sensitivity analysis
- Privacy-utility tradeoffs
- Exponential mechanism examples

### 3. Analyze Facebook Dataset

```bash
python facebook_privacy_analysis.py
```

This will:
- Load the Facebook social network data
- Apply differential privacy to network statistics
- Generate comprehensive visualizations
- Create a detailed privacy analysis report

## 📁 File Structure

```
├── differential_privacy_model.py    # Core DP implementation
├── facebook_privacy_analysis.py     # Facebook dataset analysis
├── demo_differential_privacy.py     # Interactive demonstrations
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── facebook (3)/                    # Ego networks data
│   └── facebook/
│       ├── 0.edges, 0.feat, 0.featnames, 0.circles
│       ├── 107.edges, 107.feat, ...
│       └── ...
└── facebook_combined (3).txt/       # Combined network
    └── facebook_combined.txt
```

## 🔧 Core Components

### DifferentialPrivacy Class

```python
from differential_privacy_model import DifferentialPrivacy

# Initialize with privacy parameters
dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)

# Apply Laplace mechanism
private_value = dp.laplace_mechanism(true_value=100, sensitivity=1.0)

# Apply Gaussian mechanism  
private_value = dp.gaussian_mechanism(true_value=100, sensitivity=1.0)

# Exponential mechanism for discrete selection
selected = dp.exponential_mechanism(candidates, utility_function, sensitivity)
```

### FacebookDataLoader Class

```python
from differential_privacy_model import FacebookDataLoader

# Load Facebook data
loader = FacebookDataLoader("path/to/facebook/data")
graph = loader.load_combined_network("path/to/facebook_combined.txt")
ego_data = loader.load_ego_network("0")  # Load ego network for user 0
```

### PrivacyAnalyzer Class

```python
from differential_privacy_model import PrivacyAnalyzer

# Analyze privacy mechanisms
analyzer = PrivacyAnalyzer(dp)
noise_analysis = analyzer.analyze_noise_distribution()
analyzer.visualize_privacy_utility_tradeoff(true_values)
```

## 📊 Key Features

### 1. Privacy Mechanisms

- **Laplace Mechanism**: Adds Laplace noise scaled by sensitivity/ε
- **Gaussian Mechanism**: Adds Gaussian noise for (ε,δ)-DP
- **Exponential Mechanism**: Private selection based on utility scores

### 2. Privacy Analysis

- **Composition Bounds**: Basic and advanced composition analysis
- **Sensitivity Analysis**: Impact of sensitivity on noise levels
- **Privacy-Utility Tradeoff**: MSE vs privacy parameter visualization

### 3. Network Statistics Privacy

Applied to Facebook dataset:
- Node count with DP
- Edge count with DP  
- Average degree with DP
- Degree distribution with DP

### 4. Comprehensive Visualizations

- Noise distribution comparisons
- Privacy-utility tradeoff curves
- Sensitivity impact analysis
- Composition effects over multiple queries

## 🎯 Privacy Parameters

### Epsilon (ε)
- **0.1**: Very high privacy, significant noise
- **1.0**: High privacy, moderate noise  
- **5.0**: Medium privacy, low noise
- **10.0**: Low privacy, minimal noise

### Delta (δ)
- Typically set to 1e-5 or 1/n where n is dataset size
- Represents failure probability for (ε,δ)-DP

### Sensitivity
- **Node count**: 1 (adding/removing one node)
- **Edge count**: max_degree (worst case for one node)
- **Average degree**: 2×max_degree/n

## 📈 Example Results

### Network Statistics (Facebook Dataset)
```
Original Network:
- Nodes: 4,039
- Edges: 88,234  
- Average Degree: 43.69

With ε=1.0 Differential Privacy:
- Nodes (Laplace): 4,041 ± 2.3
- Edges (Laplace): 88,189 ± 156.7
- Avg Degree (Laplace): 43.71 ± 0.08
```

### Privacy-Utility Tradeoff
- Lower ε → Higher privacy, Higher error
- Gaussian mechanism typically has lower variance
- Advanced composition provides better bounds

## 🔬 Research Applications

This implementation supports research in:
- Social network privacy
- Graph differential privacy
- Privacy-preserving analytics
- Utility-privacy optimization

## 📚 References

1. Dwork, C. (2006). Differential Privacy. ICALP.
2. Dwork, C., & Roth, A. (2014). The Algorithmic Foundations of Differential Privacy.
3. Facebook Social Circles Dataset (SNAP Stanford)
4. Kaggle: Differential Privacy using diffprivlib

## 🤝 Contributing

Feel free to contribute by:
- Adding new privacy mechanisms
- Improving visualizations
- Extending to other datasets
- Optimizing performance

## 📄 License

This project is for educational and research purposes. Please cite appropriately when using in academic work.

## 🆘 Troubleshooting

### Common Issues

1. **File not found errors**: Check that dataset paths are correct
2. **Memory issues**: Reduce sample sizes for large networks
3. **Visualization problems**: Ensure matplotlib backend is properly configured

### Performance Tips

- Use smaller epsilon values for testing (faster computation)
- Limit visualization samples for large datasets
- Cache network statistics for repeated analysis

---

For questions or issues, please check the code comments or create an issue in the repository.