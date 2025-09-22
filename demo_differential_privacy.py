"""
Comprehensive Demo of Differential Privacy Mechanisms
Interactive demonstration of Laplace and Gaussian mechanisms on Facebook dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from differential_privacy_model import DifferentialPrivacy, FacebookDataLoader, PrivacyAnalyzer
import warnings
warnings.filterwarnings('ignore')

def demo_basic_mechanisms():
    """Demonstrate basic differential privacy mechanisms"""
    print("=" * 60)
    print("DEMO 1: BASIC DIFFERENTIAL PRIVACY MECHANISMS")
    print("=" * 60)
    
    # Initialize DP with different privacy levels
    privacy_levels = [
        (0.1, "Very High Privacy"),
        (1.0, "High Privacy"), 
        (5.0, "Medium Privacy"),
        (10.0, "Low Privacy")
    ]
    
    true_value = 100
    sensitivity = 1.0
    
    print(f"True value: {true_value}")
    print(f"Sensitivity: {sensitivity}")
    print()
    
    results = []
    
    for epsilon, description in privacy_levels:
        dp = DifferentialPrivacy(epsilon=epsilon, delta=1e-5)
        
        # Apply mechanisms multiple times to show variance
        laplace_results = [dp.laplace_mechanism(true_value, sensitivity) for _ in range(10)]
        gaussian_results = [dp.gaussian_mechanism(true_value, sensitivity) for _ in range(10)]
        
        laplace_mean = np.mean(laplace_results)
        laplace_std = np.std(laplace_results)
        gaussian_mean = np.mean(gaussian_results)
        gaussian_std = np.std(gaussian_results)
        
        print(f"{description} (ε={epsilon}):")
        print(f"  Laplace: {laplace_mean:.2f} ± {laplace_std:.2f}")
        print(f"  Gaussian: {gaussian_mean:.2f} ± {gaussian_std:.2f}")
        print()
        
        results.append({
            'epsilon': epsilon,
            'description': description,
            'laplace_mean': laplace_mean,
            'laplace_std': laplace_std,
            'gaussian_mean': gaussian_mean,
            'gaussian_std': gaussian_std
        })
    
    return results

def demo_composition():
    """Demonstrate privacy composition"""
    print("=" * 60)
    print("DEMO 2: PRIVACY COMPOSITION")
    print("=" * 60)
    
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    
    # Simulate multiple queries
    num_queries_list = [1, 5, 10, 20, 50]
    
    print("Privacy loss under composition:")
    print("Queries | Basic Composition | Advanced Composition")
    print("-" * 50)
    
    for num_queries in num_queries_list:
        basic_eps, basic_delta = dp.composition_privacy_loss(num_queries)
        advanced_eps, advanced_delta = dp.advanced_composition_privacy_loss(num_queries)
        
        print(f"{num_queries:7d} | ε={basic_eps:.2f}, δ={basic_delta:.2e} | "
              f"ε={advanced_eps:.2f}, δ={advanced_delta:.2e}")
    
    print()

def demo_sensitivity_analysis():
    """Demonstrate sensitivity analysis"""
    print("=" * 60)
    print("DEMO 3: SENSITIVITY ANALYSIS")
    print("=" * 60)
    
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    true_value = 50
    
    sensitivities = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    print(f"True value: {true_value}")
    print("Sensitivity | Laplace Result | Gaussian Result | Noise Level")
    print("-" * 65)
    
    for sensitivity in sensitivities:
        laplace_result = dp.laplace_mechanism(true_value, sensitivity)
        gaussian_result = dp.gaussian_mechanism(true_value, sensitivity)
        
        laplace_noise = abs(laplace_result - true_value)
        gaussian_noise = abs(gaussian_result - true_value)
        
        print(f"{sensitivity:11.1f} | {laplace_result:14.2f} | {gaussian_result:15.2f} | "
              f"L:{laplace_noise:.2f}, G:{gaussian_noise:.2f}")
    
    print()

def demo_utility_analysis():
    """Demonstrate utility analysis with different epsilon values"""
    print("=" * 60)
    print("DEMO 4: PRIVACY-UTILITY TRADEOFF ANALYSIS")
    print("=" * 60)
    
    # Generate sample data
    np.random.seed(42)
    true_values = np.random.normal(100, 20, 100)
    sensitivity = 1.0
    
    epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    print("Epsilon | Laplace MSE | Gaussian MSE | Laplace MAE | Gaussian MAE")
    print("-" * 70)
    
    for epsilon in epsilon_values:
        dp = DifferentialPrivacy(epsilon=epsilon, delta=1e-5)
        
        laplace_results = [dp.laplace_mechanism(val, sensitivity) for val in true_values]
        gaussian_results = [dp.gaussian_mechanism(val, sensitivity) for val in true_values]
        
        laplace_mse = np.mean([(lr - tv)**2 for lr, tv in zip(laplace_results, true_values)])
        gaussian_mse = np.mean([(gr - tv)**2 for gr, tv in zip(gaussian_results, true_values)])
        
        laplace_mae = np.mean([abs(lr - tv) for lr, tv in zip(laplace_results, true_values)])
        gaussian_mae = np.mean([abs(gr - tv) for gr, tv in zip(gaussian_results, true_values)])
        
        print(f"{epsilon:7.1f} | {laplace_mse:11.2f} | {gaussian_mse:12.2f} | "
              f"{laplace_mae:11.2f} | {gaussian_mae:12.2f}")
    
    print()

def demo_exponential_mechanism():
    """Demonstrate exponential mechanism"""
    print("=" * 60)
    print("DEMO 5: EXPONENTIAL MECHANISM")
    print("=" * 60)
    
    # Example: Private selection of most popular item
    items = ['A', 'B', 'C', 'D', 'E']
    true_counts = [45, 30, 15, 8, 2]  # True popularity counts
    
    def utility_function(item):
        """Utility function returns the count for each item"""
        return true_counts[items.index(item)]
    
    sensitivity = 1  # Adding/removing one person changes count by at most 1
    
    print("True popularity counts:")
    for item, count in zip(items, true_counts):
        print(f"  {item}: {count}")
    print()
    
    epsilon_values = [0.1, 1.0, 10.0]
    
    for epsilon in epsilon_values:
        dp = DifferentialPrivacy(epsilon=epsilon, delta=1e-5)
        
        # Run exponential mechanism multiple times
        selections = []
        for _ in range(1000):
            selected = dp.exponential_mechanism(items, utility_function, sensitivity)
            selections.append(selected)
        
        # Count selections
        selection_counts = pd.Series(selections).value_counts()
        
        print(f"Exponential mechanism results (ε={epsilon}):")
        for item in items:
            count = selection_counts.get(item, 0)
            percentage = (count / 1000) * 100
            print(f"  {item}: {count:3d}/1000 ({percentage:5.1f}%)")
        print()

def create_comprehensive_visualization():
    """Create comprehensive visualization of all mechanisms"""
    print("=" * 60)
    print("CREATING COMPREHENSIVE VISUALIZATIONS")
    print("=" * 60)
    
    # Set up the plot
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    
    # Demo 1: Noise distributions
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    sensitivity = 1.0
    num_samples = 10000
    
    laplace_noise = [dp.laplace_mechanism(0, sensitivity) for _ in range(num_samples)]
    gaussian_noise = [dp.gaussian_mechanism(0, sensitivity) for _ in range(num_samples)]
    
    axes[0, 0].hist(laplace_noise, bins=50, alpha=0.7, label='Laplace', density=True)
    axes[0, 0].hist(gaussian_noise, bins=50, alpha=0.7, label='Gaussian', density=True)
    axes[0, 0].set_title('Noise Distribution Comparison (ε=1.0)')
    axes[0, 0].set_xlabel('Noise Value')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Demo 2: Privacy-utility tradeoff
    epsilon_range = np.logspace(-1, 1, 20)
    true_values = [100] * 100
    
    mse_laplace = []
    mse_gaussian = []
    
    for eps in epsilon_range:
        dp_temp = DifferentialPrivacy(epsilon=eps, delta=1e-5)
        
        laplace_vals = [dp_temp.laplace_mechanism(val, sensitivity) for val in true_values]
        gaussian_vals = [dp_temp.gaussian_mechanism(val, sensitivity) for val in true_values]
        
        mse_l = np.mean([(lv - tv)**2 for lv, tv in zip(laplace_vals, true_values)])
        mse_g = np.mean([(gv - tv)**2 for gv, tv in zip(gaussian_vals, true_values)])
        
        mse_laplace.append(mse_l)
        mse_gaussian.append(mse_g)
    
    axes[0, 1].loglog(epsilon_range, mse_laplace, 'o-', label='Laplace', linewidth=2)
    axes[0, 1].loglog(epsilon_range, mse_gaussian, 's-', label='Gaussian', linewidth=2)
    axes[0, 1].set_xlabel('Privacy Parameter (ε)')
    axes[0, 1].set_ylabel('Mean Squared Error')
    axes[0, 1].set_title('Privacy-Utility Tradeoff')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Demo 3: Sensitivity impact
    sensitivities = np.linspace(0.1, 5.0, 20)
    dp_fixed = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    
    laplace_vars = []
    gaussian_vars = []
    
    for sens in sensitivities:
        laplace_samples = [dp_fixed.laplace_mechanism(0, sens) for _ in range(1000)]
        gaussian_samples = [dp_fixed.gaussian_mechanism(0, sens) for _ in range(1000)]
        
        laplace_vars.append(np.var(laplace_samples))
        gaussian_vars.append(np.var(gaussian_samples))
    
    axes[1, 0].plot(sensitivities, laplace_vars, 'o-', label='Laplace', linewidth=2)
    axes[1, 0].plot(sensitivities, gaussian_vars, 's-', label='Gaussian', linewidth=2)
    axes[1, 0].set_xlabel('Sensitivity')
    axes[1, 0].set_ylabel('Noise Variance')
    axes[1, 0].set_title('Sensitivity vs Noise Variance (ε=1.0)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Demo 4: Composition effects
    num_queries = range(1, 51)
    dp_comp = DifferentialPrivacy(epsilon=0.1, delta=1e-5)
    
    basic_eps = [dp_comp.composition_privacy_loss(n)[0] for n in num_queries]
    advanced_eps = [dp_comp.advanced_composition_privacy_loss(n)[0] for n in num_queries]
    
    axes[1, 1].plot(num_queries, basic_eps, 'o-', label='Basic Composition', linewidth=2)
    axes[1, 1].plot(num_queries, advanced_eps, 's-', label='Advanced Composition', linewidth=2)
    axes[1, 1].set_xlabel('Number of Queries')
    axes[1, 1].set_ylabel('Total Privacy Loss (ε)')
    axes[1, 1].set_title('Privacy Loss under Composition')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Demo 5: Epsilon comparison for fixed query
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
    true_val = 100
    
    laplace_results = []
    gaussian_results = []
    
    for eps in epsilons:
        dp_eps = DifferentialPrivacy(epsilon=eps, delta=1e-5)
        
        # Multiple runs for each epsilon
        l_runs = [dp_eps.laplace_mechanism(true_val, sensitivity) for _ in range(100)]
        g_runs = [dp_eps.gaussian_mechanism(true_val, sensitivity) for _ in range(100)]
        
        laplace_results.append(l_runs)
        gaussian_results.append(g_runs)
    
    # Box plot
    axes[2, 0].boxplot(laplace_results, labels=[str(e) for e in epsilons])
    axes[2, 0].axhline(y=true_val, color='red', linestyle='--', label=f'True value: {true_val}')
    axes[2, 0].set_xlabel('Privacy Parameter (ε)')
    axes[2, 0].set_ylabel('Privatized Value')
    axes[2, 0].set_title('Laplace Mechanism - Value Distribution')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    axes[2, 1].boxplot(gaussian_results, labels=[str(e) for e in epsilons])
    axes[2, 1].axhline(y=true_val, color='red', linestyle='--', label=f'True value: {true_val}')
    axes[2, 1].set_xlabel('Privacy Parameter (ε)')
    axes[2, 1].set_ylabel('Privatized Value')
    axes[2, 1].set_title('Gaussian Mechanism - Value Distribution')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return fig

def main():
    """Run all demonstrations"""
    print("COMPREHENSIVE DIFFERENTIAL PRIVACY DEMONSTRATION")
    print("Based on Facebook Social Network Dataset")
    print("=" * 80)
    
    # Run all demos
    demo_basic_mechanisms()
    demo_composition()
    demo_sensitivity_analysis()
    demo_utility_analysis()
    demo_exponential_mechanism()
    
    # Create visualizations
    create_comprehensive_visualization()
    
    print("=" * 80)
    print("DEMONSTRATION COMPLETE!")
    print("=" * 80)
    print("\nKey Takeaways:")
    print("1. Lower ε values provide stronger privacy but add more noise")
    print("2. Gaussian mechanism typically has lower variance than Laplace")
    print("3. Sensitivity directly affects the amount of noise added")
    print("4. Advanced composition provides better privacy bounds")
    print("5. Exponential mechanism is useful for selecting from discrete sets")
    print("\nFor Facebook dataset analysis, run: python facebook_privacy_analysis.py")

if __name__ == "__main__":
    main()