"""
Differential Privacy Implementation with Laplace and Gaussian Mechanisms
Based on the Facebook Social Network Dataset

This implementation provides:
1. Laplace Mechanism for differential privacy
2. Gaussian Mechanism for differential privacy
3. Data loading and preprocessing for Facebook dataset
4. Privacy analysis and visualization tools
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

class DifferentialPrivacy:
    """
    A comprehensive implementation of differential privacy mechanisms
    """
    
    def __init__(self, epsilon=1.0, delta=1e-5):
        """
        Initialize the differential privacy class
        
        Args:
            epsilon (float): Privacy parameter (smaller = more private)
            delta (float): Failure probability for (ε,δ)-differential privacy
        """
        self.epsilon = epsilon
        self.delta = delta
        
    def laplace_mechanism(self, true_value, sensitivity):
        """
        Apply Laplace mechanism for differential privacy
        
        Args:
            true_value (float): The true value to be privatized
            sensitivity (float): Global sensitivity of the query
            
        Returns:
            float: Privatized value with Laplace noise
        """
        scale = sensitivity / self.epsilon
        noise = np.random.laplace(0, scale)
        return true_value + noise
    
    def gaussian_mechanism(self, true_value, sensitivity):
        """
        Apply Gaussian mechanism for differential privacy
        
        Args:
            true_value (float): The true value to be privatized
            sensitivity (float): Global sensitivity of the query
            
        Returns:
            float: Privatized value with Gaussian noise
        """
        # Calculate sigma for (ε,δ)-differential privacy
        sigma = (sensitivity * np.sqrt(2 * np.log(1.25 / self.delta))) / self.epsilon
        noise = np.random.normal(0, sigma)
        return true_value + noise
    
    def exponential_mechanism(self, candidates, utility_function, sensitivity):
        """
        Apply exponential mechanism for differential privacy
        
        Args:
            candidates (list): List of candidate outputs
            utility_function (function): Utility function for each candidate
            sensitivity (float): Sensitivity of the utility function
            
        Returns:
            Selected candidate based on exponential mechanism
        """
        utilities = [utility_function(candidate) for candidate in candidates]
        probabilities = np.exp(self.epsilon * np.array(utilities) / (2 * sensitivity))
        probabilities = probabilities / np.sum(probabilities)
        
        return np.random.choice(candidates, p=probabilities)
    
    def composition_privacy_loss(self, num_queries):
        """
        Calculate privacy loss under basic composition
        
        Args:
            num_queries (int): Number of queries
            
        Returns:
            tuple: (total_epsilon, total_delta)
        """
        total_epsilon = num_queries * self.epsilon
        total_delta = num_queries * self.delta
        return total_epsilon, total_delta
    
    def advanced_composition_privacy_loss(self, num_queries):
        """
        Calculate privacy loss under advanced composition
        
        Args:
            num_queries (int): Number of queries
            
        Returns:
            tuple: (total_epsilon, total_delta)
        """
        if self.delta == 0:
            return num_queries * self.epsilon, 0
        
        total_epsilon = (self.epsilon * np.sqrt(2 * num_queries * np.log(1/self.delta)) + 
                        num_queries * self.epsilon * (np.exp(self.epsilon) - 1))
        total_delta = num_queries * self.delta
        return total_epsilon, total_delta

class FacebookDataLoader:
    """
    Data loader for Facebook social network dataset
    """
    
    def __init__(self, data_path):
        """
        Initialize the data loader
        
        Args:
            data_path (str): Path to the Facebook dataset directory
        """
        self.data_path = data_path
        self.combined_edges = None
        self.ego_networks = {}
        
    def load_combined_network(self, file_path):
        """
        Load the combined Facebook network
        
        Args:
            file_path (str): Path to the combined edges file
            
        Returns:
            networkx.Graph: The combined social network graph
        """
        edges = pd.read_csv(file_path, sep=' ', header=None, names=['source', 'target'])
        self.combined_edges = edges
        
        G = nx.from_pandas_edgelist(edges, source='source', target='target')
        return G
    
    def load_ego_network(self, ego_id):
        """
        Load individual ego network
        
        Args:
            ego_id (str): ID of the ego network
            
        Returns:
            dict: Dictionary containing edges, features, and circles
        """
        base_path = self.data_path
        
        # Load edges
        edges_file = f"{base_path}/{ego_id}.edges"
        try:
            edges = pd.read_csv(edges_file, sep=' ', header=None, names=['source', 'target'])
        except:
            edges = pd.DataFrame(columns=['source', 'target'])
        
        # Load features
        feat_file = f"{base_path}/{ego_id}.feat"
        try:
            features = pd.read_csv(feat_file, sep=' ', header=None)
        except:
            features = pd.DataFrame()
        
        # Load feature names
        featnames_file = f"{base_path}/{ego_id}.featnames"
        try:
            with open(featnames_file, 'r') as f:
                feature_names = [line.strip() for line in f.readlines()]
        except:
            feature_names = []
        
        # Load circles
        circles_file = f"{base_path}/{ego_id}.circles"
        try:
            with open(circles_file, 'r') as f:
                circles = [line.strip().split('\t') for line in f.readlines()]
        except:
            circles = []
        
        ego_data = {
            'edges': edges,
            'features': features,
            'feature_names': feature_names,
            'circles': circles
        }
        
        self.ego_networks[ego_id] = ego_data
        return ego_data

class PrivacyAnalyzer:
    """
    Analyzer for differential privacy mechanisms and their effects
    """
    
    def __init__(self, dp_model):
        """
        Initialize the privacy analyzer
        
        Args:
            dp_model (DifferentialPrivacy): Differential privacy model instance
        """
        self.dp_model = dp_model
        
    def analyze_noise_distribution(self, sensitivity=1.0, num_samples=10000):
        """
        Analyze the noise distribution for both mechanisms
        
        Args:
            sensitivity (float): Sensitivity parameter
            num_samples (int): Number of samples to generate
            
        Returns:
            dict: Analysis results
        """
        # Generate noise samples
        laplace_noise = [self.dp_model.laplace_mechanism(0, sensitivity) 
                        for _ in range(num_samples)]
        gaussian_noise = [self.dp_model.gaussian_mechanism(0, sensitivity) 
                         for _ in range(num_samples)]
        
        results = {
            'laplace': {
                'samples': laplace_noise,
                'mean': np.mean(laplace_noise),
                'std': np.std(laplace_noise),
                'variance': np.var(laplace_noise)
            },
            'gaussian': {
                'samples': gaussian_noise,
                'mean': np.mean(gaussian_noise),
                'std': np.std(gaussian_noise),
                'variance': np.var(gaussian_noise)
            }
        }
        
        return results
    
    def privacy_utility_tradeoff(self, true_values, sensitivity, epsilon_range):
        """
        Analyze privacy-utility tradeoff across different epsilon values
        
        Args:
            true_values (list): List of true values
            sensitivity (float): Sensitivity parameter
            epsilon_range (list): Range of epsilon values to test
            
        Returns:
            dict: Tradeoff analysis results
        """
        results = {'epsilon': [], 'laplace_mse': [], 'gaussian_mse': []}
        
        for eps in epsilon_range:
            # Temporarily change epsilon
            original_eps = self.dp_model.epsilon
            self.dp_model.epsilon = eps
            
            # Calculate MSE for both mechanisms
            laplace_errors = []
            gaussian_errors = []
            
            for true_val in true_values:
                laplace_val = self.dp_model.laplace_mechanism(true_val, sensitivity)
                gaussian_val = self.dp_model.gaussian_mechanism(true_val, sensitivity)
                
                laplace_errors.append((laplace_val - true_val) ** 2)
                gaussian_errors.append((gaussian_val - true_val) ** 2)
            
            results['epsilon'].append(eps)
            results['laplace_mse'].append(np.mean(laplace_errors))
            results['gaussian_mse'].append(np.mean(gaussian_errors))
            
            # Restore original epsilon
            self.dp_model.epsilon = original_eps
        
        return results
    
    def visualize_noise_comparison(self, sensitivity=1.0, num_samples=10000):
        """
        Visualize noise distributions for both mechanisms
        
        Args:
            sensitivity (float): Sensitivity parameter
            num_samples (int): Number of samples for visualization
        """
        analysis = self.analyze_noise_distribution(sensitivity, num_samples)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Histogram comparison
        axes[0, 0].hist(analysis['laplace']['samples'], bins=50, alpha=0.7, 
                       label='Laplace', density=True)
        axes[0, 0].hist(analysis['gaussian']['samples'], bins=50, alpha=0.7, 
                       label='Gaussian', density=True)
        axes[0, 0].set_title('Noise Distribution Comparison')
        axes[0, 0].set_xlabel('Noise Value')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Q-Q plot for Laplace
        stats.probplot(analysis['laplace']['samples'], dist="laplace", 
                      plot=axes[0, 1])
        axes[0, 1].set_title('Laplace Q-Q Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot for Gaussian
        stats.probplot(analysis['gaussian']['samples'], dist="norm", 
                      plot=axes[1, 0])
        axes[1, 0].set_title('Gaussian Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Box plot comparison
        axes[1, 1].boxplot([analysis['laplace']['samples'], 
                           analysis['gaussian']['samples']], 
                          labels=['Laplace', 'Gaussian'])
        axes[1, 1].set_title('Noise Distribution Box Plot')
        axes[1, 1].set_ylabel('Noise Value')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def visualize_privacy_utility_tradeoff(self, true_values, sensitivity=1.0):
        """
        Visualize privacy-utility tradeoff
        
        Args:
            true_values (list): List of true values
            sensitivity (float): Sensitivity parameter
        """
        epsilon_range = np.logspace(-2, 1, 20)  # From 0.01 to 10
        tradeoff = self.privacy_utility_tradeoff(true_values, sensitivity, epsilon_range)
        
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 1, 1)
        plt.loglog(tradeoff['epsilon'], tradeoff['laplace_mse'], 
                  'o-', label='Laplace Mechanism', linewidth=2, markersize=6)
        plt.loglog(tradeoff['epsilon'], tradeoff['gaussian_mse'], 
                  's-', label='Gaussian Mechanism', linewidth=2, markersize=6)
        plt.xlabel('Privacy Parameter (ε)')
        plt.ylabel('Mean Squared Error')
        plt.title('Privacy-Utility Tradeoff')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 1, 2)
        plt.semilogx(tradeoff['epsilon'], 
                    np.array(tradeoff['laplace_mse']) / np.array(tradeoff['gaussian_mse']), 
                    'o-', linewidth=2, markersize=6, color='purple')
        plt.xlabel('Privacy Parameter (ε)')
        plt.ylabel('Laplace MSE / Gaussian MSE')
        plt.title('Relative Performance (Laplace vs Gaussian)')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=1, color='red', linestyle='--', alpha=0.7, label='Equal Performance')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    print("Differential Privacy Model for Facebook Dataset")
    print("=" * 50)
    
    # Example usage
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    analyzer = PrivacyAnalyzer(dp)
    
    # Test with sample data
    true_values = [10, 20, 30, 40, 50]
    sensitivity = 1.0
    
    print(f"Original values: {true_values}")
    print(f"Privacy parameters: ε={dp.epsilon}, δ={dp.delta}")
    print()
    
    # Apply mechanisms
    laplace_results = [dp.laplace_mechanism(val, sensitivity) for val in true_values]
    gaussian_results = [dp.gaussian_mechanism(val, sensitivity) for val in true_values]
    
    print("Privatized results:")
    print(f"Laplace mechanism: {[round(x, 2) for x in laplace_results]}")
    print(f"Gaussian mechanism: {[round(x, 2) for x in gaussian_results]}")