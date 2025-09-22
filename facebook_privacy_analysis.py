"""
Facebook Dataset Privacy Analysis
Comprehensive analysis of differential privacy mechanisms on Facebook social network data
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from differential_privacy_model import DifferentialPrivacy, FacebookDataLoader, PrivacyAnalyzer
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FacebookPrivacyAnalysis:
    """
    Comprehensive privacy analysis for Facebook dataset
    """
    
    def __init__(self, data_path, combined_file_path):
        """
        Initialize the analysis
        
        Args:
            data_path (str): Path to Facebook ego networks
            combined_file_path (str): Path to combined network file
        """
        self.data_path = data_path
        self.combined_file_path = combined_file_path
        self.loader = FacebookDataLoader(data_path)
        self.combined_graph = None
        self.ego_networks = {}
        
    def load_data(self):
        """Load all Facebook data"""
        print("Loading Facebook dataset...")
        
        # Load combined network
        try:
            self.combined_graph = self.loader.load_combined_network(self.combined_file_path)
            print(f"Combined network loaded: {self.combined_graph.number_of_nodes()} nodes, "
                  f"{self.combined_graph.number_of_edges()} edges")
        except Exception as e:
            print(f"Error loading combined network: {e}")
            return False
        
        # Load ego networks
        ego_ids = ['0', '107', '1684', '1912', '3437', '348', '3980', '414', '686', '698']
        for ego_id in ego_ids:
            try:
                ego_data = self.loader.load_ego_network(ego_id)
                self.ego_networks[ego_id] = ego_data
                print(f"Ego network {ego_id} loaded: {len(ego_data['edges'])} edges")
            except Exception as e:
                print(f"Error loading ego network {ego_id}: {e}")
        
        return True
    
    def analyze_network_statistics(self):
        """Analyze basic network statistics"""
        if self.combined_graph is None:
            print("No combined graph loaded")
            return None
        
        stats = {
            'nodes': self.combined_graph.number_of_nodes(),
            'edges': self.combined_graph.number_of_edges(),
            'density': nx.density(self.combined_graph),
            'avg_clustering': nx.average_clustering(self.combined_graph),
            'connected_components': nx.number_connected_components(self.combined_graph)
        }
        
        # Degree statistics
        degrees = dict(self.combined_graph.degree())
        stats['avg_degree'] = np.mean(list(degrees.values()))
        stats['max_degree'] = max(degrees.values())
        stats['min_degree'] = min(degrees.values())
        stats['degree_std'] = np.std(list(degrees.values()))
        
        return stats
    
    def apply_differential_privacy_to_statistics(self, epsilon_values=[0.1, 0.5, 1.0, 2.0, 5.0]):
        """
        Apply differential privacy to network statistics
        
        Args:
            epsilon_values (list): List of epsilon values to test
            
        Returns:
            dict: Results for different epsilon values
        """
        true_stats = self.analyze_network_statistics()
        if true_stats is None:
            return None
        
        results = {}
        
        for epsilon in epsilon_values:
            dp = DifferentialPrivacy(epsilon=epsilon, delta=1e-5)
            
            # Apply DP to various statistics
            # Sensitivity for node count = 1 (adding/removing one node)
            # Sensitivity for edge count = max_degree (adding/removing one node)
            # Sensitivity for average degree = 2 * max_degree / n
            
            max_degree = true_stats['max_degree']
            n_nodes = true_stats['nodes']
            
            privatized_stats = {
                'epsilon': epsilon,
                'nodes_laplace': dp.laplace_mechanism(true_stats['nodes'], 1),
                'nodes_gaussian': dp.gaussian_mechanism(true_stats['nodes'], 1),
                'edges_laplace': dp.laplace_mechanism(true_stats['edges'], max_degree),
                'edges_gaussian': dp.gaussian_mechanism(true_stats['edges'], max_degree),
                'avg_degree_laplace': dp.laplace_mechanism(true_stats['avg_degree'], 
                                                         2 * max_degree / n_nodes),
                'avg_degree_gaussian': dp.gaussian_mechanism(true_stats['avg_degree'], 
                                                           2 * max_degree / n_nodes),
            }
            
            results[epsilon] = privatized_stats
        
        return true_stats, results
    
    def visualize_privacy_effects(self, true_stats, privacy_results):
        """
        Visualize the effects of differential privacy on network statistics
        
        Args:
            true_stats (dict): True network statistics
            privacy_results (dict): Privacy results for different epsilon values
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        epsilon_values = list(privacy_results.keys())
        
        # Node count comparison
        laplace_nodes = [privacy_results[eps]['nodes_laplace'] for eps in epsilon_values]
        gaussian_nodes = [privacy_results[eps]['nodes_gaussian'] for eps in epsilon_values]
        
        axes[0, 0].semilogx(epsilon_values, laplace_nodes, 'o-', label='Laplace', linewidth=2)
        axes[0, 0].semilogx(epsilon_values, gaussian_nodes, 's-', label='Gaussian', linewidth=2)
        axes[0, 0].axhline(y=true_stats['nodes'], color='red', linestyle='--', 
                          label=f'True value: {true_stats["nodes"]}')
        axes[0, 0].set_xlabel('Privacy Parameter (ε)')
        axes[0, 0].set_ylabel('Number of Nodes')
        axes[0, 0].set_title('Node Count with Differential Privacy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Edge count comparison
        laplace_edges = [privacy_results[eps]['edges_laplace'] for eps in epsilon_values]
        gaussian_edges = [privacy_results[eps]['edges_gaussian'] for eps in epsilon_values]
        
        axes[0, 1].semilogx(epsilon_values, laplace_edges, 'o-', label='Laplace', linewidth=2)
        axes[0, 1].semilogx(epsilon_values, gaussian_edges, 's-', label='Gaussian', linewidth=2)
        axes[0, 1].axhline(y=true_stats['edges'], color='red', linestyle='--', 
                          label=f'True value: {true_stats["edges"]}')
        axes[0, 1].set_xlabel('Privacy Parameter (ε)')
        axes[0, 1].set_ylabel('Number of Edges')
        axes[0, 1].set_title('Edge Count with Differential Privacy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Average degree comparison
        laplace_avg_deg = [privacy_results[eps]['avg_degree_laplace'] for eps in epsilon_values]
        gaussian_avg_deg = [privacy_results[eps]['avg_degree_gaussian'] for eps in epsilon_values]
        
        axes[0, 2].semilogx(epsilon_values, laplace_avg_deg, 'o-', label='Laplace', linewidth=2)
        axes[0, 2].semilogx(epsilon_values, gaussian_avg_deg, 's-', label='Gaussian', linewidth=2)
        axes[0, 2].axhline(y=true_stats['avg_degree'], color='red', linestyle='--', 
                          label=f'True value: {true_stats["avg_degree"]:.2f}')
        axes[0, 2].set_xlabel('Privacy Parameter (ε)')
        axes[0, 2].set_ylabel('Average Degree')
        axes[0, 2].set_title('Average Degree with Differential Privacy')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # Error analysis
        node_errors_laplace = [abs(val - true_stats['nodes']) for val in laplace_nodes]
        node_errors_gaussian = [abs(val - true_stats['nodes']) for val in gaussian_nodes]
        
        axes[1, 0].loglog(epsilon_values, node_errors_laplace, 'o-', label='Laplace', linewidth=2)
        axes[1, 0].loglog(epsilon_values, node_errors_gaussian, 's-', label='Gaussian', linewidth=2)
        axes[1, 0].set_xlabel('Privacy Parameter (ε)')
        axes[1, 0].set_ylabel('Absolute Error')
        axes[1, 0].set_title('Node Count Error vs Privacy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        edge_errors_laplace = [abs(val - true_stats['edges']) for val in laplace_edges]
        edge_errors_gaussian = [abs(val - true_stats['edges']) for val in gaussian_edges]
        
        axes[1, 1].loglog(epsilon_values, edge_errors_laplace, 'o-', label='Laplace', linewidth=2)
        axes[1, 1].loglog(epsilon_values, edge_errors_gaussian, 's-', label='Gaussian', linewidth=2)
        axes[1, 1].set_xlabel('Privacy Parameter (ε)')
        axes[1, 1].set_ylabel('Absolute Error')
        axes[1, 1].set_title('Edge Count Error vs Privacy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Relative error comparison
        rel_errors_laplace = [abs(val - true_stats['avg_degree']) / true_stats['avg_degree'] 
                             for val in laplace_avg_deg]
        rel_errors_gaussian = [abs(val - true_stats['avg_degree']) / true_stats['avg_degree'] 
                              for val in gaussian_avg_deg]
        
        axes[1, 2].loglog(epsilon_values, rel_errors_laplace, 'o-', label='Laplace', linewidth=2)
        axes[1, 2].loglog(epsilon_values, rel_errors_gaussian, 's-', label='Gaussian', linewidth=2)
        axes[1, 2].set_xlabel('Privacy Parameter (ε)')
        axes[1, 2].set_ylabel('Relative Error')
        axes[1, 2].set_title('Average Degree Relative Error vs Privacy')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def analyze_degree_distribution_privacy(self, epsilon=1.0):
        """
        Analyze the effect of differential privacy on degree distribution
        
        Args:
            epsilon (float): Privacy parameter
        """
        if self.combined_graph is None:
            print("No combined graph loaded")
            return
        
        # Get true degree distribution
        degrees = dict(self.combined_graph.degree())
        degree_values = list(degrees.values())
        degree_counts = pd.Series(degree_values).value_counts().sort_index()
        
        # Apply differential privacy to degree counts
        dp = DifferentialPrivacy(epsilon=epsilon, delta=1e-5)
        
        # Sensitivity for degree histogram is 2 (one node can affect at most 2 bins)
        sensitivity = 2
        
        privatized_counts_laplace = {}
        privatized_counts_gaussian = {}
        
        for degree, count in degree_counts.items():
            privatized_counts_laplace[degree] = max(0, dp.laplace_mechanism(count, sensitivity))
            privatized_counts_gaussian[degree] = max(0, dp.gaussian_mechanism(count, sensitivity))
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Original degree distribution
        axes[0, 0].bar(degree_counts.index, degree_counts.values, alpha=0.7, 
                      label='True Distribution')
        axes[0, 0].set_xlabel('Degree')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('True Degree Distribution')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Laplace mechanism
        laplace_degrees = list(privatized_counts_laplace.keys())
        laplace_counts = list(privatized_counts_laplace.values())
        
        axes[0, 1].bar(laplace_degrees, laplace_counts, alpha=0.7, 
                      label=f'Laplace (ε={epsilon})', color='orange')
        axes[0, 1].set_xlabel('Degree')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Degree Distribution - Laplace Mechanism')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Gaussian mechanism
        gaussian_degrees = list(privatized_counts_gaussian.keys())
        gaussian_counts = list(privatized_counts_gaussian.values())
        
        axes[1, 0].bar(gaussian_degrees, gaussian_counts, alpha=0.7, 
                      label=f'Gaussian (ε={epsilon})', color='green')
        axes[1, 0].set_xlabel('Degree')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Degree Distribution - Gaussian Mechanism')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Comparison
        common_degrees = set(degree_counts.index) & set(laplace_degrees) & set(gaussian_degrees)
        common_degrees = sorted(list(common_degrees))
        
        true_vals = [degree_counts[d] for d in common_degrees]
        laplace_vals = [privatized_counts_laplace[d] for d in common_degrees]
        gaussian_vals = [privatized_counts_gaussian[d] for d in common_degrees]
        
        x = np.arange(len(common_degrees))
        width = 0.25
        
        axes[1, 1].bar(x - width, true_vals, width, label='True', alpha=0.7)
        axes[1, 1].bar(x, laplace_vals, width, label='Laplace', alpha=0.7)
        axes[1, 1].bar(x + width, gaussian_vals, width, label='Gaussian', alpha=0.7)
        
        axes[1, 1].set_xlabel('Degree')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Degree Distribution Comparison')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels([str(d) for d in common_degrees[:len(x)]])
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def generate_privacy_report(self):
        """Generate a comprehensive privacy analysis report"""
        print("=" * 60)
        print("FACEBOOK DATASET DIFFERENTIAL PRIVACY ANALYSIS REPORT")
        print("=" * 60)
        
        # Basic statistics
        true_stats = self.analyze_network_statistics()
        if true_stats:
            print("\nNETWORK STATISTICS:")
            print("-" * 30)
            for key, value in true_stats.items():
                if isinstance(value, float):
                    print(f"{key.replace('_', ' ').title()}: {value:.4f}")
                else:
                    print(f"{key.replace('_', ' ').title()}: {value}")
        
        # Privacy analysis
        print("\nDIFFERENTIAL PRIVACY ANALYSIS:")
        print("-" * 30)
        
        epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0]
        true_stats, privacy_results = self.apply_differential_privacy_to_statistics(epsilon_values)
        
        for epsilon in epsilon_values:
            result = privacy_results[epsilon]
            print(f"\nEpsilon = {epsilon}:")
            print(f"  Nodes - Laplace: {result['nodes_laplace']:.0f}, "
                  f"Gaussian: {result['nodes_gaussian']:.0f}, "
                  f"True: {true_stats['nodes']}")
            print(f"  Edges - Laplace: {result['edges_laplace']:.0f}, "
                  f"Gaussian: {result['edges_gaussian']:.0f}, "
                  f"True: {true_stats['edges']}")
            print(f"  Avg Degree - Laplace: {result['avg_degree_laplace']:.2f}, "
                  f"Gaussian: {result['avg_degree_gaussian']:.2f}, "
                  f"True: {true_stats['avg_degree']:.2f}")
        
        print("\nEGO NETWORKS SUMMARY:")
        print("-" * 30)
        for ego_id, data in self.ego_networks.items():
            print(f"Ego {ego_id}: {len(data['edges'])} edges, "
                  f"{len(data['feature_names'])} features")
        
        return true_stats, privacy_results

def main():
    """Main analysis function"""
    # Set up paths
    base_path = r"c:\Users\gauta\OneDrive\Desktop\Laplace Mechanism in Differential Privacy, Gaussian Mechanism in Differential Privacy"
    facebook_path = os.path.join(base_path, "facebook (3)", "facebook")
    combined_path = os.path.join(base_path, "facebook_combined (3).txt", "facebook_combined.txt")
    
    # Initialize analysis
    analysis = FacebookPrivacyAnalysis(facebook_path, combined_path)
    
    # Load data
    if not analysis.load_data():
        print("Failed to load data. Please check file paths.")
        return
    
    # Generate comprehensive report
    true_stats, privacy_results = analysis.generate_privacy_report()
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    # Privacy effects visualization
    analysis.visualize_privacy_effects(true_stats, privacy_results)
    
    # Degree distribution analysis
    analysis.analyze_degree_distribution_privacy(epsilon=1.0)
    
    # Noise analysis
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)
    analyzer = PrivacyAnalyzer(dp)
    
    # Visualize noise distributions
    analyzer.visualize_noise_comparison(sensitivity=1.0, num_samples=10000)
    
    # Privacy-utility tradeoff
    test_values = [true_stats['nodes'], true_stats['edges'], true_stats['avg_degree']]
    analyzer.visualize_privacy_utility_tradeoff(test_values, sensitivity=1.0)
    
    print("\nAnalysis complete! Check the generated plots for detailed insights.")

if __name__ == "__main__":
    main()