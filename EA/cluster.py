import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import random

# Load and preprocess data
data = pd.read_csv(r"D:\projects\EA\Mall_Customers.csv")
X = data[['Annual Income (k$)', 'Spending Score (1-100)']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fixed seeds for reproducibility
SEEDS = [42, 123, 256, 389, 512, 645, 778, 891, 934, 1045,
         1156, 1267, 1378, 1489, 1590, 1601, 1712, 1823, 1934, 2045,
         2156, 2267, 2378, 2489, 2590, 2601, 2712, 2823, 2934, 3045]

# Parameter ranges for tuning
PARAMETER_RANGES = {
    'n_clusters': [3, 4, 5, 6, 7],
    'n_ants': [5, 10, 15, 20],
    'alpha': [0.5, 1.0, 1.5, 2.0],
    'beta': [1.0, 2.0, 3.0, 4.0],
    'decay': [0.05, 0.1, 0.2, 0.3],
    'q0': [0.7, 0.8, 0.9, 0.95]
}

# Results tracking for experiment reporting
experiment_results = {}

class ACOClustering:
    def __init__(self, n_clusters=5, n_ants=10, max_iter=100, decay=0.1, alpha=1, beta=2):
        self.n_clusters = n_clusters
        self.n_ants = n_ants
        self.max_iter = max_iter
        self.decay = decay
        self.alpha = alpha
        self.beta = beta
        self.cluster_centers_ = None  # Standardized attribute name
        self.diversity_factor = 0.2  # Controls diversity preservation
        
    def fit(self, X):
        n_samples = X.shape[0]
        self.cluster_centers_ = X[np.random.choice(n_samples, self.n_clusters, replace=False)]
        pheromone = np.ones((n_samples, self.n_clusters))
        
        for _ in range(self.max_iter):
            for ant in range(self.n_ants):
                clusters = []
                for i in range(n_samples):
                    distances = np.linalg.norm(X[i] - self.cluster_centers_, axis=1)
                    heuristic = 1 / (distances + 1e-6)
                    
                    # Diversity preservation - add random noise to probabilities
                    diversity_noise = np.random.rand(self.n_clusters) * self.diversity_factor
                    probabilities = (pheromone[i] ** self.alpha) * (heuristic ** self.beta) + diversity_noise
                    probabilities /= probabilities.sum()
                    clusters.append(np.random.choice(self.n_clusters, p=probabilities))
                
                clusters = np.array(clusters)
                for k in range(self.n_clusters):
                    if np.sum(clusters == k) > 0:
                        self.cluster_centers_[k] = X[clusters == k].mean(axis=0)
                
                pheromone = (1 - self.decay) * pheromone
                pheromone[np.arange(n_samples), clusters] += 1
    
    def diversity_score(self, X, labels):
        """Calculate diversity as average distance between cluster centers"""
        if len(self.cluster_centers_) <= 1:
            return 0
        
        distances = []
        for i in range(len(self.cluster_centers_)):
            for j in range(i+1, len(self.cluster_centers_)):
                distances.append(np.linalg.norm(self.cluster_centers_[i] - self.cluster_centers_[j]))
        
        return np.mean(distances) if distances else 0

    def predict(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.cluster_centers_, axis=2)
        return np.argmin(distances, axis=1)

class ACOKMeansHybrid(ACOClustering):
    def fit(self, X):
        super().fit(X)
        # Refine with K-means
        kmeans = KMeans(n_clusters=self.n_clusters, init=self.cluster_centers_, n_init=1)
        kmeans.fit(X)
        self.cluster_centers_ = kmeans.cluster_centers_

class ACSClustering(ACOClustering):
    def __init__(self, q0=0.9, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q0 = q0  # Exploitation probability
        
    def fit(self, X):
        n_samples = X.shape[0]
        self.cluster_centers_ = X[np.random.choice(n_samples, self.n_clusters, replace=False)]
        pheromone = np.ones((n_samples, self.n_clusters))
        best_clusters = None
        
        for _ in range(self.max_iter):
            for ant in range(self.n_ants):
                clusters = []
                for i in range(n_samples):
                    distances = np.linalg.norm(X[i] - self.cluster_centers_, axis=1)
                    heuristic = 1 / (distances + 1e-6)
                    probabilities = (pheromone[i] ** self.alpha) * (heuristic ** self.beta)
                    
                    if np.random.rand() < self.q0:
                        cluster = np.argmax(probabilities)
                    else:
                        probabilities /= probabilities.sum()
                        cluster = np.random.choice(self.n_clusters, p=probabilities)
                    
                    clusters.append(cluster)
                
                # Update global best
                current_wcss = np.sum(np.linalg.norm(X - self.cluster_centers_[clusters], axis=1)**2)
                if not hasattr(self, 'best_wcss') or current_wcss < self.best_wcss:
                    self.best_wcss = current_wcss
                    best_clusters = np.array(clusters)
            
            # Update pheromones based on best solution
            pheromone = (1 - self.decay) * pheromone
            pheromone[np.arange(n_samples), best_clusters] += 1

class PSOClustering:
    def __init__(self, n_clusters=5, n_particles=20, max_iter=100, w=0.72, c1=1.49, c2=1.49):
        self.n_clusters = n_clusters
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive weight
        self.c2 = c2  # Social weight
        self.cluster_centers_ = None
        
    def fit(self, X):
        n_features = X.shape[1]
        
        # Initialize particles (each particle represents all cluster centers)
        particles = []
        velocities = []
        personal_best_positions = []
        personal_best_scores = []
        
        # Initialize with samples from the dataset
        for i in range(self.n_particles):
            # Each particle contains all cluster centers concatenated
            particle_centers = X[np.random.choice(X.shape[0], self.n_clusters, replace=False)]
            particles.append(particle_centers.flatten())
            velocities.append(np.random.uniform(-0.1, 0.1, size=self.n_clusters * n_features))
            personal_best_positions.append(particles[i].copy())
            personal_best_scores.append(float('inf'))
        
        global_best_position = None
        global_best_score = float('inf')
        
        for _ in range(self.max_iter):
            for i in range(self.n_particles):
                # Reshape to get cluster centers
                centers = particles[i].reshape(self.n_clusters, n_features)
                
                # Assign points to nearest centers
                distances = np.linalg.norm(X[:, np.newaxis, :] - centers, axis=2)
                labels = np.argmin(distances, axis=1)
                
                # Calculate WCSS
                wcss = 0
                for k in range(self.n_clusters):
                    if np.sum(labels == k) > 0:
                        wcss += np.sum(np.linalg.norm(X[labels == k] - centers[k], axis=1)**2)
                
                # Update personal best
                if wcss < personal_best_scores[i]:
                    personal_best_scores[i] = wcss
                    personal_best_positions[i] = particles[i].copy()
                
                # Update global best
                if wcss < global_best_score:
                    global_best_score = wcss
                    global_best_position = particles[i].copy()
            
            # Update velocities and positions
            for i in range(self.n_particles):
                r1, r2 = np.random.rand(2)
                
                # Update velocity
                cognitive_component = self.c1 * r1 * (personal_best_positions[i] - particles[i])
                social_component = self.c2 * r2 * (global_best_position - particles[i])
                velocities[i] = self.w * velocities[i] + cognitive_component + social_component
                
                # Update position
                particles[i] = particles[i] + velocities[i]
        
        # Set the final cluster centers
        self.cluster_centers_ = global_best_position.reshape(self.n_clusters, n_features)
    
    def predict(self, X):
        distances = np.linalg.norm(X[:, np.newaxis, :] - self.cluster_centers_, axis=2)
        return np.argmin(distances, axis=1)
    
    def diversity_score(self, X, labels):
        """Calculate diversity as average distance between cluster centers"""
        if len(self.cluster_centers_) <= 1:
            return 0
        
        distances = []
        for i in range(len(self.cluster_centers_)):
            for j in range(i+1, len(self.cluster_centers_)):
                distances.append(np.linalg.norm(self.cluster_centers_[i] - self.cluster_centers_[j]))
        
        return np.mean(distances) if distances else 0

class ArtificialBeeColonyClustering:
    def __init__(self, n_clusters=5, n_bees=50, max_iter=100, limit=20):
        self.n_clusters = n_clusters
        self.n_bees = n_bees
        self.max_iter = max_iter
        self.limit = limit  # Limit of trials before abandoning a food source
        self.cluster_centers_ = None
        
    def fit(self, X):
        n_features = X.shape[1]
        
        # Initialize food sources (each food source represents all cluster centers)
        food_sources = []
        fitness_values = []
        trial_counters = []
        
        # Initialize with samples from the dataset
        for i in range(self.n_bees // 2):  # Half of bees are employed bees
            # Each food source contains all cluster centers concatenated
            food_source_centers = X[np.random.choice(X.shape[0], self.n_clusters, replace=False)]
            food_sources.append(food_source_centers.flatten())
            trial_counters.append(0)
        
        # Calculate initial fitness for each food source
        for i in range(len(food_sources)):
            centers = food_sources[i].reshape(self.n_clusters, n_features)
            fitness = self._calculate_fitness(X, centers)
            fitness_values.append(fitness)
        
        # Main ABC loop
        for iteration in range(self.max_iter):
            # Employed Bees Phase
            for i in range(len(food_sources)):
                # Generate a new solution
                new_solution = self._generate_new_solution(food_sources, i, X)
                centers = new_solution.reshape(self.n_clusters, n_features)
                
                # Calculate fitness of new solution
                new_fitness = self._calculate_fitness(X, centers)
                
                # Apply greedy selection
                if new_fitness > fitness_values[i]:
                    food_sources[i] = new_solution
                    fitness_values[i] = new_fitness
                    trial_counters[i] = 0
                else:
                    trial_counters[i] += 1
            
            # Onlooker Bees Phase
            total_fitness = sum(fitness_values)
            probabilities = [fitness / total_fitness for fitness in fitness_values]
            
            for _ in range(len(food_sources)):
                # Select a food source based on its probability
                selected_idx = self._roulette_wheel_selection(probabilities)
                
                # Generate a new solution
                new_solution = self._generate_new_solution(food_sources, selected_idx, X)
                centers = new_solution.reshape(self.n_clusters, n_features)
                
                # Calculate fitness of new solution
                new_fitness = self._calculate_fitness(X, centers)
                
                # Apply greedy selection
                if new_fitness > fitness_values[selected_idx]:
                    food_sources[selected_idx] = new_solution
                    fitness_values[selected_idx] = new_fitness
                    trial_counters[selected_idx] = 0
                else:
                    trial_counters[selected_idx] += 1
            
            # Scout Bees Phase
            for i in range(len(food_sources)):
                if trial_counters[i] > self.limit:
                    # Abandon the food source and generate a new one
                    new_centers = X[np.random.choice(X.shape[0], self.n_clusters, replace=False)]
                    food_sources[i] = new_centers.flatten()
                    fitness_values[i] = self._calculate_fitness(X, new_centers)
                    trial_counters[i] = 0
        
        # Set the best solution as the final cluster centers
        best_idx = np.argmax(fitness_values)
        self.cluster_centers_ = food_sources[best_idx].reshape(self.n_clusters, n_features)
    
    def _calculate_fitness(self, X, centers):
        # Assign points to nearest centers
        distances = np.linalg.norm(X[:, np.newaxis, :] - centers, axis=2)
        labels = np.argmin(distances, axis=1)
        
        # Calculate WCSS (lower is better)
        wcss = 0
        for k in range(self.n_clusters):
            if np.sum(labels == k) > 0:
                wcss += np.sum(np.linalg.norm(X[labels == k] - centers[k], axis=1)**2)
        
        # Convert to fitness (higher is better)
        return 1.0 / (wcss + 1e-10)
    
    def _generate_new_solution(self, food_sources, current_idx, X):
        # Select a random food source different from current
        other_idx = current_idx
        while other_idx == current_idx:
            other_idx = np.random.randint(0, len(food_sources))
        
        # Create new solution
        current_solution = food_sources[current_idx].copy()
        other_solution = food_sources[other_idx]
        
        # Select a random dimension to modify
        dim = np.random.randint(0, len(current_solution))
        
        # Generate a random factor
        phi = np.random.uniform(-1, 1)
        
        # Update the dimension
        current_solution[dim] += phi * (current_solution[dim] - other_solution[dim])
        
        # If diversity is too low, reinforce with a random data point
        if np.random.random() < 0.1:  # 10% chance for diversity enhancement
            n_features = X.shape[1]
            random_cluster = np.random.randint(0, self.n_clusters)
            random_point = X[np.random.randint(0, X.shape[0])]
            
            solution_reshaped = current_solution.reshape(self.n_clusters, n_features)
            solution_reshaped[random_cluster] = random_point
            current_solution = solution_reshaped.flatten()
        
        return current_solution
    
    def _roulette_wheel_selection(self, probabilities):
        cumulative_sum = np.cumsum(probabilities)
        r = np.random.random()
        for i, cum_prob in enumerate(cumulative_sum):
            if r <= cum_prob:
                return i
        return len(probabilities) - 1
    
    def predict(self, X):
        distances = np.linalg.norm(X[:, np.newaxis, :] - self.cluster_centers_, axis=2)
        return np.argmin(distances, axis=1)
    
    def diversity_score(self, X, labels):
        """Calculate diversity as average distance between cluster centers"""
        if len(self.cluster_centers_) <= 1:
            return 0
        
        distances = []
        for i in range(len(self.cluster_centers_)):
            for j in range(i+1, len(self.cluster_centers_)):
                distances.append(np.linalg.norm(self.cluster_centers_[i] - self.cluster_centers_[j]))
        
        return np.mean(distances) if distances else 0

class ClusteringGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Customer Segmentation Analyzer")
        
        # Create notebook with tabs
        self.notebook = ttk.Notebook(master)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Main tab
        self.main_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.main_frame, text='Clustering')
        
        # Parameter tuning tab
        self.param_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.param_frame, text='Parameter Tuning')
        
        # Experiment tab
        self.exp_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.exp_frame, text='Experiments')
        
        # Setup main tab
        self.setup_main_tab()
        
        # Setup parameter tuning tab
        self.setup_param_tab()
        
        # Setup experiment tab
        self.setup_exp_tab()
    
    def setup_main_tab(self):
        # Algorithm selection
        self.algorithm_var = tk.StringVar()
        algo_label = ttk.Label(self.main_frame, text="Select Algorithm:")
        algo_label.grid(row=0, column=0, padx=5, pady=5, sticky='w')
        
        self.algo_selector = ttk.Combobox(self.main_frame, textvariable=self.algorithm_var,
                                         values=["K-Means", "Basic ACO", "ACO-KMeans Hybrid", "ACS", "PSO", "ABC"])
        self.algo_selector.grid(row=0, column=1, padx=5, pady=5)
        self.algo_selector.current(0)
        
        # Number of clusters
        self.n_clusters_var = tk.IntVar(value=5)
        clusters_label = ttk.Label(self.main_frame, text="Number of Clusters:")
        clusters_label.grid(row=1, column=0, padx=5, pady=5, sticky='w')
        
        clusters_entry = ttk.Entry(self.main_frame, textvariable=self.n_clusters_var, width=5)
        clusters_entry.grid(row=1, column=1, padx=5, pady=5, sticky='w')
        
        # Run button
        self.run_button = ttk.Button(self.main_frame, text="Run Algorithm", command=self.run_algorithm)
        self.run_button.grid(row=2, column=0, columnspan=2, padx=10, pady=10)
        
        # Visualization canvas
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().grid(row=3, column=0, columnspan=2, padx=10, pady=10)
        
        # Results display
        self.results_text = tk.Text(self.main_frame, height=10, width=50)
        self.results_text.grid(row=4, column=0, columnspan=2, padx=10, pady=10)
    
    def setup_param_tab(self):
        # Algorithm selection for parameter tuning
        self.param_algorithm_var = tk.StringVar()
        algo_label = ttk.Label(self.param_frame, text="Select Algorithm:")
        algo_label.grid(row=0, column=0, padx=5, pady=5, sticky='w')
        
        self.param_algo_selector = ttk.Combobox(self.param_frame, textvariable=self.param_algorithm_var,
                                               values=["K-Means", "Basic ACO", "ACO-KMeans Hybrid", "ACS", "PSO", "ABC"])
        self.param_algo_selector.grid(row=0, column=1, padx=5, pady=5)
        self.param_algo_selector.current(0)
        
        # Parameter to tune
        self.param_to_tune_var = tk.StringVar()
        param_label = ttk.Label(self.param_frame, text="Parameter to Tune:")
        param_label.grid(row=1, column=0, padx=5, pady=5, sticky='w')
        
        self.param_selector = ttk.Combobox(self.param_frame, textvariable=self.param_to_tune_var)
        self.param_selector.grid(row=1, column=1, padx=5, pady=5)
        
        # Update parameter options when algorithm changes
        self.param_algo_selector.bind("<<ComboboxSelected>>", self.update_param_options)
        
        # Run parameter tuning button
        self.run_param_button = ttk.Button(self.param_frame, text="Run Parameter Tuning", 
                                         command=self.run_parameter_tuning)
        self.run_param_button.grid(row=2, column=0, columnspan=2, padx=10, pady=10)
        
        # Parameter tuning results
        self.param_fig, self.param_ax = plt.subplots(figsize=(6, 4))
        self.param_canvas = FigureCanvasTkAgg(self.param_fig, master=self.param_frame)
        self.param_canvas.get_tk_widget().grid(row=3, column=0, columnspan=2, padx=10, pady=10)
        
        # Results display
        self.param_results_text = tk.Text(self.param_frame, height=10, width=50)
        self.param_results_text.grid(row=4, column=0, columnspan=2, padx=10, pady=10)
        
        # Initialize parameter options
        self.update_param_options()
    
    def setup_exp_tab(self):
        # Experiment setup
        exp_desc = ttk.Label(self.exp_frame, text="Run multiple experiments with different algorithms and seeds")
        exp_desc.grid(row=0, column=0, columnspan=2, padx=5, pady=5)
        
        # Number of runs
        self.n_runs_var = tk.IntVar(value=5)
        runs_label = ttk.Label(self.exp_frame, text="Number of Runs:")
        runs_label.grid(row=1, column=0, padx=5, pady=5, sticky='w')
        
        runs_entry = ttk.Entry(self.exp_frame, textvariable=self.n_runs_var, width=5)
        runs_entry.grid(row=1, column=1, padx=5, pady=5, sticky='w')
        
        # Run experiments button
        self.run_exp_button = ttk.Button(self.exp_frame, text="Run All Experiments", 
                                       command=self.run_experiments)
        self.run_exp_button.grid(row=2, column=0, columnspan=2, padx=10, pady=10)
        
        # Experiment results
        self.exp_results_text = tk.Text(self.exp_frame, height=15, width=60)
        self.exp_results_text.grid(row=3, column=0, columnspan=2, padx=10, pady=10)
    
    def update_param_options(self, event=None):
        algorithm = self.param_algorithm_var.get()
        
        # Define parameters for each algorithm
        if algorithm == "K-Means":
            param_options = ["n_clusters"]
        elif algorithm in ["Basic ACO", "ACO-KMeans Hybrid"]:
            param_options = ["n_clusters", "n_ants", "decay", "alpha", "beta"]
        elif algorithm == "ACS":
            param_options = ["n_clusters", "n_ants", "decay", "alpha", "beta", "q0"]
        elif algorithm == "PSO":
            param_options = ["n_clusters", "n_particles", "w", "c1", "c2"]
        elif algorithm == "ABC":
            param_options = ["n_clusters", "n_bees", "limit"]
        else:
            param_options = []
        
        self.param_selector['values'] = param_options
        if param_options:
            self.param_selector.current(0)
    
    def get_model(self, algorithm, n_clusters=5, **kwargs):
        if algorithm == "K-Means":
            return KMeans(n_clusters=n_clusters, **kwargs)
        elif algorithm == "Basic ACO":
            return ACOClustering(n_clusters=n_clusters, **kwargs)
        elif algorithm == "ACO-KMeans Hybrid":
            return ACOKMeansHybrid(n_clusters=n_clusters, **kwargs)
        elif algorithm == "ACS":
            return ACSClustering(n_clusters=n_clusters, **kwargs)
        elif algorithm == "PSO":
            return PSOClustering(n_clusters=n_clusters, **kwargs)
        elif algorithm == "ABC":
            return ArtificialBeeColonyClustering(n_clusters=n_clusters, **kwargs)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def evaluate_model(self, model, X, seed=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Fit the model
        model.fit(X_scaled)
        labels = model.predict(X_scaled)
        
        # Calculate metrics
        distances = np.linalg.norm(X_scaled - model.cluster_centers_[labels], axis=1)
        wcss = np.sum(distances ** 2)
        
        # Silhouette score
        try:
            silhouette = silhouette_score(X_scaled, labels)
        except:
            silhouette = 0
        
        # If the model has a diversity score method, use it
        diversity = 0
        if hasattr(model, 'diversity_score'):
            diversity = model.diversity_score(X_scaled, labels)
        
        return {
            'labels': labels,
            'wcss': wcss,
            'silhouette': silhouette,
            'diversity': diversity,
            'centers': model.cluster_centers_
        }
    
    def run_algorithm(self):
        algorithm = self.algorithm_var.get()
        n_clusters = self.n_clusters_var.get()
        
        # Create and evaluate model
        model = self.get_model(algorithm, n_clusters=n_clusters)
        results = self.evaluate_model(model, X_scaled)
        
        # Update visualization
        self.ax.clear()
        self.ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=results['labels'], cmap='viridis', alpha=0.6)
        self.ax.scatter(results['centers'][:, 0], results['centers'][:, 1], 
                       s=200, c='red', marker='X')
        self.ax.set_title(f"{algorithm} Clustering")
        self.canvas.draw()
        
        # Update results
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, 
                               f"Algorithm: {algorithm}\n"
                               f"WCSS: {results['wcss']:.2f}\n"
                               f"Silhouette Score: {results['silhouette']:.2f}\n"
                               f"Diversity Score: {results['diversity']:.2f}\n\n"
                               "Cluster Centers:\n" + 
                               "\n".join([f"Cluster {i+1}: {c}" 
                                        for i, c in enumerate(results['centers'])]))
    
    def run_parameter_tuning(self):
        algorithm = self.param_algorithm_var.get()
        param_name = self.param_to_tune_var.get()
        
        if not param_name:
            return
        
        # Get parameter range
        param_values = PARAMETER_RANGES.get(param_name, [])
        
        if not param_values:
            return
        
        # Run with different parameter values
        wcss_values = []
        silhouette_values = []
        diversity_values = []
        
        for value in param_values:
            # Create model with this parameter value
            kwargs = {param_name: value}
            model = self.get_model(algorithm, **kwargs)
            
            # Evaluate model
            results = self.evaluate_model(model, X_scaled, seed=SEEDS[0])
            
            wcss_values.append(results['wcss'])
            silhouette_values.append(results['silhouette'])
            diversity_values.append(results['diversity'])
        
        # Store results
        if algorithm not in experiment_results:
            experiment_results[algorithm] = {}
        
        experiment_results[algorithm][param_name] = {
            'param_values': param_values,
            'wcss': wcss_values,
            'silhouette': silhouette_values,
            'diversity': diversity_values
        }
        
        # Plot results
        self.param_ax.clear()
        
        # First y-axis for WCSS
        self.param_ax.plot(param_values, wcss_values, 'b-', marker='o', label='WCSS')
        self.param_ax.set_xlabel(param_name)
        self.param_ax.set_ylabel('WCSS', color='b')
        self.param_ax.tick_params(axis='y', labelcolor='b')
        
        # Second y-axis for Silhouette score
        ax2 = self.param_ax.twinx()
        ax2.plot(param_values, silhouette_values, 'r-', marker='s', label='Silhouette')
        ax2.set_ylabel('Silhouette', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        
        self.param_ax.set_title(f"Parameter Tuning: {algorithm} - {param_name}")
        
        # Add legend
        lines1, labels1 = self.param_ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        self.param_ax.legend(lines1 + lines2, labels1 + labels2, loc='best')
        
        self.param_canvas.draw()
        
        # Update results text
        self.param_results_text.delete(1.0, tk.END)
        self.param_results_text.insert(tk.END, f"Parameter Tuning Results for {algorithm} - {param_name}:\n\n")
        
        for i, value in enumerate(param_values):
            self.param_results_text.insert(tk.END, 
                                         f"{param_name} = {value}:\n"
                                         f"  WCSS: {wcss_values[i]:.2f}\n"
                                         f"  Silhouette: {silhouette_values[i]:.2f}\n"
                                         f"  Diversity: {diversity_values[i]:.2f}\n\n")
    
    def run_experiments(self):
        n_runs = self.n_runs_var.get()
        algorithms = ["K-Means", "Basic ACO", "ACO-KMeans Hybrid", "ACS", "PSO", "ABC"]
        
        if n_runs > len(SEEDS):
            n_runs = len(SEEDS)
        
        # Clear results
        self.exp_results_text.delete(1.0, tk.END)
        self.exp_results_text.insert(tk.END, f"Running {n_runs} experiments for each algorithm...\n\n")
        self.exp_results_text.update()
        
        # Results storage
        all_results = {alg: {'wcss': [], 'silhouette': [], 'diversity': []} for alg in algorithms}
        
        # Run experiments
        for algorithm in algorithms:
            self.exp_results_text.insert(tk.END, f"Testing {algorithm}...\n")
            self.exp_results_text.update()
            
            for i in range(n_runs):
                seed = SEEDS[i]
                model = self.get_model(algorithm)
                results = self.evaluate_model(model, X_scaled, seed=seed)
                
                all_results[algorithm]['wcss'].append(results['wcss'])
                all_results[algorithm]['silhouette'].append(results['silhouette'])
                all_results[algorithm]['diversity'].append(results['diversity'])
        
        # Calculate averages and standard deviations
        summary = {}
        for algorithm in algorithms:
            wcss_values = all_results[algorithm]['wcss']
            silhouette_values = all_results[algorithm]['silhouette']
            diversity_values = all_results[algorithm]['diversity']
            
            summary[algorithm] = {
                'wcss_mean': np.mean(wcss_values),
                'wcss_std': np.std(wcss_values),
                'silhouette_mean': np.mean(silhouette_values),
                'silhouette_std': np.std(silhouette_values),
                'diversity_mean': np.mean(diversity_values),
                'diversity_std': np.std(diversity_values)
            }
        
        # Store in experiment results
        experiment_results['multi_run'] = summary
        
        # Display summary
        self.exp_results_text.insert(tk.END, "\nExperiment Results Summary:\n\n")
        
        # Table header
        header = f"{'Algorithm':<15} | {'WCSS':^15} | {'Silhouette':^15} | {'Diversity':^15}\n"
        separator = "-" * 70 + "\n"
        self.exp_results_text.insert(tk.END, header)
        self.exp_results_text.insert(tk.END, separator)
        
        # Table rows
        for algorithm in algorithms:
            row = (f"{algorithm:<15} | "
                   f"{summary[algorithm]['wcss_mean']:.2f} ± {summary[algorithm]['wcss_std']:.2f} | "
                   f"{summary[algorithm]['silhouette_mean']:.2f} ± {summary[algorithm]['silhouette_std']:.2f} | "
                   f"{summary[algorithm]['diversity_mean']:.2f} ± {summary[algorithm]['diversity_std']:.2f}\n")
            self.exp_results_text.insert(tk.END, row)
        
        self.exp_results_text.insert(tk.END, "\nExperiment completed with seeds: " + 
                                    ", ".join(str(SEEDS[i]) for i in range(n_runs)))

if __name__ == "__main__":
    root = tk.Tk()
    gui = ClusteringGUI(root)
    root.mainloop()