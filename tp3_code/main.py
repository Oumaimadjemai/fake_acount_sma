# main_btoa_final.py - Basketball Team Optimization Algorithm (BTOA) Implementation
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import json
import math
import warnings

# Désactiver TOUS les warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# ==================== IMPORT ====================
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, log_loss, confusion_matrix)

# ==================== CONFIGURATION ====================
BASE_PATH = "../real_vs_fake/real-vs-fake/"
RESULTS_DIR = "../results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)

# ==================== 1. BASKETBALL TEAM OPTIMIZATION ALGORITHM (BTOA) ====================
print("="*80)
print("BASKETBALL TEAM OPTIMIZATION ALGORITHM (BTOA)")
print("Inspired by: High-intensity Training, Fast Break Strategy, Dynamic Positioning")
print("="*80)

class BTOA_Optimizer:
    """Basketball Team Optimization Algorithm as described in the paper"""
    
    def __init__(self, n_players=6, n_iterations=12, kappa=5, lambda_val=1):
        self.n_players = n_players  # Team size
        self.n_iterations = n_iterations  # MaxGen
        self.kappa = kappa  # κ hyperparameter
        self.lambda_val = lambda_val  # λ hyperparameter
        self.strongnum = int(0.125 * n_players)  # Top players for high-intensity training
        self.best_player = None
        self.best_score = 0
        self.history = []
        
    def create_players(self, model_type):
        """Create initial players (solutions) with random parameters"""
        basketball_players = [
            "Michael Jordan", "LeBron James", "Kobe Bryant", 
            "Stephen Curry", "Kevin Durant", "Giannis Antetokounmpo"
        ]
        
        players = []
        for i in range(self.n_players):
            player = {
                'id': i+1,
                'name': basketball_players[i] if i < len(basketball_players) else f'Player_{i+1}',
                'fitness': 0,
                'rank': i,
                'variable_attributes': None
            }
            
            # Initialize parameters based on model type
            if model_type == 'RandomForest':
                player['n_estimators'] = random.randint(50, 200)
                player['max_depth'] = random.randint(3, 20)
                player['min_samples_split'] = random.randint(2, 10)
                
            elif model_type == 'SVM':
                player['C'] = 10 ** random.uniform(-2, 2)  # 0.01 to 100
                player['gamma'] = 10 ** random.uniform(-4, 1)  # 0.0001 to 10
                player['kernel'] = random.choice(['rbf', 'poly', 'sigmoid'])
                
            elif model_type == 'XGBoost':
                player['n_estimators'] = random.randint(50, 200)
                player['max_depth'] = random.randint(3, 10)
                player['learning_rate'] = 10 ** random.uniform(-3, 0)  # 0.001 to 1
                player['subsample'] = random.uniform(0.5, 1.0)
                
            elif model_type == 'MLP':
                player['hidden_layer_sizes'] = random.choice([(50,), (100,), (50, 50), (100, 50)])
                player['alpha'] = 10 ** random.uniform(-5, -1)  # 0.00001 to 0.1
                player['learning_rate_init'] = 10 ** random.uniform(-4, -1)  # 0.0001 to 0.1
                
            else:  # LogisticRegression
                player['C'] = 10 ** random.uniform(-2, 2)  # 0.01 to 100
                player['penalty'] = random.choice(['l1', 'l2', 'elasticnet'])
                player['solver'] = random.choice(['liblinear', 'saga'])
            
            # Create variable attributes binary mask (for High-intensity training)
            D = len([k for k in player.keys() if k not in ['id', 'name', 'fitness', 'rank', 'variable_attributes']])
            alpha_i = int(D/2 + ((i)/(self.n_players-1)) * (D/2)) if self.n_players > 1 else D
            player['variable_attributes'] = self.create_binary_vector(D, alpha_i)
            
            players.append(player)
        
        return players
    
    def create_binary_vector(self, D, alpha_i):
        """Create binary mask with exactly alpha_i ones (VariableAttributes)"""
        vec = [0] * D
        ones_indices = random.sample(range(D), min(alpha_i, D))
        for idx in ones_indices:
            vec[idx] = 1
        return vec
    
    def fatigue_factor(self, t):
        """Fatigue factor γ(t) decreases peer influence over time"""
        return 0.1 + 0.8 * math.sqrt(1 - (t / self.n_iterations))
    
    def interference_resilience(self, i):
        """Interference resilience β_i - higher rank = poorer resilience"""
        return i / self.strongnum if self.strongnum > 0 else 1
    
    def adaptivity_factor(self, i):
        """Adaptivity factor η to choose between strategies"""
        return self.kappa * math.exp(-self.lambda_val * (i/self.n_players)) * math.log(1/random.random())
    
    def high_intensity_training(self, player, players_sorted, X_best, iteration):
        """High-intensity training strategy"""
        # Select random players P_j and P_g
        j_idx = random.randint(0, len(players_sorted)-1)
        g_idx = random.randint(0, len(players_sorted)-1)
        while j_idx == g_idx or j_idx == player['rank'] or g_idx == player['rank']:
            j_idx = random.randint(0, len(players_sorted)-1)
            g_idx = random.randint(0, len(players_sorted)-1)
        
        P_j = players_sorted[j_idx]
        P_g = players_sorted[g_idx]
        
        # Get parameters that can be adjusted (based on variable_attributes)
        param_keys = [k for k in player.keys() if k not in ['id', 'name', 'fitness', 'rank', 'variable_attributes']]
        
        # Create new player by learning from best and others
        new_player = player.copy()
        
        for param_idx, param_name in enumerate(param_keys):
            if player['variable_attributes'][param_idx % len(player['variable_attributes'])] == 1:
                if param_name in X_best and param_name in P_j and param_name in P_g:
                    # Get parameter values
                    val_best = X_best[param_name]
                    val_j = P_j[param_name]
                    val_g = P_g[param_name]
                    val_current = player[param_name]
                    
                    # Apply learning equation from paper
                    gamma_t = self.fatigue_factor(iteration)
                    beta_i = self.interference_resilience(player['rank'])
                    
                    if isinstance(val_current, (int, float)):
                        # Numeric parameter update
                        change = gamma_t * (val_j - val_current) + beta_i * (val_g - val_current)
                        
                        if isinstance(val_current, int):
                            new_val = int(val_best + change)
                            # Ensure bounds
                            if param_name == 'n_estimators':
                                new_val = max(10, min(500, new_val))
                            elif param_name == 'max_depth':
                                new_val = max(1, min(50, new_val))
                        else:
                            new_val = val_best + change
                            
                        new_player[param_name] = new_val
        
        return new_player
    
    def fast_break_strategy(self, player, X_best, iteration):
        """Fast break strategy - rapid movement toward target"""
        # Get parameter keys
        param_keys = [k for k in player.keys() if k not in ['id', 'name', 'fitness', 'rank', 'variable_attributes']]
        
        new_player = player.copy()
        
        # Adjustment factor f (improves precision over time)
        f = 2 - (iteration / self.n_iterations) ** 2
        
        # Random opponent/defender positions (random players)
        opponent1 = {key: random.uniform(0.5, 1.5) * player.get(key, 1) 
                    if isinstance(player.get(key, 1), (int, float)) else player.get(key)
                    for key in param_keys}
        opponent2 = {key: random.uniform(0.5, 1.5) * player.get(key, 1)
                    if isinstance(player.get(key, 1), (int, float)) else player.get(key)
                    for key in param_keys}
        
        for param_idx, param_name in enumerate(param_keys):
            if player['variable_attributes'][param_idx % len(player['variable_attributes'])] == 1:
                if param_name in X_best and param_name in opponent1 and param_name in opponent2:
                    val_current = player[param_name]
                    val_best = X_best[param_name]
                    val_opp1 = opponent1[param_name]
                    val_opp2 = opponent2[param_name]
                    
                    if isinstance(val_current, (int, float)):
                        # Fast break equation from paper
                        rand_factor = random.random()
                        rand_factor2 = random.random()
                        
                        movement = (rand_factor * f * (val_best - val_current) + 
                                   rand_factor2 * (1 - iteration/self.n_iterations) * (val_opp1 - val_opp2))
                        
                        if isinstance(val_current, int):
                            new_val = int(val_current + movement)
                            # Ensure bounds
                            if param_name == 'n_estimators':
                                new_val = max(10, min(500, new_val))
                            elif param_name == 'max_depth':
                                new_val = max(1, min(50, new_val))
                        else:
                            new_val = val_current + movement
                            
                        new_player[param_name] = new_val
        
        return new_player
    
    def dynamic_positioning_strategy(self, player, X_best, players):
        """Dynamic positioning with diagonal projection"""
        # Random position strategy
        rand_player = random.choice(players)
        param_keys = [k for k in player.keys() if k not in ['id', 'name', 'fitness', 'rank', 'variable_attributes']]
        
        if not param_keys:
            return player.copy()
        
        rand_dim = random.choice(param_keys)
        
        # Create new player using random strategy
        new_player = player.copy()
        
        for param_name in param_keys:
            if param_name == rand_dim and param_name in X_best and param_name in rand_player:
                # Calculate new position based on diagonal projection concept
                if isinstance(player[param_name], (int, float)):
                    # Simplified version of diagonal projection
                    lb = player[param_name] * 0.5  # Lower bound estimate
                    ub = player[param_name] * 1.5  # Upper bound estimate
                    
                    if ub <= lb:
                        ub = lb + 1
                    
                    # Project onto "diagonal" (simplified)
                    projected = lb + ((rand_player[param_name] - lb) / (ub - lb)) * (ub - lb)
                    
                    # Add random perturbation toward best
                    perturbation = random.random() * (X_best[param_name] - projected)
                    new_val = projected + perturbation
                    
                    if isinstance(player[param_name], int):
                        new_val = int(new_val)
                        # Ensure bounds
                        if param_name == 'n_estimators':
                            new_val = max(10, min(500, new_val))
                        elif param_name == 'max_depth':
                            new_val = max(1, min(50, new_val))
                    
                    new_player[param_name] = new_val
        
        return new_player
    
    def boundary_control(self, player, param_bounds):
        """Ensure parameters stay within bounds"""
        new_player = player.copy()
        
        for param_name, (lb, ub) in param_bounds.items():
            if param_name in new_player and isinstance(new_player[param_name], (int, float)):
                val = new_player[param_name]
                
                if val > ub:
                    # Random repositioning within bounds
                    q = random.random()
                    new_player[param_name] = q * ub + (1 - q) * ub
                elif val < lb:
                    p = random.random()
                    new_player[param_name] = p * lb + (1 - p) * lb
                
                # Ensure integer params stay integer
                if isinstance(player[param_name], int):
                    new_player[param_name] = int(new_player[param_name])
        
        return new_player
    
    def evaluate_player(self, player, X_train, y_train, X_val, y_val, model_type):
        """Evaluate a player's performance"""
        try:
            if model_type == 'RandomForest':
                model = RandomForestClassifier(
                    n_estimators=max(10, int(player.get('n_estimators', 100))),
                    max_depth=player.get('max_depth', None),
                    min_samples_split=player.get('min_samples_split', 2),
                    random_state=42,
                    n_jobs=1
                )
            elif model_type == 'SVM':
                model = SVC(
                    C=player.get('C', 1.0),
                    gamma=player.get('gamma', 'scale'),
                    kernel=player.get('kernel', 'rbf'),
                    probability=True,
                    random_state=42
                )
            elif model_type == 'XGBoost':
                model = XGBClassifier(
                    n_estimators=max(10, int(player.get('n_estimators', 100))),
                    max_depth=player.get('max_depth', 6),
                    learning_rate=player.get('learning_rate', 0.1),
                    subsample=player.get('subsample', 1.0),
                    random_state=42,
                    n_jobs=1,
                    verbosity=0
                )
            elif model_type == 'MLP':
                model = MLPClassifier(
                    hidden_layer_sizes=player.get('hidden_layer_sizes', (100,)),
                    alpha=player.get('alpha', 0.0001),
                    learning_rate_init=player.get('learning_rate_init', 0.001),
                    max_iter=100,
                    random_state=42
                )
            else:  # LogisticRegression
                model = LogisticRegression(
                    C=player.get('C', 1.0),
                    penalty=player.get('penalty', 'l2'),
                    solver=player.get('solver', 'liblinear'),
                    max_iter=1000,
                    random_state=42,
                    n_jobs=1
                )
            
            model.fit(X_train, y_train)
            score = model.score(X_val, y_val)
            return min(max(score, 0.0), 1.0)
            
        except Exception as e:
            # print(f"⚠️ Evaluation error {player['name']}: {str(e)[:50]}")
            return 0.5
    
    def get_param_bounds(self, model_type):
        """Define parameter bounds for boundary control"""
        bounds = {}
        
        if model_type == 'RandomForest':
            bounds = {
                'n_estimators': (10, 500),
                'max_depth': (1, 50),
                'min_samples_split': (2, 20)
            }
        elif model_type == 'SVM':
            bounds = {
                'C': (0.001, 100),
                'gamma': (0.0001, 10)
            }
        elif model_type == 'XGBoost':
            bounds = {
                'n_estimators': (10, 500),
                'max_depth': (1, 20),
                'learning_rate': (0.001, 1.0),
                'subsample': (0.1, 1.0)
            }
        elif model_type == 'MLP':
            bounds = {
                'alpha': (0.00001, 1.0),
                'learning_rate_init': (0.0001, 0.5)
            }
        else:  # LogisticRegression
            bounds = {
                'C': (0.001, 100)
            }
        
        return bounds
    
    def optimize(self, X_train, y_train, X_val, y_val, model_type):
        """Main BTOA optimization loop"""
        print(f"\n🏀 BTOA OPTIMIZATION FOR {model_type}")
        print("=" * 40)
        
        # Create initial team
        players = self.create_players(model_type)
        print(f"Team: {[p['name'] for p in players]}")
        
        # Parameter bounds for boundary control
        param_bounds = self.get_param_bounds(model_type)
        
        # Initial evaluation
        for player in players:
            player['fitness'] = self.evaluate_player(player, X_train, y_train, X_val, y_val, model_type)
        
        # Main optimization loop
        for iteration in range(self.n_iterations):
            # Sort players by fitness (ascending - lower rank = better)
            players_sorted = sorted(players, key=lambda x: x['fitness'], reverse=True)
            
            # Update ranks
            for idx, player in enumerate(players_sorted):
                player['rank'] = idx
            
            # Identify best player (X_best)
            X_best = players_sorted[0].copy()
            
            # Update global best
            if X_best['fitness'] > self.best_score:
                self.best_score = X_best['fitness']
                self.best_player = X_best.copy()
                print(f"  Iteration {iteration+1}: {X_best['name']} = {X_best['fitness']:.4f}")
            
            # Apply strategies to each player
            new_players = []
            for i, player in enumerate(players_sorted):
                if i < self.strongnum:
                    # High-intensity training for top players
                    new_player = self.high_intensity_training(player, players_sorted, X_best, iteration)
                else:
                    # Choose strategy based on adaptivity factor
                    eta = self.adaptivity_factor(i)
                    
                    if eta > 1:
                        # Fast break strategy
                        new_player = self.fast_break_strategy(player, X_best, iteration)
                    else:
                        # Dynamic positioning strategy
                        new_player = self.dynamic_positioning_strategy(player, X_best, players_sorted)
                
                # Boundary control
                new_player = self.boundary_control(new_player, param_bounds)
                
                # Evaluate new player
                new_player['fitness'] = self.evaluate_player(new_player, X_train, y_train, X_val, y_val, model_type)
                
                # Keep if better, else keep old
                if new_player['fitness'] >= player['fitness']:
                    new_players.append(new_player)
                else:
                    new_players.append(player.copy())
            
            players = new_players
            
            # Track history
            self.history.append({
                'iteration': iteration + 1,
                'best_score': X_best['fitness'],
                'best_player': X_best['name'],
                'avg_score': np.mean([p['fitness'] for p in players]),
                'strategy_distribution': {
                    'high_intensity': self.strongnum,
                    'fast_break': sum(1 for i in range(self.strongnum, len(players_sorted)) 
                                     if self.adaptivity_factor(i) > 1),
                    'dynamic_positioning': sum(1 for i in range(self.strongnum, len(players_sorted)) 
                                              if self.adaptivity_factor(i) <= 1)
                }
            })
        
        # Extract best parameters
        best_params = {k: v for k, v in self.best_player.items() 
                      if k not in ['id', 'name', 'fitness', 'rank', 'variable_attributes']}
        
        print(f"\n{'='*40}")
        print(f"🏆 MVP: {self.best_player['name']}")
        print(f"Score: {self.best_score:.4f}")
        print(f"Parameters: {best_params}")
        print('='*40)
        
        return best_params, self.history

# ==================== 2. CHARGEMENT RAPIDE ====================
print("\n" + "="*80)
print("DATASET LOADING")
print("="*80)

def load_images_quick(base_path, samples_per_class=150):
    """Charge un sous-ensemble rapidement"""
    images = []
    labels = []
    
    split = 'train'
    split_path = os.path.join(base_path, split)
    
    if not os.path.exists(split_path):
        print(f"❌ Folder '{split}' not found in {base_path}")
        return np.array([]), np.array([])
    
    print(f"📁 Loading from: {split_path}")
    
    for label, class_name in enumerate(['real', 'fake']):
        class_path = os.path.join(split_path, class_name)
        if not os.path.exists(class_path):
            print(f"  ⚠️ '{class_name}' not found")
            continue
        
        files = os.listdir(class_path)[:samples_per_class]
        print(f"  {class_name}: {len(files)} images")
        
        for file in files:
            img_path = os.path.join(class_path, file)
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (48, 48))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    images.append(img.flatten() / 255.0)
                    labels.append(label)
            except:
                continue
    
    if len(images) == 0:
        print("❌ NO images loaded!")
        return np.array([]), np.array([])
    
    return np.array(images), np.array(labels)

# Load data
X, y = load_images_quick(BASE_PATH, samples_per_class=150)

if len(X) == 0:
    print("\n⚠️ Trying alternative path...")
    BASE_PATH = "../real_vs_fake/"
    X, y = load_images_quick(BASE_PATH, samples_per_class=150)

if len(X) == 0:
    print("❌ Cannot load data. Check the path.")
    exit()

print(f"\n✅ {len(X)} images loaded")
print(f"✅ Real: {np.sum(y==0)} | Fake: {np.sum(y==1)}")

# Split data
print("\n🔀 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f"✅ Train: {X_train.shape[0]}")
print(f"✅ Validation: {X_val.shape[0]}")
print(f"✅ Test: {X_test.shape[0]}")

# ==================== 3. BTOA OPTIMIZATION ====================
print("\n" + "="*80)
print("BTOA OPTIMIZATION")
print("="*80)

models_to_optimize = ['RandomForest', 'SVM', 'XGBoost']

best_params_all = {}
btoa_histories = {}

for model_name in models_to_optimize:
    print(f"\n{'='*40}")
    print(f"BTOA FOR {model_name}")
    print('='*40)
    
    try:
        btoa = BTOA_Optimizer(n_players=6, n_iterations=10, kappa=5, lambda_val=1)
        best_params, history = btoa.optimize(
            X_train_sub, y_train_sub, X_val, y_val, model_name
        )
        
        best_params_all[model_name] = {
            'params': best_params,
            'val_accuracy': btoa.best_score,
            'best_player': btoa.best_player['name'] if btoa.best_player else 'N/A'
        }
        btoa_histories[model_name] = history
        
        print(f"\n✅ {model_name} optimized with BTOA!")
        print(f"   Score: {btoa.best_score:.4f}")
        
    except Exception as e:
        print(f"❌ Error {model_name}: {str(e)[:100]}")
        default_params = {
            'RandomForest': {'n_estimators': 100, 'max_depth': 10},
            'SVM': {'C': 1.0, 'gamma': 'scale'},
            'XGBoost': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
            'MLP': {'hidden_layer_sizes': (100,), 'alpha': 0.0001},
            'LogisticRegression': {'C': 1.0}
        }
        best_params_all[model_name] = {
            'params': default_params.get(model_name, {}),
            'val_accuracy': 0.5,
            'best_player': 'Default'
        }
        btoa_histories[model_name] = []

# Save parameters
with open(os.path.join(RESULTS_DIR, 'btoa_params.json'), 'w') as f:
    json.dump(best_params_all, f, indent=2)
print("\n💾 BTOA parameters saved")

# ==================== 4. VISUALIZATION ====================
print("\n" + "="*80)
print("VISUALIZATION")
print("="*80)

# Convergence plots
if any(btoa_histories.values()):
    fig, axes = plt.subplots(1, len(models_to_optimize), figsize=(15, 4))
    if len(models_to_optimize) == 1:
        axes = [axes]
    
    for idx, model_name in enumerate(models_to_optimize):
        if idx < len(axes):
            ax = axes[idx]
            history = btoa_histories.get(model_name, [])
            
            if history:
                iterations = [h['iteration'] for h in history]
                scores = [h['best_score'] for h in history]
                avg_scores = [h['avg_score'] for h in history]
                
                ax.plot(iterations, scores, 'b-', linewidth=2, marker='o', label='Best Score')
                ax.plot(iterations, avg_scores, 'r--', linewidth=1, alpha=0.7, label='Average Score')
                ax.set_title(f'BTOA - {model_name}', fontweight='bold')
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Accuracy')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                if scores:
                    ax.text(0.05, 0.95, f'Final: {scores[-1]:.4f}', 
                            transform=ax.transAxes, verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Basketball Team Optimization Algorithm (BTOA) Convergence', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'btoa_convergence.png'), dpi=300)
    plt.show()
    print("✅ BTOA convergence plot saved")

# Strategy distribution plot
if any(btoa_histories.values()):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model_name in models_to_optimize:
        history = btoa_histories.get(model_name, [])
        if history:
            # Get average strategy distribution
            fast_break_avg = np.mean([h['strategy_distribution']['fast_break'] for h in history])
            dynamic_avg = np.mean([h['strategy_distribution']['dynamic_positioning'] for h in history])
            high_intensity_avg = np.mean([h['strategy_distribution']['high_intensity'] for h in history])
            
            x = models_to_optimize.index(model_name)
            width = 0.25
            ax.bar(x - width, high_intensity_avg, width, label='High-intensity' if model_name == models_to_optimize[0] else '', color='red')
            ax.bar(x, fast_break_avg, width, label='Fast Break' if model_name == models_to_optimize[0] else '', color='blue')
            ax.bar(x + width, dynamic_avg, width, label='Dynamic Positioning' if model_name == models_to_optimize[0] else '', color='green')
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Average Player Count')
    ax.set_title('BTOA Strategy Distribution (Average per Iteration)')
    ax.set_xticks(range(len(models_to_optimize)))
    ax.set_xticklabels(models_to_optimize)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'plots', 'btoa_strategies.png'), dpi=300)
    plt.show()
    print("✅ BTOA strategy distribution plot saved")

# ==================== 5. FINAL TRAINING ====================
print("\n" + "="*80)
print("FINAL TRAINING WITH BTOA-OPTIMIZED PARAMETERS")
print("="*80)

results = []

for model_name in models_to_optimize:
    print(f"\n🎯 {model_name} (BTOA-optimized):")
    params = best_params_all[model_name]['params']
    
    try:
        # Create model with BTOA-optimized parameters
        if model_name == 'RandomForest':
            model = RandomForestClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', None),
                min_samples_split=params.get('min_samples_split', 2),
                random_state=42,
                n_jobs=1
            )
        elif model_name == 'SVM':
            model = SVC(
                C=params.get('C', 1.0),
                gamma=params.get('gamma', 'scale'),
                kernel=params.get('kernel', 'rbf'),
                probability=True,
                random_state=42
            )
        elif model_name == 'XGBoost':
            model = XGBClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 6),
                learning_rate=params.get('learning_rate', 0.1),
                subsample=params.get('subsample', 1.0),
                random_state=42,
                n_jobs=1,
                verbosity=0
            )
        elif model_name == 'MLP':
            model = MLPClassifier(
                hidden_layer_sizes=params.get('hidden_layer_sizes', (100,)),
                alpha=params.get('alpha', 0.0001),
                learning_rate_init=params.get('learning_rate_init', 0.001),
                max_iter=200,
                random_state=42
            )
        else:  # LogisticRegression
            model = LogisticRegression(
                C=params.get('C', 1.0),
                penalty=params.get('penalty', 'l2'),
                solver=params.get('solver', 'liblinear'),
                max_iter=1000,
                random_state=42,
                n_jobs=1
            )
        
        # Training
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0
        entropy = log_loss(y_test, y_prob) if y_prob is not None else 1.0
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        results.append({
            'Model': model_name,
            'Accuracy': round(accuracy, 4),
            'Precision': round(precision, 4),
            'Recall': round(recall, 4),
            'F1-Score': round(f1, 4),
            'ROC-AUC': round(roc_auc, 4),
            'Entropy': round(entropy, 4),
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'Best_Player': best_params_all[model_name]['best_player'],
            'Val_Accuracy': round(best_params_all[model_name]['val_accuracy'], 4)
        })
        
        print(f"  ✅ Accuracy: {accuracy:.4f}")
        print(f"  ✅ F1-Score: {f1:.4f}")
        print(f"  ✅ MVP: {best_params_all[model_name]['best_player']}")
        
    except Exception as e:
        print(f"  ❌ Error: {str(e)[:100]}")
        results.append({
            'Model': model_name,
            'Accuracy': 0.5, 'Precision': 0.5, 'Recall': 0.5, 'F1-Score': 0.5,
            'ROC-AUC': 0.5, 'Entropy': 1.0,
            'TP': 0, 'TN': 0, 'FP': 0, 'FN': 0,
            'Best_Player': 'ERROR', 'Val_Accuracy': 0
        })

# ==================== 6. RESULTS ====================
print("\n" + "="*80)
print("FINAL RESULTS")
print("="*80)

if results:
    results_df = pd.DataFrame(results)
    print("\n" + results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']].to_string(index=False))
    
    # Save
    results_df.to_csv(os.path.join(RESULTS_DIR, 'btoa_results.csv'), index=False)
    print(f"\n💾 CSV file saved")
    
    # Best model
    best_idx = results_df['Accuracy'].idxmax()
    best_model = results_df.loc[best_idx]
    
    print("\n" + "="*80)
    print("🏆 BEST MODEL (BTOA-OPTIMIZED)")
    print("="*80)
    print(f"Model: {best_model['Model']}")
    print(f"BTOA MVP: {best_model['Best_Player']}")
    print(f"Accuracy: {best_model['Accuracy']:.4f}")
    print(f"F1-Score: {best_model['F1-Score']:.4f}")
    print(f"ROC-AUC: {best_model['ROC-AUC']:.4f}")
    
    # ==================== 7. FINAL VISUALIZATION ====================
    print("\n" + "="*80)
    print("FINAL VISUALIZATION")
    print("="*80)