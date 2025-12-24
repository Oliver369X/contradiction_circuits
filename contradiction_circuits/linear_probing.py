"""
Experimentos de linear probing para detectar contradicciones por layer
"""

import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from typing import Dict, List, Tuple
from tqdm import tqdm
import transformer_lens.utils as utils

def train_contradiction_probe(
    activations: torch.Tensor,
    labels: List[int],
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[float, np.ndarray]:
    """
    Entrena un probe lineal para detectar contradicciones
    
    Args:
        activations: Tensor de activaciones [batch, seq_len, d_model] o [batch, d_model]
        labels: Lista de labels (1=contradictory, 0=consistent)
        test_size: Proporción de datos para test
        random_state: Seed para reproducibilidad
    
    Returns:
        accuracy: Accuracy del probe
        coefficients: Coeficientes del modelo
    """
    # Flatten activaciones si es necesario
    if len(activations.shape) > 2:
        # Usar activación del último token (posición final)
        activations = activations[:, -1, :].cpu().numpy()
    else:
        activations = activations.cpu().numpy()
    
    labels = np.array(labels)
    
    # Split train/test
    n_samples = len(activations)
    n_test = int(n_samples * test_size)
    indices = np.random.RandomState(random_state).permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train = activations[train_indices]
    y_train = labels[train_indices]
    X_test = activations[test_indices]
    y_test = labels[test_indices]
    
    # Entrenar probe
    probe = LogisticRegression(random_state=random_state, max_iter=1000)
    probe.fit(X_train, y_train)
    
    # Evaluar
    y_pred = probe.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy, probe.coef_[0]

def measure_detection_by_layer(
    model,
    prompts: List[str],
    labels: List[int],
    device: torch.device,
    start_layer: int = 5,
    end_layer: int = None,
    activation_name: str = "resid_post",
    position: int = -1
) -> Dict[int, Dict[str, float]]:
    """
    Mide la capacidad de detección de contradicciones por layer usando linear probing
    
    Args:
        model: Modelo TransformerLens
        prompts: Lista de prompts
        labels: Lista de labels (1=contradictory, 0=consistent)
        device: Dispositivo (CPU/GPU)
        start_layer: Layer inicial para análisis
        end_layer: Layer final (None = última layer)
        activation_name: Nombre de la activación a usar
        position: Posición del token a usar (-1 = último token)
    
    Returns:
        Dict con resultados por layer: {layer: {"accuracy": float, "coefficients": array}}
    """
    if end_layer is None:
        end_layer = model.cfg.n_layers - 1
    
    results = {}
    
    # Tokenizar todos los prompts
    tokens_list = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt, prepend_bos=True)
        tokens_list.append(tokens)
    
    # Ejecutar modelo una vez para obtener cache completo
    print("Running model to collect activations...")
    all_activations = {}
    
    with torch.no_grad():
        for layer in tqdm(range(start_layer, end_layer + 1), desc="Collecting activations"):
            layer_activations = []
            
            for tokens in tokens_list:
                tokens = tokens.to(device)
                _, cache = model.run_with_cache(tokens)
                
                # Extraer activación específica
                act_name = utils.get_act_name(activation_name, layer)
                activation = cache[act_name]
                
                # Seleccionar posición
                if position == -1:
                    activation = activation[:, -1, :]  # Último token
                else:
                    activation = activation[:, position, :]
                
                layer_activations.append(activation)
            
            # Concatenar todas las activaciones
            all_activations[layer] = torch.cat(layer_activations, dim=0)
    
    # Entrenar probes por layer
    print("Training linear probes...")
    for layer in tqdm(range(start_layer, end_layer + 1), desc="Training probes"):
        activations = all_activations[layer]
        accuracy, coefficients = train_contradiction_probe(activations, labels)
        
        results[layer] = {
            "accuracy": float(accuracy),
            "coefficients": coefficients.tolist() if isinstance(coefficients, np.ndarray) else coefficients
        }
    
    return results

def find_best_layer(results: Dict[int, Dict[str, float]]) -> Tuple[int, float]:
    """
    Encuentra la layer con mejor accuracy
    
    Returns:
        (best_layer, best_accuracy)
    """
    best_layer = None
    best_accuracy = 0.0
    
    for layer, data in results.items():
        accuracy = data["accuracy"]
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_layer = layer
    
    return best_layer, best_accuracy

