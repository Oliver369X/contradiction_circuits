"""
Funciones auxiliares compartidas
"""

import torch
import json
import os
from pathlib import Path
import numpy as np
from typing import Dict, Any, Optional

def setup_device() -> torch.device:
    """Configura y retorna el dispositivo (CUDA si está disponible, sino CPU)"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device

def set_seed(seed: int = 42):
    """Establece seeds para reproducibilidad"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_results(data: Dict[str, Any], filepath: str):
    """Guarda resultados en formato JSON"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Convertir tensors a listas para serialización JSON
    serializable_data = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            serializable_data[key] = value.cpu().tolist()
        elif isinstance(value, np.ndarray):
            serializable_data[key] = value.tolist()
        else:
            serializable_data[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_data, f, indent=2)
    print(f"Results saved to {filepath}")

def load_results(filepath: str) -> Dict[str, Any]:
    """Carga resultados desde archivo JSON"""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

def get_results_dir() -> Path:
    """Retorna el directorio de resultados"""
    return Path("results")

def ensure_dir(path: str):
    """Asegura que un directorio existe"""
    os.makedirs(path, exist_ok=True)

