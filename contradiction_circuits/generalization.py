"""
Tests de generalización a otros modelos
"""

import torch
from typing import Dict, List, Tuple
from transformer_lens import HookedTransformer
from .linear_probing import measure_detection_by_layer
from .path_patching import find_critical_heads

def load_model(model_name: str, device: torch.device) -> HookedTransformer:
    """
    Carga un modelo usando TransformerLens
    
    Args:
        model_name: Nombre del modelo (ej: "gemma-2b", "llama-3-8b")
        device: Dispositivo
    
    Returns:
        Modelo cargado
    """
    print(f"Loading model: {model_name}")
    
    # Mapeo de nombres a nombres de HuggingFace
    model_map = {
        "gemma-2b": "google/gemma-2-2b",
        "gemma-3-2b": "google/gemma-2-2b-it",  # Ajustar según disponibilidad
        "llama-3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    }
    
    if model_name in model_map:
        hf_name = model_map[model_name]
    else:
        hf_name = model_name
    
    try:
        model = HookedTransformer.from_pretrained(
            hf_name,
            device=device,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
        )
        print(f"Model {model_name} loaded successfully")
        return model
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        raise

def test_model_generalization(
    model_name: str,
    prompts: List[str],
    labels: List[int],
    device: torch.device,
    start_layer: int = 5,
    end_layer: int = None
) -> Dict[str, any]:
    """
    Prueba generalización del circuito de contradicción en otro modelo
    
    Args:
        model_name: Nombre del modelo a probar
        prompts: Lista de prompts
        labels: Lista de labels
        device: Dispositivo
        start_layer: Layer inicial para análisis
        end_layer: Layer final
    
    Returns:
        Dict con resultados de generalización
    """
    print(f"\n{'='*60}")
    print(f"Testing generalization on {model_name}")
    print(f"{'='*60}\n")
    
    # Cargar modelo
    model = load_model(model_name, device)
    
    if end_layer is None:
        end_layer = model.cfg.n_layers - 1
    
    results = {
        "model_name": model_name,
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        "d_model": model.cfg.d_model
    }
    
    # Fase 2: Linear probing
    print("Phase 2: Linear Probing...")
    try:
        linear_probing_results = measure_detection_by_layer(
            model, prompts, labels, device, start_layer, end_layer
        )
        
        # Encontrar mejor layer
        best_layer = None
        best_accuracy = 0.0
        for layer, data in linear_probing_results.items():
            if data["accuracy"] > best_accuracy:
                best_accuracy = data["accuracy"]
                best_layer = layer
        
        results["linear_probing"] = {
            "results_by_layer": linear_probing_results,
            "best_layer": best_layer,
            "best_accuracy": best_accuracy
        }
        
        print(f"Best layer: {best_layer} with accuracy: {best_accuracy:.3f}")
    except Exception as e:
        print(f"Error in linear probing: {e}")
        results["linear_probing"] = {"error": str(e)}
    
    # Fase 3: Path patching (solo si linear probing funcionó)
    if "linear_probing" in results and "best_layer" in results["linear_probing"]:
        print("\nPhase 3: Path Patching...")
        try:
            target_layers = []
            if results["linear_probing"]["best_layer"] is not None:
                best_l = results["linear_probing"]["best_layer"]
                # Probar layers alrededor de la mejor
                for l in range(max(0, best_l - 2), min(model.cfg.n_layers, best_l + 3)):
                    target_layers.append(l)
            
            if target_layers:
                critical_heads = find_critical_heads(
                    model, prompts, labels, target_layers, device, threshold=0.2
                )
                
                results["path_patching"] = {
                    "target_layers": target_layers,
                    "critical_heads": critical_heads,
                    "n_critical_heads": len(critical_heads)
                }
                
                print(f"Found {len(critical_heads)} critical heads")
                if critical_heads:
                    print("Top 3 critical heads:")
                    for layer, head, kl in critical_heads[:3]:
                        print(f"  Layer {layer}, Head {head}: KL={kl:.3f}")
            else:
                results["path_patching"] = {"error": "No target layers identified"}
        except Exception as e:
            print(f"Error in path patching: {e}")
            results["path_patching"] = {"error": str(e)}
    else:
        results["path_patching"] = {"skipped": "Linear probing failed or inconclusive"}
    
    return results

def compare_models(
    model_results: Dict[str, Dict[str, any]]
) -> Dict[str, any]:
    """
    Compara resultados entre múltiples modelos
    
    Args:
        model_results: Dict con resultados por modelo
    
    Returns:
        Comparación estructurada
    """
    comparison = {
        "models": list(model_results.keys()),
        "best_layers": {},
        "best_accuracies": {},
        "n_critical_heads": {},
        "top_critical_heads": {}
    }
    
    for model_name, results in model_results.items():
        if "linear_probing" in results and "best_layer" in results["linear_probing"]:
            comparison["best_layers"][model_name] = results["linear_probing"]["best_layer"]
            comparison["best_accuracies"][model_name] = results["linear_probing"]["best_accuracy"]
        
        if "path_patching" in results and "critical_heads" in results["path_patching"]:
            critical_heads = results["path_patching"]["critical_heads"]
            comparison["n_critical_heads"][model_name] = len(critical_heads)
            if critical_heads:
                comparison["top_critical_heads"][model_name] = critical_heads[:3]
    
    return comparison

