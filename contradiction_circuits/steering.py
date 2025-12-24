"""
Experimentos de steering y control del circuito de contradicción
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Callable
from tqdm import tqdm
import transformer_lens.utils as utils

def compute_contradiction_direction(
    model,
    contradictory_activations: torch.Tensor,
    consistent_activations: torch.Tensor
) -> torch.Tensor:
    """
    Calcula la dirección de contradicción como diferencia promedio
    
    Args:
        model: Modelo TransformerLens
        contradictory_activations: Activaciones de prompts contradictorios
        consistent_activations: Activaciones de prompts consistentes
    
    Returns:
        Dirección de contradicción (diferencia promedio normalizada)
    """
    # Promediar sobre batch y posiciones si es necesario
    if len(contradictory_activations.shape) > 2:
        # [batch, seq_len, d_model] -> usar último token
        contradictory_mean = contradictory_activations[:, -1, :].mean(dim=0)
        consistent_mean = consistent_activations[:, -1, :].mean(dim=0)
    else:
        # [batch, d_model]
        contradictory_mean = contradictory_activations.mean(dim=0)
        consistent_mean = consistent_activations.mean(dim=0)
    
    # Calcular diferencia
    direction = contradictory_mean - consistent_mean
    
    # Normalizar
    direction = direction / (direction.norm() + 1e-10)
    
    return direction

def create_amplification_hook(
    direction: torch.Tensor,
    strength: float,
    layer: int,
    head_idx: int = None
) -> Callable:
    """
    Crea un hook que amplifica la señal de contradicción
    
    Args:
        direction: Dirección de contradicción
        strength: Fuerza de amplificación
        layer: Layer donde aplicar
        head_idx: Head específica (None = aplicar a toda la layer)
    
    Returns:
        Función hook
    """
    def amplification_hook(activation, hook):
        # Aplicar dirección amplificada
        if head_idx is not None:
            # Aplicar solo a head específica
            if len(activation.shape) == 4:
                # [batch, seq_len, n_heads, d_head]
                activation[:, :, head_idx, :] += strength * direction[:activation.shape[-1]]
            elif len(activation.shape) == 3:
                # [batch, seq_len, n_heads * d_head]
                d_head = activation.shape[-1] // hook.ctx.get('n_heads', 1)
                start_idx = head_idx * d_head
                end_idx = (head_idx + 1) * d_head
                activation[:, :, start_idx:end_idx] += strength * direction[:d_head]
        else:
            # Aplicar a toda la activación
            if len(activation.shape) > 2:
                # Usar último token
                activation[:, -1, :] += strength * direction[:activation.shape[-1]]
            else:
                activation += strength * direction[:activation.shape[-1]]
        
        return activation
    
    return amplification_hook

def amplify_contradiction_signal(
    model,
    tokens: torch.Tensor,
    direction: torch.Tensor,
    layer: int,
    strength: float,
    head_idx: int = None,
    activation_name: str = "resid_post"
) -> torch.Tensor:
    """
    Amplifica la señal de contradicción en una layer específica
    
    Args:
        model: Modelo TransformerLens
        tokens: Tokens de entrada
        direction: Dirección de contradicción
        layer: Layer donde aplicar
        strength: Fuerza de amplificación
        head_idx: Head específica (None = aplicar a toda la layer)
        activation_name: Nombre de la activación a modificar
    
    Returns:
        Logits después de amplificación
    """
    hook_fn = create_amplification_hook(direction, strength, layer, head_idx)
    hook_name = utils.get_act_name(activation_name, layer)
    
    logits = model.run_with_hooks(
        tokens,
        fwd_hooks=[(hook_name, hook_fn)],
        return_type="logits"
    )
    
    return logits

def test_steering_effects(
    model,
    prompts: List[str],
    labels: List[int],
    direction: torch.Tensor,
    layer: int,
    strengths: List[float],
    device: torch.device,
    head_idx: int = None
) -> Dict[float, Dict[str, float]]:
    """
    Prueba efectos de steering con diferentes fuerzas
    
    Args:
        model: Modelo TransformerLens
        prompts: Lista de prompts
        labels: Lista de labels
        direction: Dirección de contradicción
        layer: Layer donde aplicar
        strengths: Lista de fuerzas a probar
        device: Dispositivo
        head_idx: Head específica (None = toda la layer)
    
    Returns:
        Dict con resultados por strength
    """
    results = {}
    
    # Tokenizar prompts
    tokens_list = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt, prepend_bos=True).to(device)
        tokens_list.append(tokens)
    
    for strength in tqdm(strengths, desc="Testing steering strengths"):
        # Medir cambios en generación
        token_counts = []
        logit_changes = []
        
        for tokens in tokens_list:
            # Baseline
            with torch.no_grad():
                logits_baseline = model(tokens)
            
            # Con steering
            logits_steered = amplify_contradiction_signal(
                model, tokens, direction, layer, strength, head_idx
            )
            
            # Medir cambio en logits del último token
            logit_diff = (logits_steered[0, -1, :] - logits_baseline[0, -1, :]).abs().mean().item()
            logit_changes.append(logit_diff)
            
            # Opcional: contar tokens generados (requiere generación completa)
            # Por ahora solo medimos cambio en logits
        
        results[strength] = {
            "avg_logit_change": np.mean(logit_changes),
            "std_logit_change": np.std(logit_changes)
        }
    
    return results

def compute_direction_from_heads(
    model,
    cache_contradictory: Dict[str, torch.Tensor],
    cache_consistent: Dict[str, torch.Tensor],
    layer: int,
    head_idx: int
) -> torch.Tensor:
    """
    Calcula dirección de contradicción desde activaciones de una head específica
    
    Args:
        model: Modelo TransformerLens
        cache_contradictory: Cache de prompts contradictorios
        cache_consistent: Cache de prompts consistentes
        layer: Layer de la head
        head_idx: Índice de la head
    
    Returns:
        Dirección de contradicción
    """
    result_name = utils.get_act_name("result", layer)
    
    if result_name not in cache_contradictory or result_name not in cache_consistent:
        raise ValueError(f"Result activations not found in cache for layer {layer}")
    
    # Extraer activaciones de la head específica
    act_contradictory = cache_contradictory[result_name]
    act_consistent = cache_consistent[result_name]
    
    if len(act_contradictory.shape) == 4:
        # [batch, seq_len, n_heads, d_head]
        head_act_contradictory = act_contradictory[:, :, head_idx, :]
        head_act_consistent = act_consistent[:, :, head_idx, :]
    else:
        # [batch, seq_len, n_heads * d_head]
        d_head = act_contradictory.shape[-1] // model.cfg.n_heads
        start_idx = head_idx * d_head
        end_idx = (head_idx + 1) * d_head
        head_act_contradictory = act_contradictory[:, :, start_idx:end_idx]
        head_act_consistent = act_consistent[:, :, start_idx:end_idx]
    
    # Usar último token
    head_act_contradictory = head_act_contradictory[:, -1, :]
    head_act_consistent = head_act_consistent[:, -1, :]
    
    # Calcular dirección
    direction = head_act_contradictory.mean(dim=0) - head_act_consistent.mean(dim=0)
    direction = direction / (direction.norm() + 1e-10)
    
    return direction

def measure_steering_improvement(
    model,
    hard_prompts: List[str],
    direction: torch.Tensor,
    layer: int,
    strength: float,
    device: torch.device,
    head_idx: int = None
) -> Dict[str, float]:
    """
    Mide mejora en detección de contradicciones difíciles después de steering
    
    Args:
        model: Modelo TransformerLens
        hard_prompts: Lista de prompts difíciles/velados
        direction: Dirección de contradicción
        layer: Layer donde aplicar
        strength: Fuerza de amplificación
        device: Dispositivo
        head_idx: Head específica
    
    Returns:
        Métricas de mejora
    """
    # Por ahora retornamos métricas básicas
    # En implementación completa, se podría medir si el modelo detecta mejor
    # las contradicciones después de steering
    
    token_counts_baseline = []
    token_counts_steered = []
    
    for prompt in hard_prompts:
        tokens = model.to_tokens(prompt, prepend_bos=True).to(device)
        
        with torch.no_grad():
            logits_baseline = model(tokens)
            logits_steered = amplify_contradiction_signal(
                model, tokens, direction, layer, strength, head_idx
            )
        
        # Medir cambio en distribución de logits
        probs_baseline = torch.softmax(logits_baseline[0, -1, :], dim=-1)
        probs_steered = torch.softmax(logits_steered[0, -1, :], dim=-1)
        
        # Calcular entropía (mayor entropía = más incertidumbre)
        entropy_baseline = -(probs_baseline * torch.log(probs_baseline + 1e-10)).sum().item()
        entropy_steered = -(probs_steered * torch.log(probs_steered + 1e-10)).sum().item()
        
        token_counts_baseline.append(entropy_baseline)
        token_counts_steered.append(entropy_steered)
    
    return {
        "avg_entropy_baseline": np.mean(token_counts_baseline),
        "avg_entropy_steered": np.mean(token_counts_steered),
        "entropy_change": np.mean(token_counts_steered) - np.mean(token_counts_baseline)
    }

