"""
Path patching para identificar heads críticas en detección de contradicciones
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Callable
from tqdm import tqdm
import transformer_lens.utils as utils

def calculate_kl_divergence(logits_before: torch.Tensor, logits_after: torch.Tensor) -> float:
    """
    Calcula KL divergence entre distribuciones de logits
    
    Args:
        logits_before: Logits antes de intervención [batch, vocab_size]
        logits_after: Logits después de intervención [batch, vocab_size]
    
    Returns:
        KL divergence promedio
    """
    probs_before = F.softmax(logits_before, dim=-1)
    probs_after = F.softmax(logits_after, dim=-1)
    
    # Evitar log(0)
    probs_before = torch.clamp(probs_before, min=1e-10)
    probs_after = torch.clamp(probs_after, min=1e-10)
    
    kl = F.kl_div(
        probs_after.log(),
        probs_before,
        reduction='batchmean'
    )
    
    return kl.item()

def ablate_head(
    model,
    layer: int,
    head_idx: int,
    tokens: torch.Tensor,
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Abla una head específica reemplazando su output con ceros
    
    Args:
        model: Modelo TransformerLens
        layer: Número de layer
        head_idx: Índice de la head
        tokens: Tokens de entrada
        device: Dispositivo
    
    Returns:
        (logits_normal, logits_ablated): Logits antes y después de ablación
    """
    tokens = tokens.to(device)
    
    # Forward pass normal
    logits_normal = model(tokens)
    
    # Hook para ablación
    def null_hook(activation, hook):
        # activation shape: [batch, seq_len, n_heads, d_head]
        # o [batch, seq_len, n_heads * d_head] dependiendo del modelo
        if len(activation.shape) == 4:
            # Formato [batch, seq_len, n_heads, d_head]
            activation[:, :, head_idx, :] = 0
        elif len(activation.shape) == 3:
            # Formato [batch, seq_len, n_heads * d_head]
            d_head = activation.shape[-1] // model.cfg.n_heads
            start_idx = head_idx * d_head
            end_idx = (head_idx + 1) * d_head
            activation[:, :, start_idx:end_idx] = 0
        return activation
    
    # Aplicar hook en el output de la head
    hook_name = utils.get_act_name("result", layer)
    
    logits_ablated = model.run_with_hooks(
        tokens,
        fwd_hooks=[(hook_name, null_hook)],
        return_type="logits"
    )
    
    return logits_normal, logits_ablated

def find_critical_heads(
    model,
    prompts: List[str],
    labels: List[int],
    target_layers: List[int],
    device: torch.device,
    threshold: float = 0.3
) -> List[Tuple[int, int, float]]:
    """
    Encuentra heads críticas para detección de contradicciones
    
    Args:
        model: Modelo TransformerLens
        prompts: Lista de prompts
        labels: Lista de labels (1=contradictory, 0=consistent)
        target_layers: Lista de layers a analizar
        device: Dispositivo
        threshold: Threshold mínimo de KL divergence para considerar head crítica
    
    Returns:
        Lista de (layer, head, kl_divergence) ordenada por impacto descendente
    """
    critical_heads = []
    
    # Filtrar solo prompts contradictorios para análisis
    contradictory_prompts = [p for p, l in zip(prompts, labels) if l == 1]
    
    if len(contradictory_prompts) == 0:
        print("Warning: No contradictory prompts found")
        return []
    
    print(f"Analyzing {len(contradictory_prompts)} contradictory prompts")
    print(f"Testing {len(target_layers)} layers with {model.cfg.n_heads} heads each")
    
    # Tokenizar prompts
    tokens_list = []
    for prompt in contradictory_prompts:
        tokens = model.to_tokens(prompt, prepend_bos=True).to(device)
        tokens_list.append(tokens)
    
    # Iterar sobre layers y heads
    total_heads = len(target_layers) * model.cfg.n_heads
    pbar = tqdm(total=total_heads, desc="Testing heads")
    
    for layer in target_layers:
        for head_idx in range(model.cfg.n_heads):
            kl_divergences = []
            
            # Probar en varios prompts y promediar
            for tokens in tokens_list:
                try:
                    logits_normal, logits_ablated = ablate_head(
                        model, layer, head_idx, tokens, device
                    )
                    
                    # Usar logits del último token
                    logits_normal_last = logits_normal[0, -1, :]
                    logits_ablated_last = logits_ablated[0, -1, :]
                    
                    kl_div = calculate_kl_divergence(
                        logits_normal_last.unsqueeze(0),
                        logits_ablated_last.unsqueeze(0)
                    )
                    kl_divergences.append(kl_div)
                except Exception as e:
                    print(f"Error testing layer {layer}, head {head_idx}: {e}")
                    continue
            
            if kl_divergences:
                avg_kl = sum(kl_divergences) / len(kl_divergences)
                
                if avg_kl > threshold:
                    critical_heads.append((layer, head_idx, avg_kl))
            
            pbar.update(1)
    
    pbar.close()
    
    # Ordenar por KL divergence descendente
    critical_heads.sort(key=lambda x: x[2], reverse=True)
    
    return critical_heads

def ablate_multiple_heads(
    model,
    heads_to_ablate: List[Tuple[int, int]],
    tokens: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """
    Abla múltiples heads simultáneamente
    
    Args:
        model: Modelo TransformerLens
        heads_to_ablate: Lista de (layer, head_idx)
        tokens: Tokens de entrada
        device: Dispositivo
    
    Returns:
        Logits después de ablación
    """
    tokens = tokens.to(device)
    
    # Crear hooks para todas las heads
    hooks = []
    
    for layer, head_idx in heads_to_ablate:
        def make_null_hook(l, h):
            def null_hook(activation, hook):
                if len(activation.shape) == 4:
                    activation[:, :, h, :] = 0
                elif len(activation.shape) == 3:
                    d_head = activation.shape[-1] // model.cfg.n_heads
                    start_idx = h * d_head
                    end_idx = (h + 1) * d_head
                    activation[:, :, start_idx:end_idx] = 0
                return activation
            return null_hook
        
        hook_name = utils.get_act_name("result", l)
        hooks.append((hook_name, make_null_hook(layer, head_idx)))
    
    logits_ablated = model.run_with_hooks(
        tokens,
        fwd_hooks=hooks,
        return_type="logits"
    )
    
    return logits_ablated

