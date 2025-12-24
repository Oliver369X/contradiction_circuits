"""
Visualización e interpretación de patrones de atención de heads críticas
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import transformer_lens.utils as utils

def visualize_attention_pattern(
    cache: Dict[str, torch.Tensor],
    layer: int,
    head_idx: int,
    tokens: List[str],
    title: str = None
) -> np.ndarray:
    """
    Visualiza el patrón de atención de una head específica
    
    Args:
        cache: Cache del modelo con activaciones
        layer: Número de layer
        head_idx: Índice de la head
        tokens: Lista de tokens (strings)
        title: Título opcional para la visualización
    
    Returns:
        Matriz de atención [seq_len, seq_len]
    """
    # Obtener attention pattern
    attn_name = utils.get_act_name("pattern", layer)
    
    if attn_name not in cache:
        raise ValueError(f"Attention pattern not found in cache for layer {layer}")
    
    attention_pattern = cache[attn_name]
    
    # Extraer la head específica
    # Shape: [batch, n_heads, seq_len, seq_len]
    if len(attention_pattern.shape) == 4:
        attn_head = attention_pattern[0, head_idx, :, :].cpu().numpy()
    else:
        raise ValueError(f"Unexpected attention pattern shape: {attention_pattern.shape}")
    
    return attn_head

def plot_attention_heatmap(
    attention_matrix: np.ndarray,
    tokens: List[str],
    title: str = "Attention Pattern",
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Plotea un heatmap de atención
    
    Args:
        attention_matrix: Matriz de atención [seq_len, seq_len]
        tokens: Lista de tokens
        title: Título del plot
        figsize: Tamaño de la figura
    """
    plt.figure(figsize=figsize)
    
    # Truncar tokens si es necesario para visualización
    max_tokens = min(len(tokens), attention_matrix.shape[0])
    tokens_display = tokens[:max_tokens]
    attn_display = attention_matrix[:max_tokens, :max_tokens]
    
    sns.heatmap(
        attn_display,
        xticklabels=tokens_display,
        yticklabels=tokens_display,
        cmap='Blues',
        cbar_kws={'label': 'Attention Weight'},
        fmt='.2f'
    )
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Key Position', fontsize=12)
    plt.ylabel('Query Position', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    return plt.gcf()

def analyze_contradiction_features(
    activations: torch.Tensor,
    labels: List[int],
    n_components: int = 2
) -> Dict[str, np.ndarray]:
    """
    Analiza features de contradicción usando PCA
    
    Args:
        activations: Tensor de activaciones [batch, d_model] o [batch, seq_len, d_model]
        labels: Lista de labels (1=contradictory, 0=consistent)
        n_components: Número de componentes PCA
    
    Returns:
        Dict con proyecciones PCA y componentes principales
    """
    # Flatten si es necesario
    if len(activations.shape) > 2:
        # Usar último token
        activations = activations[:, -1, :].cpu().numpy()
    else:
        activations = activations.cpu().numpy()
    
    labels = np.array(labels)
    
    # Normalizar
    scaler = StandardScaler()
    activations_scaled = scaler.fit_transform(activations)
    
    # PCA
    pca = PCA(n_components=n_components)
    projected = pca.fit_transform(activations_scaled)
    
    return {
        "projected": projected,
        "components": pca.components_,
        "explained_variance": pca.explained_variance_ratio_,
        "labels": labels
    }

def plot_pca_clustering(
    pca_results: Dict[str, np.ndarray],
    title: str = "PCA Projection of Contradiction Features",
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Plotea clustering PCA de activaciones
    
    Args:
        pca_results: Resultados de analyze_contradiction_features
        title: Título del plot
        figsize: Tamaño de la figura
    """
    projected = pca_results["projected"]
    labels = pca_results["labels"]
    explained_var = pca_results["explained_variance"]
    
    plt.figure(figsize=figsize)
    
    # Separar por clase
    contradictory_mask = labels == 1
    consistent_mask = labels == 0
    
    if projected.shape[1] >= 2:
        plt.scatter(
            projected[contradictory_mask, 0],
            projected[contradictory_mask, 1],
            label='Contradictory',
            alpha=0.6,
            s=50
        )
        plt.scatter(
            projected[consistent_mask, 0],
            projected[consistent_mask, 1],
            label='Consistent',
            alpha=0.6,
            s=50
        )
        
        plt.xlabel(f'PC1 ({explained_var[0]:.1%} variance)', fontsize=12)
        plt.ylabel(f'PC2 ({explained_var[1]:.1%} variance)', fontsize=12)
    else:
        # Solo 1 componente
        plt.scatter(
            projected[contradictory_mask, 0],
            np.zeros(np.sum(contradictory_mask)),
            label='Contradictory',
            alpha=0.6,
            s=50
        )
        plt.scatter(
            projected[consistent_mask, 0],
            np.zeros(np.sum(consistent_mask)),
            label='Consistent',
            alpha=0.6,
            s=50
        )
        plt.xlabel(f'PC1 ({explained_var[0]:.1%} variance)', fontsize=12)
        plt.ylabel('', fontsize=12)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()

def get_attention_to_tokens(
    attention_matrix: np.ndarray,
    tokens: List[str],
    query_pos: int,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Obtiene los tokens a los que más atiende una posición específica
    
    Args:
        attention_matrix: Matriz de atención [seq_len, seq_len]
        tokens: Lista de tokens
        query_pos: Posición de query
        top_k: Número de tokens top a retornar
    
    Returns:
        Lista de (token, attention_weight) ordenada descendente
    """
    if query_pos >= attention_matrix.shape[0]:
        return []
    
    attn_weights = attention_matrix[query_pos, :]
    
    # Obtener top k
    top_indices = np.argsort(attn_weights)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        if idx < len(tokens):
            results.append((tokens[idx], float(attn_weights[idx])))
    
    return results

def analyze_critical_head_attention(
    model,
    cache: Dict[str, torch.Tensor],
    layer: int,
    head_idx: int,
    tokens: List[str],
    contradictory_prompts: List[str],
    consistent_prompts: List[str]
) -> Dict[str, any]:
    """
    Análisis completo de atención de una head crítica
    
    Args:
        model: Modelo TransformerLens
        cache: Cache con activaciones
        layer: Número de layer
        head_idx: Índice de head
        tokens: Tokens del prompt actual
        contradictory_prompts: Lista de prompts contradictorios
        consistent_prompts: Lista de prompts consistentes
    
    Returns:
        Dict con análisis completo
    """
    # Obtener attention pattern
    attn_matrix = visualize_attention_pattern(cache, layer, head_idx, tokens)
    
    # Analizar atención desde última posición
    last_pos = len(tokens) - 1
    top_attended = get_attention_to_tokens(attn_matrix, tokens, last_pos, top_k=10)
    
    # Extraer activaciones de la head
    result_name = utils.get_act_name("result", layer)
    if result_name in cache:
        head_activations = cache[result_name]
        # Extraer head específica
        if len(head_activations.shape) == 4:
            head_act = head_activations[:, :, head_idx, :]
        else:
            d_head = head_activations.shape[-1] // model.cfg.n_heads
            start_idx = head_idx * d_head
            end_idx = (head_idx + 1) * d_head
            head_act = head_activations[:, :, start_idx:end_idx]
    else:
        head_act = None
    
    return {
        "attention_matrix": attn_matrix,
        "top_attended_tokens": top_attended,
        "head_activations": head_act,
        "layer": layer,
        "head_idx": head_idx
    }

