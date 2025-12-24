"""
Funciones de visualización para resultados de experimentos
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import torch

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

def plot_detection_by_layer(
    results: Dict[int, Dict[str, float]],
    title: str = "Contradiction Detection Confidence by Layer",
    figsize: Tuple[int, int] = (10, 6),
    save_path: str = None
):
    """
    Plotea accuracy de detección por layer
    
    Args:
        results: Dict con resultados por layer {layer: {"accuracy": float}}
        title: Título del plot
        figsize: Tamaño de la figura
        save_path: Path opcional para guardar
    """
    layers = sorted(results.keys())
    accuracies = [results[layer]["accuracy"] for layer in layers]
    
    plt.figure(figsize=figsize)
    plt.plot(layers, accuracies, marker='o', linewidth=2, markersize=8)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Random Baseline')
    plt.xlabel('Layer', fontsize=12)
    plt.ylabel('Detection Accuracy', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return plt.gcf()

def plot_critical_heads_table(
    critical_heads: List[Tuple[int, int, float]],
    title: str = "Critical Heads for Contradiction Detection",
    top_k: int = 10,
    figsize: Tuple[int, int] = (10, 6),
    save_path: str = None
):
    """
    Visualiza tabla de heads críticas
    
    Args:
        critical_heads: Lista de (layer, head, kl_divergence)
        title: Título del plot
        top_k: Número de heads top a mostrar
        figsize: Tamaño de la figura
        save_path: Path opcional para guardar
    """
    if not critical_heads:
        print("No critical heads to plot")
        return None
    
    # Tomar top k
    top_heads = critical_heads[:top_k]
    
    # Crear DataFrame
    df = pd.DataFrame(top_heads, columns=['Layer', 'Head', 'KL Divergence'])
    
    # Crear figura con tabla
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('tight')
    ax.axis('off')
    
    # Crear tabla
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Colorear filas según KL divergence
    for i in range(len(df)):
        kl = df.iloc[i]['KL Divergence']
        if kl > 0.4:
            color = '#ffcccc'  # Rojo claro para muy críticas
        elif kl > 0.3:
            color = '#ffffcc'  # Amarillo para importantes
        else:
            color = '#ccffcc'  # Verde claro para moderadas
        
        for j in range(len(df.columns)):
            table[(i+1, j)].set_facecolor(color)
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    
    return fig

def plot_attention_heatmap(
    attention_matrix: np.ndarray,
    tokens: List[str],
    title: str = "Attention Pattern",
    figsize: Tuple[int, int] = (12, 10),
    save_path: str = None
):
    """
    Plotea heatmap de atención (wrapper para función de attention_analysis)
    """
    from .attention_analysis import plot_attention_heatmap as plot_attn
    
    fig = plot_attn(attention_matrix, tokens, title, figsize)
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

def plot_steering_effects(
    steering_results: Dict[float, Dict[str, float]],
    title: str = "Steering Effects on Contradiction Detection",
    figsize: Tuple[int, int] = (10, 6),
    save_path: str = None
):
    """
    Plotea efectos de steering con diferentes fuerzas
    
    Args:
        steering_results: Dict con resultados por strength
        title: Título del plot
        figsize: Tamaño de la figura
        save_path: Path opcional para guardar
    """
    strengths = sorted(steering_results.keys())
    
    if "avg_logit_change" in steering_results[strengths[0]]:
        changes = [steering_results[s]["avg_logit_change"] for s in strengths]
        stds = [steering_results[s].get("std_logit_change", 0) for s in strengths]
        
        plt.figure(figsize=figsize)
        plt.errorbar(strengths, changes, yerr=stds, marker='o', linewidth=2, capsize=5)
        plt.xlabel('Steering Strength', fontsize=12)
        plt.ylabel('Average Logit Change', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
    else:
        # Fallback si no hay datos de logit_change
        plt.figure(figsize=figsize)
        plt.text(0.5, 0.5, 'No steering data available', 
                ha='center', va='center', fontsize=14)
        plt.axis('off')
    
    if save_path:
        plt.savefig(save_path)
    
    return plt.gcf()

def plot_model_comparison(
    comparison_results: Dict[str, any],
    title: str = "Model Comparison: Contradiction Detection Circuits",
    figsize: Tuple[int, int] = (12, 8),
    save_path: str = None
):
    """
    Compara resultados entre múltiples modelos
    
    Args:
        comparison_results: Resultados de compare_models
        title: Título del plot
        figsize: Tamaño de la figura
        save_path: Path opcional para guardar
    """
    models = comparison_results["models"]
    
    if not models:
        print("No models to compare")
        return None
    
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    
    # Subplot 1: Best accuracies
    if "best_accuracies" in comparison_results:
        accuracies = [comparison_results["best_accuracies"].get(m, 0) for m in models]
        axes[0].bar(models, accuracies, color='steelblue', alpha=0.7)
        axes[0].set_ylabel('Best Accuracy', fontsize=12)
        axes[0].set_title('Best Detection Accuracy by Model', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_ylim([0, 1])
    
    # Subplot 2: Number of critical heads
    if "n_critical_heads" in comparison_results:
        n_heads = [comparison_results["n_critical_heads"].get(m, 0) for m in models]
        axes[1].bar(models, n_heads, color='coral', alpha=0.7)
        axes[1].set_ylabel('Number of Critical Heads', fontsize=12)
        axes[1].set_xlabel('Model', fontsize=12)
        axes[1].set_title('Number of Critical Heads by Model', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

def plot_layer_comparison(
    results_by_model: Dict[str, Dict[int, Dict[str, float]]],
    title: str = "Layer-wise Detection Comparison Across Models",
    figsize: Tuple[int, int] = (12, 6),
    save_path: str = None
):
    """
    Compara accuracy por layer entre múltiples modelos
    
    Args:
        results_by_model: Dict con resultados por modelo y layer
        title: Título del plot
        figsize: Tamaño de la figura
        save_path: Path opcional para guardar
    """
    plt.figure(figsize=figsize)
    
    for model_name, results in results_by_model.items():
        layers = sorted(results.keys())
        accuracies = [results[layer]["accuracy"] for layer in layers]
        plt.plot(layers, accuracies, marker='o', label=model_name, linewidth=2)
    
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Random Baseline')
    plt.xlabel('Layer', fontsize=12)
    plt.ylabel('Detection Accuracy', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return plt.gcf()

def save_all_visualizations(
    results: Dict[str, any],
    output_dir: str = "results/visualizations"
):
    """
    Guarda todas las visualizaciones principales
    
    Args:
        results: Dict con todos los resultados
        output_dir: Directorio de salida
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot detection by layer
    if "linear_probing" in results:
        plot_detection_by_layer(
            results["linear_probing"]["results_by_layer"],
            save_path=f"{output_dir}/detection_by_layer.png"
        )
    
    # Plot critical heads
    if "path_patching" in results and "critical_heads" in results["path_patching"]:
        plot_critical_heads_table(
            results["path_patching"]["critical_heads"],
            save_path=f"{output_dir}/critical_heads_table.png"
        )
    
    # Plot steering effects
    if "steering" in results:
        plot_steering_effects(
            results["steering"]["results"],
            save_path=f"{output_dir}/steering_effects.png"
        )
    
    print(f"Visualizations saved to {output_dir}")

