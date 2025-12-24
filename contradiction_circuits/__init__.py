"""
Contradiction Detection Circuits - Módulos principales
"""

from .dataset import ContradictionDataset
from .curated_datasets import CuratedDatasetLoader
from .linear_probing import train_contradiction_probe, measure_detection_by_layer
from .path_patching import ablate_head, find_critical_heads
from .attention_analysis import visualize_attention_pattern, analyze_contradiction_features
from .steering import compute_contradiction_direction, amplify_contradiction_signal, test_steering_effects
from .generalization import test_model_generalization
from .visualizations import (
    plot_detection_by_layer,
    plot_critical_heads_table,
    plot_attention_heatmap,
    plot_steering_effects
)
from .utils import setup_device, set_seed, save_results, load_results

__all__ = [
    'ContradictionDataset',
    'CuratedDatasetLoader',
    'train_contradiction_probe',
    'measure_detection_by_layer',
    'ablate_head',
    'find_critical_heads',
    'visualize_attention_pattern',
    'analyze_contradiction_features',
    'compute_contradiction_direction',
    'amplify_contradiction_signal',
    'test_steering_effects',
    'test_model_generalization',
    'plot_detection_by_layer',
    'plot_critical_heads_table',
    'plot_attention_heatmap',
    'plot_steering_effects',
    'setup_device',
    'set_seed',
    'save_results',
    'load_results',
]

