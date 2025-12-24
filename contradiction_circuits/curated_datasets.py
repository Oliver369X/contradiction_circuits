"""
Datasets curados de alta calidad para detección de contradicciones
"""

from typing import List
from .dataset import ContradictionExample, ContradictionDataset
import json
import os

class CuratedDatasetLoader:
    """Carga datasets curados desde archivos JSON"""
    
    @staticmethod
    def load_from_json(filepath: str) -> List[ContradictionExample]:
        """
        Carga dataset desde archivo JSON curado
        
        Formato esperado:
        {
            "examples": [
                {
                    "statement_a": "...",
                    "statement_b": "...",
                    "is_contradictory": true/false,
                    "contradiction_type": "logical/contextual/implicit/consistent",
                    "notes": "opcional: explicación del ejemplo"
                }
            ]
        }
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        examples = []
        for ex_data in data["examples"]:
            stmt_a = ex_data["statement_a"]
            stmt_b = ex_data["statement_b"]
            
            prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
            prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
            
            example = ContradictionExample(
                statement_a=stmt_a,
                statement_b=stmt_b,
                is_contradictory=ex_data["is_contradictory"],
                contradiction_type=ex_data.get("contradiction_type", "unknown"),
                prompt_v1=prompt_v1,
                prompt_v2=prompt_v2
            )
            examples.append(example)
        
        return examples
    
    @staticmethod
    def create_dataset_from_examples(examples: List[ContradictionExample]) -> ContradictionDataset:
        """Crea un ContradictionDataset desde una lista de ejemplos"""
        dataset = ContradictionDataset(seed=42)
        dataset.examples = examples
        return dataset

