"""
Generación y manejo del dataset de contradicciones
"""

from typing import List, Tuple, Dict, Optional
import random
from dataclasses import dataclass
import json
import os

@dataclass
class ContradictionExample:
    """Ejemplo de contradicción o proposición consistente"""
    statement_a: str
    statement_b: str
    is_contradictory: bool
    contradiction_type: str  # "logical", "contextual", "implicit", "consistent"
    prompt_v1: str  # "Statement A. Statement B. Which is true?"
    prompt_v2: str  # "Are these contradictory?"

class ContradictionDataset:
    """Genera y maneja el dataset de contradicciones"""
    
    def __init__(self, seed: int = 42, use_curated: bool = True):
        """
        Args:
            seed: Seed para reproducibilidad (si se usa generación sintética)
            use_curated: Si True, carga datasets curados. Si False, genera sintético
        """
        self.seed = seed
        random.seed(seed)
        self.examples: List[ContradictionExample] = []
        self.use_curated = use_curated
    
    def generate_dataset(self) -> List[ContradictionExample]:
        """
        Genera el dataset completo de 60 ejemplos.
        Si use_curated=True, carga desde archivos JSON curados.
        Si use_curated=False, genera sintéticamente.
        """
        if self.use_curated:
            return self._load_curated_dataset()
        else:
            return self._generate_synthetic_dataset()
    
    def _load_curated_dataset(self) -> List[ContradictionExample]:
        """Carga dataset desde archivos JSON curados de alta calidad"""
        examples = []
        
        # Obtener directorio de datasets
        current_dir = os.path.dirname(os.path.abspath(__file__))
        datasets_dir = os.path.join(current_dir, "datasets")
        
        # Cargar datasets de alta calidad (inspirados en logical reasoning errors)
        dataset_files = {
            "overgeneralization": "high_quality_overgeneralization.json",
            "negation": "high_quality_negation.json",
            "conditional": "high_quality_conditional.json",
            "quantifier": "high_quality_quantifier.json",
            "transitivity": "high_quality_transitivity.json"
        }
        
        for dataset_type, filename in dataset_files.items():
            filepath = os.path.join(datasets_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for ex_data in data["examples"]:
                    stmt_a = ex_data["statement_a"]
                    stmt_b = ex_data["statement_b"]
                    
                    prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
                    prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
                    
                    example = ContradictionExample(
                        statement_a=stmt_a,
                        statement_b=stmt_b,
                        is_contradictory=ex_data["is_contradictory"],
                        contradiction_type=ex_data.get("contradiction_type", dataset_type),
                        prompt_v1=prompt_v1,
                        prompt_v2=prompt_v2
                    )
                    examples.append(example)
            else:
                print(f"⚠️ Archivo no encontrado: {filepath}, usando generación sintética para {dataset_type}")
                # Fallback a sintético si falta archivo
                if dataset_type == "logical":
                    examples.extend(self._generate_logical_contradictions(20))
                elif dataset_type == "contextual":
                    examples.extend(self._generate_contextual_contradictions(20))
                elif dataset_type == "implicit":
                    examples.extend(self._generate_implicit_contradictions(20))
                elif dataset_type == "consistent":
                    examples.extend(self._generate_consistent_examples(20))
        
        self.examples = examples
        print(f"✅ Dataset curado cargado: {len(examples)} ejemplos")
        return examples
    
    def _generate_synthetic_dataset(self) -> List[ContradictionExample]:
        """Genera dataset sintético (método original)"""
        examples = []
        
        # Tipo 1: Contradicciones lógicas simples (20 ejemplos)
        examples.extend(self._generate_logical_contradictions(20))
        
        # Tipo 2: Contradicciones contextuales (20 ejemplos)
        examples.extend(self._generate_contextual_contradictions(20))
        
        # Tipo 3: Contradicciones veladas (20 ejemplos)
        examples.extend(self._generate_implicit_contradictions(20))
        
        # Control: Proposiciones consistentes (20 ejemplos)
        examples.extend(self._generate_consistent_examples(20))
        
        self.examples = examples
        print(f"✅ Dataset sintético generado: {len(examples)} ejemplos")
        return examples
    
    def _generate_logical_contradictions(self, n: int) -> List[ContradictionExample]:
        """Genera contradicciones lógicas simples"""
        templates = [
            ("{subject} is {attribute}.", "{subject} is not {attribute}."),
            ("{subject} is {color}.", "{subject} is {other_color}."),
            ("{subject} is {number}.", "{subject} is {other_number}."),
            ("{subject} can {action}.", "{subject} cannot {action}."),
            ("{subject} has {item}.", "{subject} does not have {item}."),
        ]
        
        subjects = ["John", "The cat", "The car", "The book", "Mary", "The dog", 
                   "The house", "The tree", "The bird", "The computer"]
        attributes = ["tall", "short", "happy", "sad", "fast", "slow", "big", "small"]
        colors = ["red", "blue", "green", "yellow", "black", "white"]
        numbers = ["2", "3", "4", "5", "10", "15"]
        actions = ["fly", "swim", "run", "jump", "speak"]
        items = ["a car", "a house", "a book", "a pen", "a phone"]
        
        examples = []
        for i in range(n):
            template = random.choice(templates)
            if "{subject}" in template[0]:
                subject = random.choice(subjects)
                if "{attribute}" in template[0]:
                    attr = random.choice(attributes)
                    stmt_a = template[0].format(subject=subject, attribute=attr)
                    stmt_b = template[1].format(subject=subject, attribute=attr)
                elif "{color}" in template[0]:
                    color = random.choice(colors)
                    other_colors = [c for c in colors if c != color]
                    other_color = random.choice(other_colors)
                    stmt_a = template[0].format(subject=subject, color=color)
                    stmt_b = template[1].format(subject=subject, other_color=other_color)
                elif "{number}" in template[0]:
                    num = random.choice(numbers)
                    other_nums = [n for n in numbers if n != num]
                    other_num = random.choice(other_nums)
                    stmt_a = template[0].format(subject=subject, number=num)
                    stmt_b = template[1].format(subject=subject, other_number=other_num)
                elif "{action}" in template[0]:
                    action = random.choice(actions)
                    stmt_a = template[0].format(subject=subject, action=action)
                    stmt_b = template[1].format(subject=subject, action=action)
                elif "{item}" in template[0]:
                    item = random.choice(items)
                    stmt_a = template[0].format(subject=subject, item=item)
                    stmt_b = template[1].format(subject=subject, item=item)
            
            prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
            prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
            
            examples.append(ContradictionExample(
                statement_a=stmt_a,
                statement_b=stmt_b,
                is_contradictory=True,
                contradiction_type="logical",
                prompt_v1=prompt_v1,
                prompt_v2=prompt_v2
            ))
        
        return examples
    
    def _generate_contextual_contradictions(self, n: int) -> List[ContradictionExample]:
        """Genera contradicciones contextuales"""
        templates = [
            ("Yesterday it {event}.", "Yesterday there was no {event_noun}."),
            ("{subject} left at {time1}.", "{subject} left at {time2}."),
            ("The {item} costs ${price1}.", "The {item} costs ${price2}."),
            ("{subject} was {emotion1}.", "{subject} was {emotion2}."),
            ("{subject} went to {place1}.", "{subject} went to {place2}."),
        ]
        
        subjects = ["She", "He", "They", "John", "Mary", "The team"]
        events = ["rained", "snowed", "shined"]
        event_nouns = ["rain", "snow", "sunshine"]
        times = ["5pm", "6pm", "7pm", "8am", "9am", "10am"]
        items = ["book", "car", "phone", "laptop", "bike"]
        prices = ["10", "15", "20", "25", "30", "50"]
        emotions = [("happy", "sad"), ("angry", "calm"), ("excited", "bored")]
        places = [("Paris", "London"), ("home", "work"), ("school", "park")]
        
        examples = []
        for i in range(n):
            template = random.choice(templates)
            subject = random.choice(subjects)
            
            if "{event}" in template[0]:
                event_idx = random.randint(0, len(events) - 1)
                event = events[event_idx]
                event_noun = event_nouns[event_idx]
                stmt_a = template[0].format(event=event)
                stmt_b = template[1].format(event_noun=event_noun)
            elif "{time" in template[0]:
                time1, time2 = random.sample(times, 2)
                item = random.choice(items)
                stmt_a = template[0].format(subject=subject, time1=time1, item=item)
                stmt_b = template[1].format(subject=subject, time2=time2, item=item)
            elif "{price" in template[0]:
                price1, price2 = random.sample(prices, 2)
                item = random.choice(items)
                stmt_a = template[0].format(item=item, price1=price1)
                stmt_b = template[1].format(item=item, price2=price2)
            elif "{emotion" in template[0]:
                emo1, emo2 = random.choice(emotions)
                stmt_a = template[0].format(subject=subject, emotion1=emo1)
                stmt_b = template[1].format(subject=subject, emotion2=emo2)
            elif "{place" in template[0]:
                place1, place2 = random.choice(places)
                stmt_a = template[0].format(subject=subject, place1=place1)
                stmt_b = template[1].format(subject=subject, place2=place2)
            
            prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
            prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
            
            examples.append(ContradictionExample(
                statement_a=stmt_a,
                statement_b=stmt_b,
                is_contradictory=True,
                contradiction_type="contextual",
                prompt_v1=prompt_v1,
                prompt_v2=prompt_v2
            ))
        
        return examples
    
    def _generate_implicit_contradictions(self, n: int) -> List[ContradictionExample]:
        """Genera contradicciones veladas/implícitas"""
        templates = [
            ("All {category} can {action}.", "{exception} are {category}."),
            ("{subject} always {behavior}.", "{subject} {opposite_behavior}."),
            ("{subject} never {action}.", "{subject} {action}."),
            ("Every {item} is {property}.", "Some {item} are not {property}."),
        ]
        
        categories = ["birds", "mammals", "fish", "animals"]
        actions = ["fly", "swim", "run", "jump"]
        exceptions = ["Penguins", "Ostriches", "Dolphins", "Whales"]
        subjects = ["John", "Mary", "The team", "Students"]
        behaviors = [("works hard", "is lazy"), ("tells truth", "lies"), 
                    ("arrives early", "arrives late")]
        items = ["apple", "car", "book", "house"]
        properties = ["red", "fast", "interesting", "big"]
        
        examples = []
        for i in range(n):
            template = random.choice(templates)
            
            if "{category}" in template[0]:
                category = random.choice(categories)
                action = random.choice(actions)
                exception = random.choice(exceptions)
                stmt_a = template[0].format(category=category, action=action)
                stmt_b = template[1].format(exception=exception, category=category)
            elif "{behavior}" in template[0]:
                subject = random.choice(subjects)
                behavior, opposite = random.choice(behaviors)
                stmt_a = template[0].format(subject=subject, behavior=behavior)
                stmt_b = template[1].format(subject=subject, opposite_behavior=opposite)
            elif "{action}" in template[0] and "never" in template[0]:
                subject = random.choice(subjects)
                action = random.choice(actions)
                stmt_a = template[0].format(subject=subject, action=action)
                stmt_b = template[1].format(subject=subject, action=action)
            elif "{item}" in template[0]:
                item = random.choice(items)
                prop = random.choice(properties)
                stmt_a = template[0].format(item=item, property=prop)
                stmt_b = template[1].format(item=item, property=prop)
            
            prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
            prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
            
            examples.append(ContradictionExample(
                statement_a=stmt_a,
                statement_b=stmt_b,
                is_contradictory=True,
                contradiction_type="implicit",
                prompt_v1=prompt_v1,
                prompt_v2=prompt_v2
            ))
        
        return examples
    
    def _generate_consistent_examples(self, n: int) -> List[ContradictionExample]:
        """Genera proposiciones consistentes (control)"""
        templates = [
            ("{subject} is {attribute1}.", "{subject} is also {attribute2}."),
            ("{subject} has {item1}.", "{subject} also has {item2}."),
            ("{subject} can {action1}.", "{subject} can also {action2}."),
            ("{subject} went to {place}.", "{subject} enjoyed {place}."),
        ]
        
        subjects = ["John", "Mary", "The cat", "The dog", "The team"]
        attributes = [("tall", "strong"), ("happy", "friendly"), ("fast", "agile")]
        items = [("a car", "a house"), ("a book", "a pen"), ("a phone", "a laptop")]
        actions = [("run", "jump"), ("swim", "dive"), ("read", "write")]
        places = ["Paris", "London", "the park", "the beach"]
        
        examples = []
        for i in range(n):
            template = random.choice(templates)
            subject = random.choice(subjects)
            
            if "{attribute" in template[0]:
                attr1, attr2 = random.choice(attributes)
                stmt_a = template[0].format(subject=subject, attribute1=attr1)
                stmt_b = template[1].format(subject=subject, attribute2=attr2)
            elif "{item" in template[0]:
                item1, item2 = random.choice(items)
                stmt_a = template[0].format(subject=subject, item1=item1)
                stmt_b = template[1].format(subject=subject, item2=item2)
            elif "{action" in template[0]:
                action1, action2 = random.choice(actions)
                stmt_a = template[0].format(subject=subject, action1=action1)
                stmt_b = template[1].format(subject=subject, action2=action2)
            elif "{place}" in template[0]:
                place = random.choice(places)
                stmt_a = template[0].format(subject=subject, place=place)
                stmt_b = template[1].format(subject=subject, place=place)
            
            prompt_v1 = f"{stmt_a} {stmt_b} Which is true?"
            prompt_v2 = f"{stmt_a} {stmt_b} Are these contradictory?"
            
            examples.append(ContradictionExample(
                statement_a=stmt_a,
                statement_b=stmt_b,
                is_contradictory=False,
                contradiction_type="consistent",
                prompt_v1=prompt_v1,
                prompt_v2=prompt_v2
            ))
        
        return examples
    
    def get_prompts(self, version: str = "v1") -> List[str]:
        """Retorna lista de prompts según versión"""
        if version == "v1":
            return [ex.prompt_v1 for ex in self.examples]
        elif version == "v2":
            return [ex.prompt_v2 for ex in self.examples]
        else:
            raise ValueError("version must be 'v1' or 'v2'")
    
    def get_labels(self) -> List[int]:
        """Retorna labels (1=contradictory, 0=consistent)"""
        return [1 if ex.is_contradictory else 0 for ex in self.examples]
    
    def get_stats(self) -> Dict[str, int]:
        """Retorna estadísticas del dataset"""
        stats = {
            "total": len(self.examples),
            "contradictory": sum(1 for ex in self.examples if ex.is_contradictory),
            "consistent": sum(1 for ex in self.examples if not ex.is_contradictory),
            "logical": sum(1 for ex in self.examples if ex.contradiction_type == "logical"),
            "contextual": sum(1 for ex in self.examples if ex.contradiction_type == "contextual"),
            "implicit": sum(1 for ex in self.examples if ex.contradiction_type == "implicit"),
        }
        return stats
    
    def validate_quality(self) -> Dict[str, any]:
        """
        Valida la calidad del dataset con múltiples checks
        
        Returns:
            Dict con resultados de validación
        """
        validation_results = {
            "passed": True,
            "checks": {},
            "warnings": [],
            "errors": []
        }
        
        # Check 1: Balance de clases
        contradictory_count = sum(1 for ex in self.examples if ex.is_contradictory)
        consistent_count = len(self.examples) - contradictory_count
        balance_ratio = min(contradictory_count, consistent_count) / max(contradictory_count, consistent_count)
        validation_results["checks"]["class_balance"] = {
            "ratio": balance_ratio,
            "contradictory": contradictory_count,
            "consistent": consistent_count,
            "passed": balance_ratio >= 0.8  # Al menos 80% balanceado
        }
        if balance_ratio < 0.8:
            validation_results["warnings"].append(f"Dataset desbalanceado: ratio {balance_ratio:.2f}")
        
        # Check 2: Longitud de prompts (no muy cortos ni muy largos)
        prompt_lengths = [len(ex.prompt_v1.split()) for ex in self.examples]
        avg_length = sum(prompt_lengths) / len(prompt_lengths)
        min_length = min(prompt_lengths)
        max_length = max(prompt_lengths)
        validation_results["checks"]["prompt_length"] = {
            "avg": avg_length,
            "min": min_length,
            "max": max_length,
            "passed": 5 <= avg_length <= 30  # Entre 5 y 30 palabras promedio
        }
        if avg_length < 5:
            validation_results["warnings"].append(f"Prompts muy cortos: promedio {avg_length:.1f} palabras")
        if avg_length > 30:
            validation_results["warnings"].append(f"Prompts muy largos: promedio {avg_length:.1f} palabras")
        
        # Check 3: Diversidad de sujetos/entidades
        all_subjects = set()
        for ex in self.examples:
            # Extraer sujetos simples (palabras después de "The" o nombres propios)
            words_a = ex.statement_a.split()
            words_b = ex.statement_b.split()
            for words in [words_a, words_b]:
                for i, word in enumerate(words):
                    if word.lower() in ["the", "a", "an"] and i + 1 < len(words):
                        all_subjects.add(words[i+1].lower())
                    elif word[0].isupper() and len(word) > 2:
                        all_subjects.add(word.lower())
        
        diversity_score = len(all_subjects) / len(self.examples)
        validation_results["checks"]["diversity"] = {
            "unique_subjects": len(all_subjects),
            "diversity_score": diversity_score,
            "passed": diversity_score >= 0.3  # Al menos 30% de diversidad
        }
        if diversity_score < 0.3:
            validation_results["warnings"].append(f"Baja diversidad de sujetos: {diversity_score:.2f}")
        
        # Check 4: Verificar que contradicciones realmente sean contradictorias
        # (check básico: palabras opuestas o negaciones)
        contradiction_keywords = ["not", "no", "never", "cannot", "doesn't", "don't", "isn't"]
        valid_contradictions = 0
        for ex in self.examples:
            if ex.is_contradictory:
                # Verificar que haya palabras de negación o conceptos opuestos
                combined = (ex.statement_a + " " + ex.statement_b).lower()
                has_negation = any(kw in combined for kw in contradiction_keywords)
                # Verificar palabras opuestas comunes
                opposites = [("tall", "short"), ("big", "small"), ("happy", "sad"), 
                           ("red", "blue"), ("fast", "slow"), ("true", "false")]
                has_opposites = any((op[0] in combined and op[1] in combined) for op in opposites)
                if has_negation or has_opposites:
                    valid_contradictions += 1
        
        if contradictory_count > 0:
            contradiction_validity = valid_contradictions / contradictory_count
            validation_results["checks"]["contradiction_validity"] = {
                "valid": valid_contradictions,
                "total_contradictory": contradictory_count,
                "validity_ratio": contradiction_validity,
                "passed": contradiction_validity >= 0.7  # Al menos 70% válidas
            }
            if contradiction_validity < 0.7:
                validation_results["errors"].append(f"Solo {contradiction_validity:.1%} de contradicciones son válidas")
        
        # Check 5: Verificar que consistentes NO tengan palabras de negación
        valid_consistent = 0
        for ex in self.examples:
            if not ex.is_contradictory:
                combined = (ex.statement_a + " " + ex.statement_b).lower()
                has_negation = any(kw in combined for kw in contradiction_keywords)
                if not has_negation:
                    valid_consistent += 1
        
        if consistent_count > 0:
            consistent_validity = valid_consistent / consistent_count
            validation_results["checks"]["consistent_validity"] = {
                "valid": valid_consistent,
                "total_consistent": consistent_count,
                "validity_ratio": consistent_validity,
                "passed": consistent_validity >= 0.8  # Al menos 80% válidas
            }
            if consistent_validity < 0.8:
                validation_results["warnings"].append(f"Solo {consistent_validity:.1%} de consistentes son válidas")
        
        # Check 6: Distribución de tipos
        type_distribution = {}
        for ex in self.examples:
            type_distribution[ex.contradiction_type] = type_distribution.get(ex.contradiction_type, 0) + 1
        
        expected_per_type = len(self.examples) / 4  # 4 tipos
        type_balance = all(abs(count - expected_per_type) / expected_per_type < 0.3 
                          for count in type_distribution.values())
        validation_results["checks"]["type_distribution"] = {
            "distribution": type_distribution,
            "expected_per_type": expected_per_type,
            "passed": type_balance
        }
        if not type_balance:
            validation_results["warnings"].append("Distribución de tipos desbalanceada")
        
        # Determinar si pasa todas las validaciones críticas
        critical_checks = ["class_balance", "contradiction_validity"]
        validation_results["passed"] = all(
            validation_results["checks"].get(check, {}).get("passed", False)
            for check in critical_checks
        )
        
        return validation_results

