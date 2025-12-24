# Datasets Curados de Contradicciones

Este directorio contiene datasets cuidadosamente seleccionados y de **ALTA CALIDAD** para la investigación de detección de contradicciones.

## Estructura (High Quality)

Los datasets principales están inspirados en errores de razonamiento lógico:

- `high_quality_overgeneralization.json` - 10 contradicciones por aplicar reglas universales sin considerar excepciones
- `high_quality_negation.json` - 10 contradicciones relacionadas con errores en negaciones lógicas
- `high_quality_conditional.json` - 10 contradicciones con razonamiento condicional (if-then) y falacias
- `high_quality_quantifier.json` - 10 contradicciones por confundir all/some/none
- `high_quality_transitivity.json` - 10 contradicciones en razonamiento transitivo

### Archivos Legacy (más simples)

- `curated_logical.json` - Contradicciones básicas
- `curated_contextual.json` - Contradicciones contextuales
- `curated_implicit.json` - Contradicciones implícitas
- `curated_consistent.json` - Ejemplos consistentes

## Formato de los Archivos JSON

Cada archivo sigue este formato:

```json
{
  "name": "Nombre del dataset",
  "description": "Descripción del tipo de contradicciones",
  "examples": [
    {
      "statement_a": "Primera proposición",
      "statement_b": "Segunda proposición",
      "is_contradictory": true/false,
      "contradiction_type": "logical/contextual/implicit/consistent",
      "notes": "Explicación opcional del ejemplo"
    }
  ]
}
```

## Criterios de Calidad (High Quality Datasets)

Los ejemplos de alta calidad cumplen criterios más estrictos:

1. **Complejidad**: Requieren razonamiento multi-paso, no solo negación simple
2. **Sutileza**: Incluyen falacias lógicas reales (affirming consequent, denying antecedent)
3. **Diversidad**: Variedad de dominios (matemática, ciencia, vida diaria, programación)
4. **Validez lógica**: Basados en falacias lógicas documentadas
5. **Realismo**: Errores que los LLMs cometen en la práctica
6. **Documentación**: Cada ejemplo explica qué falacia lógica representa
7. **Safety relevance**: Ejemplos relevantes para reasoning reliability

### Por qué estos son de mayor calidad

**Datasets simples** (legacy):
- "John is tall. John is not tall." → Negación directa (obvia)

**Datasets high quality**:
- "All birds fly. Penguins are birds that don't fly." → Requiere conocimiento del mundo + detección de excepción a regla universal
- "If A→B and B→C, then A→C. But A→B, B→C, yet ¬(A→C)." → Requiere entender transitividad causal

Estos últimos son más cercanos a errores reales de razonamiento en LLMs.

## Agregar Nuevos Ejemplos

Para agregar más ejemplos de alta calidad:

1. Edita el archivo JSON correspondiente
2. Agrega ejemplos siguiendo el formato
3. Ejecuta la validación en `02_dataset_creation.ipynb`
4. Verifica que pasen los checks de calidad

## Ventajas sobre Generación Sintética

- **Mayor control**: Cada ejemplo es revisado manualmente
- **Mejor calidad**: Ejemplos más diversos y realistas
- **Documentación**: Cada ejemplo tiene notas explicativas
- **Reproducibilidad**: Mismos ejemplos siempre, sin aleatoriedad

## Uso

Por defecto, el código carga los datasets curados. Para usar generación sintética:

```python
dataset = ContradictionDataset(seed=42, use_curated=False)
```

