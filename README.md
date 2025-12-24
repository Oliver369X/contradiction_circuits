# Contradiction Detection Circuits

Investigación sobre cómo los modelos de lenguaje detectan contradicciones lógicas, identificando y caracterizando el circuito responsable de esta capacidad.

## Estructura del Proyecto

- `contradiction_circuits/` - Módulos Python con la implementación
- `notebooks/` - Notebooks para ejecución (local y Colab)
- `results/` - Resultados de experimentos organizados por fase

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

### Local
1. Ejecutar `notebooks/01_local_setup.ipynb` para configuración inicial
2. Seguir los notebooks numerados en orden (02_dataset_creation, 03_linear_probing, etc.)

### Colab
1. Ejecutar `notebooks/01_colab_setup.ipynb` para configuración inicial
2. Seguir los notebooks numerados en orden

## Modelos Soportados

- Gemma 2B (principal)
- Gemma 3 2B (opcional, para comparación)
- Llama 3.3 8B (opcional)

## Fases de la Investigación

1. **Dataset Creation**: Generación de 60 ejemplos de contradicciones
   - Por defecto usa datasets **curados** de alta calidad (archivos JSON)
   - Opción de usar generación sintética para comparación
   - Validación automática de calidad incluida
2. **Linear Probing**: Identificación de layers donde se detecta contradicción
3. **Path Patching**: Identificación de heads críticas
4. **Attention Analysis**: Interpretación de qué "ven" las heads
5. **Steering**: Control y amplificación del circuito
6. **Generalization**: Tests en múltiples modelos

## Datasets

El proyecto incluye dos tipos de datasets:

- **Curados** (`contradiction_circuits/datasets/*.json`): 80 ejemplos cuidadosamente seleccionados y documentados
- **Sintéticos**: Generados programáticamente (útil para pruebas rápidas)

Ver `contradiction_circuits/datasets/README.md` para más detalles.

