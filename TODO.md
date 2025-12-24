# TODO List - Contradiction Detection Circuits

## Implementación del Código ✅ COMPLETADO

- [x] Estructura del proyecto
- [x] Módulos Python (8 archivos)
- [x] Notebooks (9 archivos: 2 setup + 7 fases)
- [x] Datasets curados de alta calidad (60 ejemplos)
- [x] Sistema de validación de calidad
- [x] Visualizaciones integradas
- [x] Documentación completa
- [x] .gitignore para GitHub

## Ejecutar Investigación (16 horas) - PENDIENTE

### Fase 1: Dataset (1 hora)
- [ ] Ejecutar `02_dataset_creation.ipynb`
- [ ] Validar calidad (checks automáticos)
- [ ] Inspeccionar ejemplos manualmente
- [ ] Confirmar que pasan todas las validaciones

### Fase 2: Linear Probing (2 horas)
- [ ] Ejecutar `03_linear_probing.ipynb`
- [ ] Identificar layer(s) con máximo signal
- [ ] Generar gráfica: Detection by Layer
- [ ] Comparar con baseline aleatorio
- [ ] Documentar: "¿En qué layer se detecta contradicción?"

### Fase 3: Path Patching (2.5 horas)
- [ ] Ejecutar `04_path_patching.ipynb`
- [ ] Encontrar 3-5 heads críticas
- [ ] Generar tabla de heads (con KL divergence)
- [ ] Analizar distribución por layer
- [ ] Documentar: "¿Qué heads son causalmente responsables?"

### Fase 4: Attention Analysis (2.5 horas)
- [ ] Ejecutar `05_attention_analysis.ipynb`
- [ ] Visualizar attention patterns de heads críticas
- [ ] Identificar qué tokens atienden
- [ ] PCA clustering (contradictorios vs consistentes)
- [ ] Documentar: "¿Qué 'ven' estas heads?"

### Fase 5: Steering (2 horas)
- [ ] Ejecutar `06_steering.ipynb`
- [ ] Calcular dirección de contradicción
- [ ] Probar amplificación (strengths: -0.2 a 0.2)
- [ ] Medir mejora en detección
- [ ] Documentar: "¿Podemos controlar el circuito?"

### Fase 6: Generalization (1.5 horas)
- [ ] Ejecutar `07_generalization.ipynb` (opcional)
- [ ] Probar en Gemma 3 2B si disponible
- [ ] Comparar estructuras de circuito
- [ ] Documentar: "¿Se generaliza a otros modelos?"

### Síntesis (2 horas)
- [ ] Ejecutar `08_results_synthesis.ipynb`
- [ ] Compilar todas las visualizaciones
- [ ] Generar resumen ejecutivo
- [ ] Exportar figuras en alta resolución

## Write-up (2 horas) - PENDIENTE

### Executive Summary (1-3 páginas)
- [ ] Pregunta de investigación
- [ ] Metodología (1 párrafo)
- [ ] Resultados clave (con gráficas)
- [ ] Conclusiones e implicaciones

### Documento Completo (8-10 páginas)
- [ ] Introducción y motivación
- [ ] Metodología detallada
- [ ] Resultados por fase
- [ ] Análisis y discusión
- [ ] Limitaciones
- [ ] Conclusiones y trabajo futuro

### Respuestas a Preguntas MATS
- [ ] Q1: ¿Qué pregunta intentaste responder? (30 palabras)
- [ ] Q2: ¿Qué conclusiones alcanzaste? (50 palabras)
- [ ] Q3: ¿Evidencia a favor y en contra? (75 palabras)
- [ ] Q4: ¿Limitaciones de resultados? (50 palabras)
- [ ] Q5: Experiencia previa en mech interp
- [ ] Q6: Evidencia de capacidad para investigación (50-100 palabras)
- [ ] Q7: ¿Por qué el stream de Neel específicamente?

## Subir a GitHub - PENDIENTE

- [ ] Revisar `.gitignore`
- [ ] `git init`
- [ ] `git add .`
- [ ] `git commit -m "Initial commit"`
- [ ] Crear repo en GitHub
- [ ] `git remote add origin ...`
- [ ] `git push -u origin main`
- [ ] Verificar que solo se subió código (no resultados)

## Submission - PENDIENTE

- [ ] Google Doc con Executive Summary + Write-up
- [ ] Permisos del doc: "Anyone with link can view"
- [ ] Link al repo de GitHub en application
- [ ] Llenar form de application en matsprogram.org/neel10
- [ ] Submit antes del 23 dic 11:59pm PT

## Notas

- **Tiempo total estimado**: 16 horas investigación + 2 horas write-up
- **Deadline**: 23 de diciembre 2025, 11:59pm PT
- **Modelo recomendado**: Gemma 2B (google/gemma-2-2b)
- **GPU requerida**: Sí (Colab gratis funciona)

