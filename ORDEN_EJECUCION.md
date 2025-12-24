# 📋 Orden de Ejecución - Local

## ⚡ Setup Inicial (Una vez)

```bash
# 1. Activar entorno virtual
.\venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Autenticar HuggingFace (PRIMERA VEZ SOLO)
huggingface-cli login
# Pega tu token cuando lo pida

# 4. Abrir Jupyter
jupyter notebook
```

---

## 📝 Orden de Ejecución de Notebooks

### **1. `01_local_setup.ipynb`** ⭐ EMPIEZA AQUÍ

**Qué hace:**
- Instala dependencias faltantes
- Configura dispositivo (GPU/CPU)
- **Descarga Gemma 2B** (~5 GB, primera vez)
- Test básico del modelo

**Tiempo:** 10-15 min (primera vez), 2 min (siguientes)

**Resultado:** Modelo cargado y funcionando

---

### **2. `02_dataset_creation.ipynb`**

**Qué hace:**
- Genera/carga dataset de contradicciones (60 ejemplos)
- Valida calidad del dataset
- Visualiza distribución
- Guarda dataset en `results/dataset.json`

**Tiempo:** 1 min

**Resultado:** Dataset listo para usar

**Prerequisito:** Notebook 1 completado

---

### **3. `03_linear_probing.ipynb`**

**Qué hace:**
- Ejecuta linear probing en cada layer
- Mide accuracy de detección por layer
- Identifica mejor layer
- Compara con baseline
- Guarda resultados en `results/linear_probing/`

**Tiempo:** 30-60 min (CPU), 15-30 min (GPU)

**Resultado:** Mejor layer identificada

**Prerequisito:** Notebooks 1 y 2 completados

---

### **4. `04_path_patching.ipynb`** ⚠️ EL MÁS LENTO

**Qué hace:**
- Abla cada head en layers objetivo
- Mide impacto con KL divergence
- Identifica heads críticas (top 10)
- Visualiza distribución de KL
- Guarda resultados en `results/path_patching/`

**Tiempo:** 3-6 horas (CPU), 1-2 horas (GPU) ⚠️

**Resultado:** Lista de heads críticas

**Prerequisito:** Notebooks 1, 2 y 3 completados

---

### **5. `05_attention_analysis.ipynb`**

**Qué hace:**
- Visualiza attention patterns de heads críticas
- Analiza qué tokens atienden más
- PCA clustering (contradictorios vs consistentes)
- Guarda visualizaciones en `results/attention/`

**Tiempo:** 30-45 min (CPU), 20-30 min (GPU)

**Resultado:** Visualizaciones de atención

**Prerequisito:** Notebooks 1, 2, 3 y 4 completados

---

### **6. `06_steering.ipynb`**

**Qué hace:**
- Calcula dirección de contradicción
- Prueba diferentes fuerzas de steering
- Mide efectos en detección
- Visualiza resultados
- Guarda en `results/steering/`

**Tiempo:** 20-30 min (CPU), 15-20 min (GPU)

**Resultado:** Efectos de steering medidos

**Prerequisito:** Notebooks 1, 2, 3 y 4 completados

---

### **7. `07_generalization.ipynb`** (Opcional)

**Qué hace:**
- Prueba circuito en otros modelos (Gemma 3 2B)
- Compara resultados entre modelos
- Guarda en `results/generalization/`

**Tiempo:** 1-2 horas (CPU), 30-45 min (GPU)

**Resultado:** Comparación entre modelos

**Prerequisito:** Notebooks 1-4 completados

---

### **8. `08_results_synthesis.ipynb`**

**Qué hace:**
- Carga todos los resultados
- Genera visualizaciones finales
- Crea resumen ejecutivo
- Compila estadísticas clave

**Tiempo:** 30 min

**Resultado:** Resumen completo para write-up

**Prerequisito:** Todos los notebooks anteriores completados

---

## 🔑 Autenticación HuggingFace

### ¿Necesitas API Key?

**SÍ, pero es GRATIS:**

1. **Crear cuenta**: https://huggingface.co/join
2. **Crear token**: https://huggingface.co/settings/tokens
   - Click "New token"
   - Tipo: **Read**
   - Copia el token (empieza con `hf_`)
3. **Autenticar**:
   ```bash
   huggingface-cli login
   # Pega tu token cuando lo pida
   ```

**O en el notebook:**
```python
from huggingface_hub import login
login(token="hf_xxxxxxxxxxxxx")  # Pega tu token
```

---

## ✅ Checklist de Ejecución

- [ ] Entorno virtual activado
- [ ] Dependencias instaladas (`pip install -r requirements.txt`)
- [ ] Autenticado en HuggingFace (`huggingface-cli login`)
- [ ] Notebook 1 ejecutado (modelo descargado)
- [ ] Notebook 2 ejecutado (dataset creado)
- [ ] Notebook 3 ejecutado (linear probing)
- [ ] Notebook 4 ejecutado (path patching) ⚠️ El más lento
- [ ] Notebook 5 ejecutado (attention analysis)
- [ ] Notebook 6 ejecutado (steering)
- [ ] Notebook 7 ejecutado (generalization, opcional)
- [ ] Notebook 8 ejecutado (síntesis)

---

## 📊 Tiempos Totales

| Dispositivo | Tiempo Total |
|------------|--------------|
| GPU | 3-4 horas |
| CPU (optimizado) | 6-10 horas |
| CPU (sin optimizar) | 25-45 horas |

---

## 🎯 Próximo Paso

**Ejecuta `01_local_setup.ipynb` primero** y sigue en orden.

¡Buena suerte! 🚀

