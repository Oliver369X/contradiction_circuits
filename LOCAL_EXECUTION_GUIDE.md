# Guía de Ejecución Local

## 📋 Orden de Ejecución de Notebooks

Ejecuta los notebooks en este orden exacto:

### 1️⃣ **01_local_setup.ipynb** (Primero - Setup)
- Instala dependencias
- Configura dispositivo (GPU/CPU)
- **Descarga Gemma 2B** (ver abajo)
- Test básico del modelo

### 2️⃣ **02_dataset_creation.ipynb** (Segundo - Dataset)
- Genera/carga dataset de contradicciones
- Valida calidad
- Guarda dataset en `results/dataset.json`

### 3️⃣ **03_linear_probing.ipynb** (Tercero - Linear Probing)
- Mide detección por layer
- Identifica mejor layer
- Guarda resultados en `results/linear_probing/`

### 4️⃣ **04_path_patching.ipynb** (Cuarto - Path Patching)
- Identifica heads críticas
- Requiere resultados de Fase 3
- Guarda en `results/path_patching/`

### 5️⃣ **05_attention_analysis.ipynb** (Quinto - Análisis)
- Visualiza attention patterns
- Análisis PCA
- Requiere resultados de Fase 4
- Guarda en `results/attention/`

### 6️⃣ **06_steering.ipynb** (Sexto - Steering)
- Experimentos de control
- Requiere resultados de Fase 4
- Guarda en `results/steering/`

### 7️⃣ **07_generalization.ipynb** (Séptimo - Generalización)
- Tests en otros modelos (opcional)
- Guarda en `results/generalization/`

### 8️⃣ **08_results_synthesis.ipynb** (Octavo - Síntesis)
- Compila todos los resultados
- Genera visualizaciones finales
- Resumen ejecutivo

---

## 🔑 Descarga de Gemma 2B

### ¿Necesitas API Key?

**SÍ, pero es GRATIS y fácil:**

1. **Crear cuenta en HuggingFace** (si no tienes):
   - Ve a: https://huggingface.co/join
   - Crea cuenta gratuita

2. **Crear Access Token**:
   - Ve a: https://huggingface.co/settings/tokens
   - Click "New token"
   - Nombre: "gemma-access" (o lo que quieras)
   - Tipo: **Read** (solo lectura, suficiente)
   - Click "Generate token"
   - **COPIA EL TOKEN** (solo se muestra una vez)

3. **Autenticarte en tu máquina**:

   **Opción A: Usando `huggingface-cli` (Recomendado)**
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   # Pega tu token cuando lo pida
   ```

   **Opción B: Variable de entorno**
   ```bash
   # Windows PowerShell
   $env:HUGGINGFACE_TOKEN="tu_token_aqui"
   
   # Windows CMD
   set HUGGINGFACE_TOKEN=tu_token_aqui
   
   # Linux/Mac
   export HUGGINGFACE_TOKEN="tu_token_aqui"
   ```

   **Opción C: En el notebook directamente**
   ```python
   from huggingface_hub import login
   login(token="tu_token_aqui")
   ```

### Modelo a Descargar

El modelo es: `google/gemma-2-2b`

- **Tamaño**: ~5 GB
- **Primera descarga**: Se guarda en cache de HuggingFace
- **Ubicación cache**: `~/.cache/huggingface/` (Windows: `C:\Users\tu_usuario\.cache\huggingface\`)

---

## 🐍 Setup con Entorno Virtual

### 1. Crear entorno virtual

```bash
# Windows PowerShell
python -m venv venv

# Activar entorno virtual
.\venv\Scripts\Activate.ps1

# Si PowerShell bloquea scripts, usar:
.\venv\Scripts\activate.bat
```

### 2. Instalar dependencias

```bash
# Con entorno virtual activado
pip install -r requirements.txt

# O instalar manualmente:
pip install transformer-lens torch numpy pandas matplotlib seaborn scikit-learn tqdm einops huggingface_hub
```

### 3. Autenticar HuggingFace

```bash
# Con entorno virtual activado
huggingface-cli login
# Pega tu token
```

### 4. Ejecutar notebooks

```bash
# Con entorno virtual activado
jupyter notebook notebooks/01_local_setup.ipynb
```

**IMPORTANTE**: Asegúrate de que Jupyter use el kernel del entorno virtual:
- En Jupyter: Kernel > Change Kernel > Selecciona tu venv

---

## 📝 Checklist Pre-Ejecución

Antes de empezar, verifica:

- [ ] Entorno virtual creado y activado
- [ ] Dependencias instaladas (`pip install -r requirements.txt`)
- [ ] Cuenta HuggingFace creada
- [ ] Token de acceso creado y copiado
- [ ] Autenticado con `huggingface-cli login`
- [ ] Jupyter instalado (`pip install jupyter`)
- [ ] Kernel de Jupyter apunta a tu venv

---

## 🚀 Ejecución Paso a Paso

### Paso 1: Setup Inicial

```bash
# 1. Activar entorno virtual
.\venv\Scripts\Activate.ps1

# 2. Verificar que estás en el directorio correcto
cd "D:\oliver\interpetavilidad mecanisista"

# 3. Abrir Jupyter
jupyter notebook
```

### Paso 2: Ejecutar Notebooks en Orden

1. Abre `notebooks/01_local_setup.ipynb`
2. Ejecuta todas las celdas (Shift+Enter)
3. Espera a que descargue Gemma (~5 GB, primera vez)
4. Verifica que el test básico funcione

5. Abre `notebooks/02_dataset_creation.ipynb`
6. Ejecuta todas las celdas
7. Verifica que el dataset se genere correctamente

7. Continúa con `03_linear_probing.ipynb`, etc.

---

## ⚠️ Problemas Comunes

### Error: "Could not find model"
- **Solución**: Verifica que estés autenticado con `huggingface-cli login`
- Verifica que el token tenga permisos de lectura

### Error: "CUDA out of memory"
- **Solución**: El modelo es pequeño, pero si pasa:
  - Reduce batch size
  - Usa `torch_dtype=torch.float16` (ya está configurado)

### Error: "Module not found"
- **Solución**: Verifica que Jupyter use el kernel correcto
  - Kernel > Change Kernel > Selecciona tu venv

### Error: "Permission denied" al activar venv
- **Solución PowerShell**:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  ```

### Modelo no descarga
- **Solución**: Verifica conexión a internet
- Verifica que el token sea válido
- Intenta descargar manualmente:
  ```python
  from huggingface_hub import snapshot_download
  snapshot_download("google/gemma-2-2b", token="tu_token")
  ```

---

## 💾 Guardar Resultados

Los resultados se guardan automáticamente en:
- `results/dataset.json` - Dataset generado
- `results/linear_probing/results.json` - Resultados de linear probing
- `results/path_patching/results.json` - Heads críticas
- `results/attention/*.png` - Visualizaciones
- `results/steering/results.json` - Resultados de steering

**IMPORTANTE**: Estos archivos NO se suben a GitHub (están en `.gitignore`)

---

## 🔄 Después de Local → Colab

Una vez que pruebes en local:

1. Sube el código a GitHub
2. Abre Colab
3. Clona tu repo o sube los archivos
4. Ejecuta `01_colab_setup.ipynb`
5. Los resultados serán más rápidos con GPU

---

## 📊 Tiempos Estimados (Local CPU)

- Setup: 10-15 min (primera vez, descarga modelo)
- Dataset: 1 min
- Linear Probing: 30-60 min (optimizado)
- Path Patching: 3-6 horas ⚠️ (el más lento)
- Attention Analysis: 30-45 min
- Steering: 20-30 min
- Generalization: 1-2 horas
- Síntesis: 30 min

**Total**: ~6-10 horas (con optimizaciones)

---

## ✅ Listo para Empezar

1. Activa tu entorno virtual
2. Autentica HuggingFace
3. Abre `01_local_setup.ipynb`
4. Ejecuta en orden

¡Buena suerte! 🚀

