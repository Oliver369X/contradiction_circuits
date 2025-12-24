# 🚀 Quick Start - Ejecución Local

## Orden de Ejecución (IMPORTANTE)

```
1. 01_local_setup.ipynb          ← EMPIEZA AQUÍ
2. 02_dataset_creation.ipynb
3. 03_linear_probing.ipynb
4. 04_path_patching.ipynb
5. 05_attention_analysis.ipynb
6. 06_steering.ipynb
7. 07_generalization.ipynb       (opcional)
8. 08_results_synthesis.ipynb
```

---

## ⚡ Setup Rápido (5 minutos)

### 1. Activar entorno virtual

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### 2. Instalar dependencias (si no lo has hecho)

```bash
pip install -r requirements.txt
```

### 3. Autenticar HuggingFace (PRIMERA VEZ SOLO)

```bash
huggingface-cli login
# Pega tu token cuando lo pida
```

**¿No tienes token?**
1. Ve a: https://huggingface.co/settings/tokens
2. Click "New token"
3. Tipo: Read
4. Copia el token

### 4. Abrir Jupyter

```bash
jupyter notebook notebooks/01_local_setup.ipynb
```

---

## 📝 Ejecutar Notebooks

### Notebook 1: Setup
- ✅ Instala dependencias
- ✅ Configura dispositivo
- ✅ **Descarga Gemma 2B** (~5 GB, primera vez)
- ✅ Test básico

**Tiempo**: 10-15 min (primera vez), 2 min (siguientes veces)

### Notebook 2: Dataset
- ✅ Genera dataset de contradicciones
- ✅ Valida calidad
- ✅ Guarda en `results/dataset.json`

**Tiempo**: 1 min

### Notebook 3: Linear Probing
- ✅ Mide detección por layer
- ✅ Identifica mejor layer
- ✅ Guarda resultados

**Tiempo**: 30-60 min (CPU), 15-30 min (GPU)

### Notebook 4: Path Patching ⚠️
- ✅ Identifica heads críticas
- ⚠️ **EL MÁS LENTO**: 3-6 horas (CPU), 1-2 horas (GPU)
- ✅ Guarda resultados

### Notebook 5-8: Resto
- Siguen el mismo patrón
- Cada uno toma 20-60 min

---

## 🔑 Autenticación HuggingFace

### Opción 1: CLI (Recomendado)

```bash
huggingface-cli login
# Pega token: hf_xxxxxxxxxxxxx
```

### Opción 2: En el notebook

```python
from huggingface_hub import login
login(token="hf_xxxxxxxxxxxxx")  # Pega tu token aquí
```

### Opción 3: Variable de entorno

```powershell
# PowerShell
$env:HUGGINGFACE_TOKEN="hf_xxxxxxxxxxxxx"
```

---

## ✅ Checklist Antes de Empezar

- [ ] Entorno virtual activado (`.\venv\Scripts\Activate.ps1`)
- [ ] Dependencias instaladas (`pip install -r requirements.txt`)
- [ ] Autenticado en HuggingFace (`huggingface-cli login`)
- [ ] Jupyter instalado (`pip install jupyter`)
- [ ] En directorio correcto (`D:\oliver\interpetavilidad mecanisista`)

---

## 🐛 Problemas Comunes

### "Could not find model"
→ Ejecuta `huggingface-cli login` y pega tu token

### "Module not found"
→ Verifica que Jupyter use el kernel de tu venv:
   Kernel > Change Kernel > Selecciona tu venv

### "Permission denied" al activar venv
→ PowerShell: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### Modelo no descarga
→ Verifica internet y token válido

---

## 📊 Tiempos Totales Estimados

| Dispositivo | Tiempo Total |
|------------|--------------|
| GPU (si tienes) | 3-4 horas |
| CPU (optimizado) | 6-10 horas |
| CPU (sin optimizar) | 25-45 horas |

---

## 🎯 Próximos Pasos

1. Ejecuta `01_local_setup.ipynb` primero
2. Espera descarga de modelo (~5 GB)
3. Verifica que test básico funcione
4. Continúa con `02_dataset_creation.ipynb`
5. Sigue en orden hasta `08_results_synthesis.ipynb`

**¡Listo para empezar!** 🚀

