# Diagnóstico de daño estructural mediante Deep Learning y procesamiento digital de señales

**Autora:** Lorena Ortiz Méndez  
**Curso:** Procesamiento Digital de Señales — Proyecto final  
**Institución:** Pontificia Universidad Javeriana Cali

## 1. Descripción del proyecto

Este proyecto estudia la identificación de estados de degradación de rigidez en un edificio idealizado de cinco pisos mediante sus respuestas dinámicas ante excitaciones sísmicas. Se utilizan acelerogramas instrumentales de la base PEER como entrada de un modelo estructural de cinco grados de libertad (5 GDL). Las aceleraciones de los pisos son **respuestas sintéticas simuladas**, no mediciones de un edificio real.

Se comparan cuatro métodos de clasificación: dos redes convolucionales unidimensionales (CNN 1D A y CNN 1D B), una red convolucional bidimensional alimentada por espectrogramas STFT (CNN 2D STFT) y un modelo de referencia Wavelet–Random Forest (Wavelet–RF).

### Pregunta de investigación

¿En qué medida las representaciones temporal, tiempo-frecuencia y wavelet de las aceleraciones multicanal permiten identificar la ubicación y magnitud de una pérdida de rigidez simulada ante terremotos no utilizados durante el entrenamiento, considerando desempeño predictivo, robustez al ruido y eficiencia computacional?

### Objetivo

Evaluar comparativamente la capacidad de los cuatro métodos para clasificar 16 estados estructurales bajo un protocolo común de generación de datos, partición independiente por terremoto y evaluación sobre ventanas de prueba reservadas.

## 2. Flujo metodológico

```mermaid
flowchart TD
    P["PEER.zip: acelerogramas instrumentales"] --> N1["01 · Selección, partición por terremoto y simulación 5 GDL"]
    N1 --> D["CSV: respuestas sintéticas de cinco pisos"]
    D --> N2["02 · Ventanas temporales + CNN 1D A y B"]
    D --> N3["03 · Ventanas temporales + STFT + CNN 2D"]
    D --> N4["04 · Reconstrucción de ventanas + entrenamiento Wavelet–RF"]
    N2 --> N4
    N3 --> N4
    N4 --> R["Evaluación común: clasificación, latencia y ruido"]
```

| Notebook | Función | Resultado principal |
|---|---|---|
| `01_Base_PEER.ipynb` | Construye las respuestas sintéticas por instante | CSV de aceleraciones, inventario y frecuencias modales |
| `02_CNN1D_por_instantes.ipynb` | Entrena dos CNN en el dominio temporal | Modelos A y B, normalización e historiales |
| `03_CNN2D_STFT.ipynb` | Entrena una CNN sobre mapas tiempo-frecuencia | Modelo 2D con STFT integrada, normalización e historial |
| `04_Metricas_simple_por_instantes.ipynb` | Entrena Wavelet–RF y evalúa los cuatro métodos | Métricas, matrices de confusión, costo y robustez |

## 3. Organización del repositorio

Ubique los notebooks en la raíz del proyecto. Si los archivos descargados tienen sufijos `(1)` o `(2)`, puede renombrarlos como se muestra a continuación. Los notebooks no dependen de sus propios nombres de archivo, sino de las rutas relativas de datos y resultados.

```text
Proyecto_SHM_DSP/
├── README.md
├── requirements.txt
├── Guia_Proyecto.pdf
├── 01_Base_PEER.ipynb
├── 02_CNN1D_por_instantes.ipynb
├── 03_CNN2D_STFT.ipynb
├── 04_Metricas_simple_por_instantes.ipynb
├── datos/
│   └── PEER.zip
└── resultados/                     # Se genera al ejecutar
    ├── piloto/                     # Solo si se ejecuta este modo
    └── completo/
        ├── base_por_instantes.csv
        ├── registros_seleccionados.csv
        ├── frecuencias_modales.csv
        ├── cnn1d_a.pt
        ├── cnn1d_a.json
        ├── historial_cnn1d_a.csv
        ├── cnn1d_b.pt
        ├── cnn1d_b.json
        ├── historial_cnn1d_b.csv
        ├── normalizacion_cnn1d.npz
        ├── cnn2d_stft.pt
        ├── cnn2d_stft.json
        ├── historial_cnn2d_stft.csv
        ├── normalizacion_cnn2d.npz
        └── metricas_simple/
            ├── wavelet_rf.joblib
            ├── comparacion_prueba.csv
            ├── predicciones_prueba.csv
            ├── comparacion_con_costo.csv
            ├── confusion_cnn1d_a.csv
            ├── confusion_cnn1d_b.csv
            ├── confusion_cnn2d_stft.csv
            ├── confusion_wavelet_rf.csv
            ├── matrices_confusion.png
            ├── complejidad_tiempo_y_f1.png
            ├── ruido_por_semilla.csv
            └── resumen_ruido.csv
```

**Importante:** no descomprima `PEER.zip` para ejecutar el Notebook 01. El código lee directamente los archivos `.AT2` contenidos en el ZIP. La versión actual trabaja con `base_por_instantes.csv`; no necesita `base.npz` ni `shm_dataset_5dof.npz` de versiones anteriores. Los archivos NPZ generados corresponden únicamente a la normalización de las CNN.



## Descarga de datos y resultados experimentales

Debido al tamaño de los archivos, los registros sísmicos
y la base de datos por instantes se encuentran disponibles
en GitHub Releases:

[Descargar archivos del proyecto — v.1.0](https://github.com/lorenatizor/Proyecto-final-PDS_202602/releases/tag/v.1.0)

| Archivo | Tamaño | Ubicación dentro del proyecto |
|---|---:|---|
| PEER.zip | 27,8 MB | datos/PEER.zip |
| base_por_instantes.csv | 170 MB | resultados/completo/base_por_instantes.csv |

### Instrucciones

1. Descargar el repositorio.
2. Descargar los dos archivos desde Releases.
3. Guardar PEER.zip dentro de la carpeta datos/.
4. Guardar base_por_instantes.csv dentro de resultados/completo/.
5. Instalar las dependencias de requirements.txt.
6. Ejecutar los notebooks en el orden 01, 02, 03 y 04.

No descomprimir PEER.zip, dado que el Notebook 01
lee directamente su contenido.

La base CSV corresponde a 800 simulaciones,
1.600.000 instantes, 11 columnas y 16 estados estructurales.

Los registros PEER están sujetos a las condiciones
de uso y redistribución de su fuente original.



## 4. Instalación y ejecución

El archivo `requirements.txt` documenta el entorno de referencia: Python 3.11.6, Windows y CPU. Incluye NumPy, SciPy, pandas, Matplotlib, scikit-learn, PyWavelets, PyTorch, joblib y herramientas de Jupyter. Se recomienda instalar las versiones exactas declaradas antes de ejecutar el proyecto. Los notebooks 02 y 03 seleccionan CUDA si PyTorch detecta una GPU compatible; el Notebook 04 evalúa siempre en CPU con un hilo de PyTorch.

### 4.1. Configurar el entorno (Windows PowerShell)

Abra PowerShell en la carpeta raíz del proyecto y ejecute:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name shm-dsp --display-name "Python (SHM-DSP)"
```

Si el archivo de dependencias descargado se llama `requirements(1).txt`, renómbrelo a `requirements.txt` antes de instalarlo. La instalación depende de la disponibilidad de las versiones fijadas para la plataforma utilizada. No se han sustituido versiones del archivo original.

### 4.2. Elegir el modo de ejecución

| Configuración | Piloto | Completo |
|---|---:|---:|
| RSN seleccionados | 12 | 50 |
| Estados estructurales | 16 | 16 |
| Simulaciones | 192 | 800 |
| Filas del CSV | 384.000 | 1.600.000 |
| Ventanas de clasificación | 576 | 2.400 |
| Épocas máximas de CNN | 3 | 35 |
| Árboles de Random Forest | 30 | 60 |
| Profundidad máxima del RF | 10 | 12 |
| Carpeta de salida | `resultados/piloto/` | `resultados/completo/` |

Las dimensiones se deducen de los parámetros del código. El modo piloto sirve para verificar la ejecución del flujo, no para reproducir las métricas finales del experimento completo.

Para ejecutar el modo completo, use:

```powershell
$env:DSP_MODO = "completo"
.\.venv\Scripts\python.exe -m jupyterlab
```

Para probar primero el modo piloto, use `"piloto"` en lugar de `"completo"`. Si no se define `DSP_MODO`, el valor predeterminado es `completo`. Cierre y vuelva a iniciar Jupyter al cambiar de modo para que sus kernels hereden la variable de entorno correcta.

### 4.3. Orden obligatorio de ejecución

1. Compruebe que `datos/PEER.zip` está en la ruta indicada.
2. Abra `01_Base_PEER.ipynb`, seleccione el kernel **Python (SHM-DSP)** y ejecute todas las celdas (`Run All`).
3. Ejecute todas las celdas de `02_CNN1D_por_instantes.ipynb`.
4. Ejecute todas las celdas de `03_CNN2D_STFT.ipynb`.
5. Ejecute todas las celdas de `04_Metricas_simple_por_instantes.ipynb`.
6. Consulte las tablas y figuras exportadas en `resultados/<modo>/metricas_simple/`.

Mantenga el mismo modo en los cuatro notebooks. Si vuelve a generar o modifica el CSV, ejecute nuevamente 02 y 03 antes de 04; la evaluación verifica las huellas SHA-256 del CSV y los modelos exportados.

## 5. Notebook 01 — Generación de la base sísmica

### 5.1. Selección de registros PEER

El código inspecciona 296 archivos `.AT2`, interpreta sus encabezados (`NPTS`, `DT`, unidades), comprueba la integridad de las muestras y descarta 96 componentes con orientación no numérica. La ejecución almacenada identifica 200 componentes horizontales únicas; de ellas se seleccionan 50 RSN (Record Sequence Numbers) de 35 terremotos con semilla 42, sin repetir RSN ni contenido. Se prioriza la diversidad de eventos mediante selección por rondas.

### 5.2. Modelo estructural y estados de daño

Se modela un edificio de cortante (*shear building*) de cinco GDL, con masas concentradas y rigideces de entrepiso. La ecuación de movimiento en coordenadas relativas al terreno es:

$$\mathbf M\ddot{\mathbf u}+\mathbf C\dot{\mathbf u}+\mathbf K_d\mathbf u=-\mathbf M\mathbf 1 a_g(t).$$

| Parámetro | Valor |
|---|---:|
| Masa por piso | 1.000 kg |
| Rigidez sana por entrepiso | 2.000.000 N/m |
| Amortiguamiento de referencia | 2% en modos 1 y 3 del estado sano |
| Frecuencia de muestreo | 100 Hz |
| Paso temporal | 0,01 s |
| Muestras conservadas por simulación | 2.000 |
| Duración nominal | 20 s |
| Factor de escala de excitación | 1,0 |
| Ruido de sensor | Gaussiano, σ = 0,005 m/s² |

La matriz de amortiguamiento de Rayleigh se calibra con la rigidez sana y permanece fija en todos los escenarios. La reducción de rigidez se aplica a un entrepiso a la vez:

$$k_{i,d}=k_{i,0}(1-d),\qquad d\in\{0.30,0.50,0.80\}.$$

Las 16 clases se ordenan de la siguiente forma:

| Código | Estado | Código | Estado |
|---:|---|---:|---|
| 0 | Sano | 8 | P3-50% |
| 1 | P1-30% | 9 | P3-80% |
| 2 | P1-50% | 10 | P4-30% |
| 3 | P1-80% | 11 | P4-50% |
| 4 | P2-30% | 12 | P4-80% |
| 5 | P2-50% | 13 | P5-30% |
| 6 | P2-80% | 14 | P5-50% |
| 7 | P3-30% | 15 | P5-80% |

### 5.3. Preparación de acelerogramas y simulación

- Remuestreo polifásico a 100 Hz mediante `scipy.signal.resample_poly` y conversión de g a m/s² con g = 9,80665 m/s².
- Selección del tramo de 2.000 muestras con mayor suma de aceleraciones al cuadrado; relleno con ceros si el registro es corto. Se conserva la historia de excitación anterior al tramo al resolver la respuesta.
- Discretización del sistema en espacio de estados mediante retención de orden cero (`cont2discrete`, método ZOH) y cálculo de la respuesta con `dlsim`.
- Obtención de aceleraciones absolutas de los cinco pisos. Se añade una realización de ruido por RSN, compartida entre sus 16 escenarios para la comparación controlada.
- Exportación de 800 simulaciones en un CSV por instantes de 1.600.000 filas y 11 columnas.

### 5.4. Partición independiente por terremoto

Se exploran 512 repartos agrupados para aproximar las proporciones objetivo 70/15/15%. La ejecución completa almacenada obtuvo:

| Conjunto | RSN | Terremotos | Filas | Ventanas | Proporción de RSN |
|---|---:|---:|---:|---:|---:|
| Entrenamiento (`train`) | 35 | 25 | 1.120.000 | 1.680 | 70% |
| Validación (`val`) | 7 | 5 | 224.000 | 336 | 14% |
| Prueba (`test`) | 8 | 5 | 256.000 | 384 | 16% |
| **Total** | **50** | **35** | **1.600.000** | **2.400** | **100%** |

La partición se realiza **antes de construir las ventanas**; todos los registros de un mismo terremoto permanecen en un único conjunto. Las proporciones efectivas difieren ligeramente de las solicitadas en la guía para preservar la independencia entre eventos.

### 5.5. Diccionario de datos (`base_por_instantes.csv`)

| Columna | Descripción |
|---|---|
| `Tiempo (s)` | Tiempo local de la simulación conservada, de 0 a 19,99 s |
| `Piso 1 (m/s²)` a `Piso 5 (m/s²)` | Aceleraciones absolutas simuladas, con ruido de sensor |
| `RSN` | Identificador del registro PEER |
| `Evento` | Identificador de agrupación por terremoto |
| `Clase` | Etiqueta numérica de 0 a 15 |
| `Estado` | Etiqueta descriptiva de estado estructural |
| `Partición` | `train`, `val` o `test` |

El inventario `registros_seleccionados.csv` conserva los metadatos de los registros, la información del recorte y la huella SHA-256 de los AT2. `frecuencias_modales.csv` contiene las cinco frecuencias naturales de cada estado y la reducción porcentual de la primera frecuencia.

## 6. Notebook 02 — Clasificación en el dominio temporal

Se agrupan las filas por RSN y clase, se ordenan cronológicamente y se construyen tres ventanas de 1.000 muestras (10 s) con inicios en 0, 500 y 1.000 muestras. El solapamiento es del 50%. Cada ventana contiene cinco canales y cada lote tiene forma `(B, 5, 1000)`.

Las CNN utilizan estandarización Z-score por piso. La media y desviación estándar se calculan exclusivamente sobre las ventanas de entrenamiento y se aplican a validación y prueba:

$$z_{c,t}=\frac{x_{c,t}-\mu_c}{\sigma_c}.$$

| Arquitectura | CNN 1D A | CNN 1D B |
|---|---|---|
| Canales convolucionales | 16, 32 | 16, 24, 32, 64 |
| Tamaños de kernel | 9, 7 | 31, 15, 9, 5 |
| Dilataciones | 1, 1 | 1, 2, 2, 2 |
| Bloques | Conv1D + BatchNorm + ReLU + MaxPool | Conv1D + BatchNorm + ReLU + MaxPool |
| Clasificador | Global Average Pooling + capa lineal | Global Average Pooling + capa lineal |
| Salidas (logits) | 16 | 16 |
| Parámetros entrenables | 4.928 | 26.704 |

### Protocolo de entrenamiento de las tres CNN (notebooks 02 y 03)

| Hiperparámetro | Valor |
|---|---|
| Optimizador | Adam |
| Tasa de aprendizaje | 0,001 |
| Weight decay | 0,0001 |
| Función de pérdida | Entropía cruzada (`CrossEntropyLoss`) |
| Tamaño de lote | 32 |
| Épocas máximas, modo completo | 35 |
| Early stopping | 6 épocas sin mejora |
| Criterio de selección | Mayor F1 macro en validación; menor pérdida como desempate |
| Semilla PyTorch | 42 |

Los modelos seleccionados se exportan en TorchScript (`.pt`), junto con sus historiales CSV y fichas JSON. La prueba final se reserva para el Notebook 04.

## 7. Notebook 03 — Clasificación tiempo-frecuencia con STFT

Se reconstruyen las mismas ventanas normalizadas y se transforma cada canal mediante la transformada de Fourier de tiempo corto (STFT). La transformación se incorpora al modelo, por lo que el archivo exportado recibe ventanas temporales estandarizadas, no imágenes externas.

| Parámetro de STFT | Valor |
|---|---:|
| Ventana | Hann periódica |
| NFFT / longitud de subventana | 256 muestras (2,56 s) |
| Salto | 32 muestras (0,32 s) |
| Solapamiento de subventanas | 224 muestras (87,5%) |
| Frecuencias unilaterales | 129 |
| Banda de entrada | 0–50 Hz |
| Resolución frecuencial | 0,390625 Hz |
| Posiciones temporales | 24 |
| Centrado | `center=False` |
| Tensor resultante | `(B, 5, 129, 24)` |

La potencia unilateral se normaliza mediante la frecuencia de muestreo y la energía de la ventana Hann; se transforma a dB (`10 log10`, con piso numérico `1e-10`) y se divide por 20 antes de las convoluciones. Los recortes a 20 Hz y 15 Hz en las gráficas son solamente visuales; la red utiliza las 129 frecuencias completas.

La arquitectura aplica tres bloques Conv2D (kernels 3×3) + BatchNorm + ReLU + MaxPool (2×2), con 12, 24 y 32 canales de salida. Las dimensiones evolucionan de `5×129×24` a `12×64×12`, `24×32×6` y `32×16×3`. Finalmente se aplica Global Average Pooling y una capa lineal con 16 logits. El modelo tiene 10.708 parámetros entrenables.

## 8. Notebook 04 — Comparación final de modelos

### 8.1. Línea base Wavelet–Random Forest

Se construye una línea base clásica a partir de las aceleraciones en unidades físicas, sin aplicar el Z-score de las CNN. Se utiliza la DWT Daubechies 4 (`db4`) con cuatro niveles de descomposición y extensión `periodization`. Las cinco bandas corresponden a A4, D4, D3, D2 y D1.

Por banda se calculan energía relativa, RMS y curtosis (exceso corregido); por piso se añade la entropía de Shannon de la distribución de energías. Esto genera 16 características por piso y 80 por ventana.

El pipeline ajusta una imputación por mediana y un Random Forest con 60 árboles, profundidad máxima 12, pesos de clase balanceados, semilla 42 y un hilo de ejecución (modo completo). Ambos se ajustan únicamente con entrenamiento.

### 8.2. Evaluación común

Se reconstruyen las ventanas y se verifican las huellas SHA-256 y el orden de clases de las tres CNN exportadas. Los cuatro modelos se evalúan sobre las mismas 384 ventanas de prueba (8 RSN de 5 terremotos). Se calculan exactitud, precisión macro, recall macro, F1 macro y matrices de confusión normalizadas por clase real.

El costo computacional se estima en CPU con las mismas 24 ventanas, tres repeticiones por ventana (72 mediciones por método, después de calentamiento). Se mide la latencia incluyendo el preprocesamiento correspondiente, la mediana, el percentil 90, el tamaño de archivo y la complejidad del modelo (parámetros de CNN o árboles y nodos de RF).

La robustez se evalúa añadiendo ruido gaussiano a 20 y 10 dB de SNR, escalado por RMS de cada ventana y canal, con tres semillas (103, 211 y 307). Se utiliza la misma perturbación para los cuatro modelos sin reentrenamiento.

## 9. Resultados de referencia

Los valores siguientes corresponden a las **salidas almacenadas en los notebooks adjuntos**, modo completo. No se presentan como una ejecución independiente realizada para elaborar este README.

### 9.1. Clasificación y costo computacional

| Modelo | Accuracy | Precisión macro | Recall macro | F1 macro | Mediana CPU (ms/ventana) | P90 (ms/ventana) |
|---|---:|---:|---:|---:|---:|---:|
| CNN 1D A | 0,9323 | 0,9493 | 0,9323 | 0,9251 | 0,4343 | 0,5994 |
| CNN 1D B | 0,9922 | 0,9931 | 0,9922 | 0,9922 | 1,7858 | 2,3936 |
| CNN 2D STFT | 0,9896 | 0,9900 | 0,9896 | 0,9896 | 1,1035 | 1,4998 |
| Wavelet–RF | 0,6849 | 0,7215 | 0,6849 | 0,6867 | 5,6796 | 7,1340 |

### 9.2. Sensibilidad al ruido

| Modelo | F1 macro sin ruido adicional | F1 macro a 20 dB | F1 macro a 10 dB |
|---|---:|---:|---:|
| CNN 1D A | 0,9251 | 0,6361 | 0,1475 |
| CNN 1D B | 0,9922 | 0,9922 | 0,9492 |
| CNN 2D STFT | 0,9896 | 0,0967 | 0,0488 |
| Wavelet–RF | 0,6867 | 0,6633 | 0,4308 |

En este experimento, la CNN 1D B presenta el mayor F1 macro y conserva mejor su desempeño ante ruido adicional. La CNN 1D A tiene la menor latencia mediana. La CNN 2D STFT obtiene un desempeño de referencia próximo al de la CNN 1D B, pero resulta sensible al ruido adicional. Estos resultados describen el protocolo implementado y no establecen que una representación sea universalmente superior; las arquitecturas también difieren en profundidad, capacidad y campo receptivo.

Los valores pueden variar con el hardware, las versiones de dependencias y la ejecución del entrenamiento; la semilla por sí sola no garantiza determinismo absoluto. Las latencias son tiempos de procesamiento por ventana ya disponible, no el tiempo total de adquisición de la ventana de 10 s.

## 10. Reproducibilidad y control de calidad

- Mantener el ZIP PEER original y la misma configuración `DSP_MODO` en los cuatro notebooks.
- Conservar los inventarios, frecuencias modales, modelos, fichas JSON, normalización e historiales de cada ejecución.
- Verificar ausencia de duplicados por RSN, clase y tiempo, valores finitos, las 16 clases en cada partición y la separación de terremotos.
- Ajustar normalización e imputación únicamente con entrenamiento y utilizar validación para selección de las CNN. La prueba no interviene en la selección de pesos.
- No alterar manualmente el CSV ni mezclar modelos de distintas ejecuciones: el Notebook 04 comprueba las huellas SHA-256 de los datos y archivos `.pt`.
- Guardar junto a los resultados información del equipo y versiones de software cuando se reporten latencias.

### Problemas frecuentes

| Problema | Solución |
|---|---|
| `FileNotFoundError` para `datos/PEER.zip` | Verificar estructura de carpetas y abrir Jupyter desde la raíz del proyecto. |
| Faltan archivos `.pt` o `.json` | Ejecutar nuevamente 02 y 03 con el mismo modo de 01. |
| Error de huella del CSV o del modelo | Regenerar los modelos con el CSV actual; no eliminar la comprobación. |
| Dependencias no disponibles | Revisar la versión de Python y la compatibilidad de las versiones fijadas; documentar cualquier cambio. |
| Memoria o tiempo de entrenamiento insuficiente | Probar el modo piloto de extremo a extremo antes del completo; sus resultados no son equivalentes. |

## 11. Alcance científico y limitaciones

- El modelo estructural es lineal para cada estado y representa pérdidas de rigidez previamente definidas, no fisuración, plastificación, histéresis ni evolución del daño durante un evento.
- La severidad es el porcentaje de reducción de un resorte de entrepiso; no equivale directamente a una categoría de daño normativo ni a colapso.
- Se considera una sola configuración estructural, con cinco canales y daño localizado en un único entrepiso. No se ha demostrado transferencia a otros edificios ni a mediciones instrumentales reales.
- La independencia de terremotos se verifica en la partición disponible, pero las ventanas de un mismo evento están correlacionadas. La prueba completa incluye cinco terremotos, no 384 eventos independientes.
- El ruido de sensor inicial y las perturbaciones adicionales son gaussianos. No representan toda la variabilidad ambiental, instrumental y operacional de un SHM real.
- La guía contempla interpretabilidad mediante Grad-CAM o ablación como opción. Estos procedimientos, al igual que LSTM, GRU y autoencoders, no están implementados en los cuatro notebooks entregados.

Como trabajo futuro se propone ampliar la validación agrupada por evento, estudiar incertidumbre estructural, daños múltiples y variabilidad del ruido, y contrastar el diagnóstico con datos experimentales de edificios instrumentados.

## 12. Fuentes y uso de datos

- Registros instrumentales: [PEER Ground Motion Database](https://ngawest2.berkeley.edu/). El proyecto requiere el archivo `PEER.zip` utilizado en el experimento; deben respetarse las condiciones de acceso, uso y redistribución de PEER.
- Guía del proyecto final: *Diagnóstico de daño estructural mediante Deep Learning sobre señales sísmicas y representaciones tiempo-frecuencia*, curso Procesamiento Digital de Señales.
- Código fuente: notebooks 01–04 y archivo `requirements.txt` del proyecto.

El presente README documenta el procedimiento computacional y no reemplaza la revisión de literatura ni el manuscrito científico en formato IEEE. No se declara una licencia de redistribución del código o de los registros PEER porque no se ha suministrado una licencia explícita.
