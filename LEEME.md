# TP: Inferencia Causal

Equipo 5: López, Eduardo; Ratalin, Gisella

## Estructura del Trabajo

### Dos Notebooks

- analisis.ipynb
- inferencia.ipynb

Nota: recorrer las celdas en orden ya que generan la carpeta de resultados e inicializan variables para los informes

### librerias de apoyo

- dibujo.py (provista por la catedra)
- funciones_inferencia.py (contiene la configuracion y seteo)

### informes
- Explicacion.pdf
- Posible-respuesta-sugerencias.pdf

### Grafo Causal (DAG)
- DAG.png

## Contenidos

### El notebook *analisis.ipynb* contiene el ejercicio de inferencia causal segmentado en 10 partes
- Preparacion de base de datos
- Analisis Descriptivo de los Grupos
- Diferencia en Diferencias con Grupos comparables
- Pruebas placebo
- Analisis de Tendencias Paralelas
- Tendencias Mensuales en Medicos comparables
- Comparacion de Caracteristicas Iniciales: Medicos tratados vs Controles comparables
- Regresion del cambio individual
- Seleccion de Medicos
- Proyeccion de prescripcion de recetas

### El notebook *inferencia.ipynb* contiene la version consolidada:
- Carga y Validacion de Datos
- Identificacion de Marcas del Laboratorio A
- Panel Médico-Mes e Historial de visitas
- Poblacion de analisis: Ginecologia vs obstetricia
- Diferencia en Diferencias ajustada por estratos - Bootstrap
- Tendencia previa en muestra comparable
- Balance de Caracteristicas iniciales
- Pruebas placebo
- Regresion del Cambio individual
- Seleccion de Medicos sin visitas
- Proyeccion de Recetas adicionales
- Grafo causal (DAG) y supuestos
- Resumen Final



