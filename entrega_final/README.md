# DMDc en los accesos de la intersección de Puente Aranda (Bogotá)

Proyecto de la asignatura Metodología de la Investigación, Universidad Distrital Francisco José de Caldas.
Autores: Steven Navarro Parrales y Santiago Andrés Guarín Rojas.

El notebook `resultados_dmdc_puente_aranda.ipynb` aplica DMD y DMDc a las velocidades Bitcarrier de noviembre de 2022 en 21 tramos que rodean la intersección. Reproduce todas las cifras y figuras del reporte de resultados.

## Cómo ejecutarlo

1. Instalar dependencias: `pip install -r requirements.txt`
2. Descargar el CSV *Velocidades Bitcarrier Noviembre 2022* del portal de datos abiertos de la Secretaría Distrital de Movilidad (https://datos.movilidadbogota.gov.co). Pesa unos 300 MB y no está en el repositorio.
3. Guardarlo en `data_raw/` con el nombre `Velocidades_Bitcarrier_Noviembre_2022_-1549812712290886395.csv`, o cambiar la variable `CSV` en la primera celda de código.
4. Ejecutar todas las celdas (Kernel → Restart & Run All). La primera ejecución crea `data_raw/nov2022.parquet` para acelerar las siguientes.

Salidas: `figuras/` (PNG de las figuras del reporte) y `metricas.json` (todas las cifras).

## Contenido

| Archivo | Qué es |
|---|---|
| `resultados_dmdc_puente_aranda.ipynb` | Notebook final, ya ejecutado |
| `metricas.json` | Métricas de la última ejecución |
| `figuras/` | Figuras generadas por el notebook |
| `requirements.txt` | Dependencias |

## Alcance

Los datos de 2022 son anteriores a la obra de la Nueva Calle 13 (septiembre de 2025). Por eso la entrada de control es el calendario y no las restricciones de obra: el notebook valida el procedimiento, pero no estima el efecto de las obras.
