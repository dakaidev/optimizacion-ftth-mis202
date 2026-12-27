# FTTH Upina — revisión mayor MIS202
Autores: Klisman Fuentes Fuentes y David Ronaldo Quispe Chagua.

Python 3.13.5 (entorno de prueba); instalar con `python -m pip install -r requirements.txt`.
Ejecutar desde el directorio extraído, en este orden:

```sh
python experimento.py
python ampliacion.py
python ajuste.py
python graficos.py
```

El programa escribe en resultados/ y figuras/. Las semillas principales son 0–29; presupuesto adicional 30–39; robustez 100–119; calibración 901–903 y TPE 42. Las mediciones de tiempo varían entre equipos. El modelo usa asignación capacitada exacta por expansión de puertos; verifica con HiGHS en cuatro instancias y usa NSGA-II propio (no pymoo). Los metros son distancias rectas, no tendido real. Las capacidades libres son hipotéticas y las expansiones sintéticas. No se estiman beneficios netos ni se certifica factibilidad óptica.

## Paquete público
No contiene las ubicaciones observadas ni las asignaciones individuales. `resultados_articulo/` y `figuras_articulo/` contienen únicamente estadísticas experimentales no individualizadas de la revisión mayor. Para ejecutar una demostración independiente, copie `datos_demo.json` a `datos_privados.json` antes de ejecutar los comandos. La geometría demo es ficticia e independiente; las etiquetas R47/R47-tension se conservan por compatibilidad, pero en la demo no representan observaciones reales. Sus resultados serán diferentes de los publicados. Los comandos escriben en carpetas nuevas, sin sobrescribir las estadísticas del artículo.
Para reproducir exactamente el estudio se requiere el archivo privado, solo mediante acceso autorizado. No subirlo a GitHub. Tampoco subir el CSV original ni el Colab privado. La autorización para publicar código no implica autorización para divulgar datos personales.
