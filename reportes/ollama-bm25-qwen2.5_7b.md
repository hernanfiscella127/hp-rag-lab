# Evaluación — modo `bm25`, generador `qwen2.5:7b`, k = 4

33 preguntas (27 con respuesta en el corpus).

| Métrica | Valor |
|---|---|
| hit@k | 1.0 |
| mrr | 0.963 |
| top1 | 0.926 |
| abstencion_correcta | 1.0 |
| responde_respondibles | 1.0 |
| se_niega_sin_datos | 1.0 |
| citas_validas | 1.0 |
| cita_al_esperado | 1.0 |
| claves | 0.889 |
| ms_mediana | 3120.6 |

## Por pregunta

| id | rango | abstuvo | citas ok | claves | fiel | respuesta |
|---|---|---|---|---|---|---|
| hp-que-es | 1 | no | sí | 1.0 |  | La hipertensión pulmonar es una enfermedad grave que afecta los vasos sanguíneos de los pulmones, ocasionando que la presión arterial en ellos sea más alta de l |
| hp-sintomas | 1 | no | sí | 1.0 |  | Los síntomas de la hipertensión pulmonar pueden incluir problemas para respirar, presión o dolor de pecho, mareos que pueden provocar desmayo, fatiga, hinchazón |
| hp-causas | 1 | no | sí | 1.0 |  | La hipertensión pulmonar puede ser causada por diversas enfermedades, incluyendo enfermedades cardíacas como la insuficiencia cardíaca del lado izquierdo y la e |
| hp-diagnostico | 1 | no | sí | 0.0 |  | Para diagnosticar la hipertensión pulmonar, se realizan varios estudios que incluyen análisis de sangre, pruebas de imágenes del corazón y pruebas de imágenes p |
| hp-tratamiento | 1 | no | sí | 1.0 |  | Los tratamientos para la hipertensión pulmonar pueden incluir cambios en el estilo de vida, como una alimentación sana y actividad física regular [1]. También s |
| hp-sexo | 2 | no | sí | 1.0 |  | Según el fragmento [2], la hipertensión pulmonar es más común en mujeres que en hombres. |
| hp-edad | 1 | no | sí | 1.0 |  | Se suele diagnosticar la hipertensión pulmonar entre los 30 y 60 años de edad [1]. |
| hp-complicaciones | 2 | no | sí | 1.0 |  | La hipertensión pulmonar puede causar varios problemas serios si empeora, como anemia, arritmias, coágulos de sangre en las arterias pulmonares, sangrado en los |
| tep-que-es | 1 | no | sí | 1.0 |  | Una embolia pulmonar es un bloqueo súbito de una arteria pulmonar, generalmente causado por un coágulo de sangre que se desprende y viaja por el torrente sanguí |
| tep-tratamiento | 1 | no | sí | 0.0 |  | El tratamiento para una embolia pulmonar implica romper los coágulos y prevenir la formación de nuevos coágulos. Las opciones de tratamiento incluyen medicament |
| tvp-sintomas | 1 | no | sí | 1.0 |  | Los síntomas comunes de una trombosis venosa profunda incluyen calor y dolor por encima de la vena, dolor o inflamación en la parte del cuerpo afectada, y enroj |
| tvp-viaje | 1 | no | sí | 1.0 |  | Es recomendable mover las piernas cuando se está sentado por mucho tiempo, como en viajes largos, para reducir el riesgo de trombosis venosa profunda [4]. Ademá |
| anticoag-efectos | 1 | no | sí | 1.0 |  | Los efectos secundarios más comunes de los anticoagulantes incluyen sangrado, malestar estomacal, náuseas y diarrea [1]. Otros posibles efectos secundarios pued |
| o2-riesgos | 1 | no | sí | 1.0 |  | El uso de oxígeno en casa puede causar efectos secundarios como nariz seca o con sangre, cansancio y dolores de cabeza durante las mañanas [1]. Además, el oxíge |
| o2-quien | 1 | no | sí | 1.0 |  | Usted puede necesitar terapia con oxígeno si tiene una afección que causa niveles bajos de oxígeno en la sangre, como enfermedad pulmonar obstructiva crónica (E |
| rehab-que-es | 1 | no | sí | 1.0 |  | La rehabilitación pulmonar es un programa para personas que tienen problemas respiratorios crónicos. Su objetivo es ayudar a mejorar la capacidad de realizar ta |
| trasplante-indicaciones | 1 | no | sí | 1.0 |  | El trasplante de pulmón puede recomendarse si se presenta una enfermedad que no puede controlarse de otro modo, como la EPOC [1], la fibrosis quística, la fibro |
| trasplante-complicaciones | 1 | no | sí | 1.0 |  | Las complicaciones del trasplante de pulmón incluyen rechazo del pulmón trasplantado e infecciones, según se indica en el fragmento [1]. |
| fpi-que-es | 1 | no | sí | 1.0 |  | La fibrosis pulmonar idiopática es una afección en la que el tejido profundo de los pulmones se cicatrizan, volviéndose grueso y duro, lo que dificulta la recup |
| apnea-diagnostico | 1 | no | sí | 1.0 |  | El diagnóstico de la apnea del sueño se basa en la historia médica y familiar de la persona, un examen físico y en los resultados de un examen del sueño [2]. |
| apnea-riesgo | 1 | no | sí | 1.0 |  | Las personas que tienen más riesgo de apnea del sueño son hombres, personas con sobrepeso, con historia familiar del trastorno y aquellas que tienen pequeñas ví |
| ccd-que-es | 1 | no | sí | 1.0 |  | Un cateterismo cardíaco es un procedimiento médico que se utiliza para diagnosticar y tratar algunas enfermedades cardíacas. Durante el procedimiento, el profes |
| esclero-pulmon | 1 | no | sí | 1.0 |  | Sí, la esclerodermia puede afectar los pulmones. En particular, la esclerodermia sistémica, que es un tipo más grave de la enfermedad, puede causar daño en los  |
| ic-causas | 1 | no | sí | 1.0 |  | La insuficiencia cardíaca puede comenzar repentinamente después de que una afección médica o una lesión dañen el músculo cardíaco, pero en la mayoría de los cas |
| eco-fetal | 1 | no | sí | 1.0 |  | Se realiza un ecocardiograma fetal entre las semanas 18 y 22 de embarazo [1]. |
| enfisema-que-es | 1 | no | sí | 0.0 |  | El enfisema es una enfermedad que afecta los pulmones, causada por una larga exposición a irritantes que dañan los pulmones y las vías respiratorias, siendo el  |
| valvulas | 1 | no | sí | 1.0 |  | El corazón tiene cuatro válvulas, las tricúspide, pulmonar, mitral y aórtica [1]. |
| sin-dosis-sildenafil (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
| sin-papm (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
| sin-bosentan-precio (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
| sin-sotatercept (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
| sin-horario (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
| sin-rvp (sin datos) | — | sí |  |  |  | No encuentro esa información en los documentos disponibles. |
