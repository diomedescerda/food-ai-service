# FoodAI en Agentic Wellness

Ticket: [AWA-174][awa-174] (antes KAN-181 en el Jira anterior).

## Decisión

El destino aprobado de FoodAI es el clúster de Agentic Wellness. El
workflow `deploy-foodai.yml` de `dev` apunta a ese mismo destino
(`agenticwellness-cluster/agenticwellness-foodai`), que es el servicio al que
ya llegaba el tráfico de producción. **No se movió tráfico**: se alineó el
pipeline con el destino real, que antes seguía apuntando a
`cooppadresd-cluster/cooppadresd-foodai`.

El clúster legado `cooppadresd-cluster` no se apagó ni se modificó. La
verificación cubrió la ruta del API de Agentic Wellness; no se inventariaron
otros posibles consumidores del servicio legado, así que no debe apagarse sin
esa comprobación.

## Destino verificado

- Cuenta `933629770820`, región `us-east-2`. Servicio
  `agenticwellness-cluster/agenticwellness-foodai`, contenedor `foodai`.
- El API `agenticwellness-api:36` resuelve `FoodAi__BaseUrl` al
  ALB interno (puerto 8082). Su listener apunta a `foodai-tg`, que
  entrega al contenedor `foodai` por HTTP en el puerto 8000 y valida
  `/health`. El [health público del API][health] confirma ambas capas.
- Se mantiene el repositorio ECR `cooppadresd-foodai` para publicar las
  imágenes por SHA. El nombre de ECR no identifica el clúster ni el
  servicio activo.
- Responsable del pipeline: quien mantiene este repositorio. Los permisos
  IAM los administra el responsable de AWS.

El workflow valida el servicio y la familia de tarea, registra la revisión
anterior como referencia de rollback y cambia exclusivamente la imagen del
contenedor `foodai`. La configuración de proveedor, secretos, roles y logging
queda en la definición del servicio, no en el repositorio.

## Registro de la primera ejecución

| Elemento | Valor |
| --- | --- |
| Cambio | [PR #2][pr] (merge `83c46db`) |
| Deploy | [Run 46962819076][run] — success, 2-dic-2026 20:23 UTC |
| Revisión anterior (rollback) | `agenticwellness-foodai:1`, imagen `ca5b91dddae268a97b76610d85a139de0ca919be` |
| Revisión nueva | `agenticwellness-foodai:2`, imagen `83c46db…`, rollout COMPLETED 1/1 |
| Permiso del rol OIDC | Política inline `cooppadresd-foodai-deploy-addendum` en `cooppadresd-gha-foodai`, limitada a `service/agenticwellness-cluster/agenticwellness-foodai` |
| Health | `{"backend":"healthy","foodAI":"healthy"}` en el [health público][health] |
| Prueba funcional | [Comentario en AWA-174][evidence]: `POST /api/v1/foodai/analyze?language=es` con `tests/assets/banana.jpg` y una cuenta QA, 3-dic-2026 20:08 UTC, HTTP 200, estado `completed`, banano al 95 % de confianza, 120 g, 106,8 kcal. No se guardó ninguna comida. |

La prueba cubrió la API de producción de la app, que es lo que confirma que la
aplicación llama al servicio esperado y recibe una respuesta válida.

## Rollback

1. Registrar la revisión activa y comprobar que el ALB siga apuntando a
   `foodai-tg`. El paso «Verificar destino ECS actual» del workflow la imprime
   como «Revisión anterior para rollback».
2. Si la nueva revisión falla, volver en ECS a esa revisión para el mismo
   servicio (`agenticwellness-foodai:1` en la primera ejecución):

   ```bash
   aws ecs update-service --region us-east-2 \
     --cluster agenticwellness-cluster --service agenticwellness-foodai \
     --task-definition agenticwellness-foodai:1
   ```

3. Validar estabilidad (rollout 1/1), `/health` y un análisis de prueba. No
   cambiar ALB, DNS ni el clúster legado para revertir una imagen.

## Prueba funcional en futuros despliegues

Con un usuario de QA autorizado, enviar una foto de comida de prueba sin
personas ni datos privados y verificar que el API devuelve un análisis
válido desde el destino observado. Registrar solo el resultado, fecha y
metadatos de correlación, no el token ni la foto. Salud y despliegue solos
no prueban el análisis funcional.

[awa-174]: https://fyatech.atlassian.net/browse/AWA-174
[health]: https://erp.agenticwellness.ai/api/v1/foodai/health
[pr]: https://github.com/diomedescerda/food-ai-service/pull/2
[run]: https://github.com/diomedescerda/food-ai-service/actions/runs/46962819076
[evidence]: https://fyatech.atlassian.net/browse/AWA-174?focusedCommentId=10827
