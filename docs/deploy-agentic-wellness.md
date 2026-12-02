# FoodAI en Agentic Wellness

## Destino verificado el 1-dic-2026

- Cuenta `933629770820`, región `us-east-2`. Servicio
  `agenticwellness-cluster/agenticwellness-foodai`, tarea
  `agenticwellness-foodai:1`, una tarea sana.
- El API `agenticwellness-api:36` resuelve `FoodAi__BaseUrl` al
  ALB interno (puerto 8082). Su listener apunta a `foodai-tg`, que
  entrega al contenedor `foodai` por HTTP en el puerto 8000 y valida
  `/health`. El [health público del API][health] confirmó ambas capas.
- La imagen en uso corresponde a `ca5b91dddae268a97b76610d85a139de0ca919be`,
  construida por el [workflow anterior][old-run]. Se mantiene el repositorio
  ECR `cooppadresd-foodai` para publicación de imágenes SHA. El nombre de
  ECR no identifica el clúster ni el servicio activo.

El cambio de pipeline no mueve tráfico. El workflow valida el servicio y
la familia de tarea, registra la revisión anterior como referencia de
rollback y cambia exclusivamente la imagen del contenedor `foodai`.
La configuración de proveedor, secretos, roles y logging queda en la
definición del servicio, no en el repositorio.

## Primera ejecución y rollback

1. El responsable de AWS debe confirmar que el rol OIDC
   `cooppadresd-gha-foodai` puede describir y actualizar
   `arn:aws:ecs:us-east-2:933629770820:service/agenticwellness-cluster/agenticwellness-foodai`.
   El addendum y la política administrada consultados el 1-dic todavía no
   incluyen ese servicio. No fusionar a `dev` mientras falte este permiso,
   porque el merge dispara el pipeline. No ampliar permisos a otros servicios.
2. Guardar la revisión activa y comprobar que el ALB siga apuntando a
   `foodai-tg`. Integrar el workflow y guardar el enlace al run exitoso,
   la nueva revisión y el resultado de `/health`.
3. Con un usuario de QA autorizado, desde la app enviar una foto de
   comida de prueba sin personas ni datos privados. Verificar que el API
   devuelve un análisis válido desde el destino observado. Registrar solo
   el resultado, fecha y metadatos de correlación, no el token ni la foto.
   Salud y despliegue solos no prueban el análisis funcional.
4. Si falla la nueva revisión, volver en ECS a la revisión registrada
   en «Verificar destino ECS actual» para el mismo servicio. Validar
   estabilidad, health y análisis de prueba. No cambiar ALB, DNS ni el
   clúster legado para revertir una imagen.

[KAN-181][jira] conserva el resultado de las comprobaciones y del rollout.

[jira]: https://diomedescerda.atlassian.net/browse/KAN-181
[health]: https://erp.agenticwellness.ai/api/v1/foodai/health
[old-run]: https://github.com/diomedescerda/food-ai-service/actions/runs/45691868567
