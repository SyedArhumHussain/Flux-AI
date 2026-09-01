# API Layer

## Health and Readiness

The process exposes a `/health` endpoint for liveness checks and a
`/ready` endpoint that additionally verifies dependent services are
reachable before a load balancer sends it traffic.

## Room Token Issuance

The API layer issues short-lived room tokens that let a caller's client
join a transport room, and forwards provider webhooks for call lifecycle
events such as connect and disconnect.

## Scope

HTTP-facing concerns live here: health checks, token issuance, and
webhooks. Anything on the conversational critical path belongs in the
orchestration graph instead, not in an HTTP route handler.
