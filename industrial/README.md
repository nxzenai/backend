# Industrial Suite (integrated)

The Industrial Suite (DocFlow, Industrial Copilot, InventoryIQ, QualityVision,
Predictive Maintenance, Energy Intelligence) runs inside the NxZenAI backend. It is
mounted at `/api/industrial` (`app/main.py`) and has no separate process or port.

## Layout

| Path | Origin |
| --- | --- |
| `suite/` | Copied unchanged from `NxZenAI_Industrial_Suite/` (`portal.py`, `platform_security.py`, `shared/`, the six product folders, `brand-asset/`). Product business logic lives here. |
| `server/` | Copied from `NxZenAI_Industrial_Suite/backend/app`. The only change in most files is renaming the imports from `app.` to `industrial.server.`. |
| `server/core/config.py` | Rewritten. Settings come from the NxZenAI backend, and no `.env` file is read. |
| `server/main.py` | Rewritten as `build_app(settings)`, a Starlette sub-app with the NxZenAI identity middleware. |
| `server/auth/nxzenai.py` | New. The NxZenAI single-sign-on adapter. |
| `runtime.py` | New. Connects to MongoDB and starts the product hosts from the NxZenAI lifespan, retrying until ready. |

The standalone folder `NxZenAI_Industrial_Suite/` is kept as the reference copy.
Knowledge Assistant and Training Hub stay disabled.

## Data

The suite uses the same MongoDB cluster as NxZenAI (`MONGODB_URI`) but its own
database, `INDUSTRIAL_DB` (default `industrial_suite`). The backend refuses to start
if `INDUSTRIAL_DB` is the same as `STUDIO_DB`, `LEADS_DB` or `AUDIT_DB`. Industrial
collections are never written to the Studio database, or the other way round.

## Sign-in

There is no Industrial sign-in screen.

1. The NxZenAI frontend calls `POST /api/industrial/auth/nxzenai-session` with the
   user's NxZenAI Bearer token.
2. The adapter validates the token and calls NxZenAI `authorize_user`. That checks
   account status, the access window, the organization, and the new
   `industrial_suite` module.
3. It then looks up an active `industrial_users` row with the same email. No user
   is created on the fly, and no password or hash is copied between systems.
4. If all checks pass, it creates the existing Industrial session cookie and CSRF
   cookie. The session cannot outlive the NxZenAI token.
5. Every later request re-checks the NxZenAI account. A suspended account, or one
   whose module was removed, gets its Industrial session revoked and receives a 401.
6. Product roles (operator, reviewer, engineer, admin, super_admin) and product
   grants still come from `industrial_users`. Every sign-in is audited as
   `login.nxzenai_sso`.

The standalone endpoints `/auth/login`, `/auth/register` and `/auth/bootstrap`
return 410.

## Giving someone access

1. In NxZenAI User Management, grant the **industrial_suite** module.
   super_admin has it by default. admin does not.
2. Make sure an active Industrial user exists with the same email and the right
   role and product grants.

## Secrets

`NXZENAI_GATEWAY_SIGNING_KEY` and `NXZENAI_INTEGRATION_KEY` are generated per
process when they are not set. Python Lab and notebook child processes never
inherit them (`app/core/execution/environment.py`). The MongoDB URI is passed to
the client directly and is never placed in the process environment.
