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
   is created on the fly here (accounts come from invitations; see below), and no
   password or hash is copied between systems.
4. If all checks pass, it creates the existing Industrial session cookie and CSRF
   cookie. The session cannot outlive the NxZenAI token.
5. Every later request re-checks the NxZenAI account. A suspended account, or one
   whose module was removed, gets its Industrial session revoked and receives a 401.
6. Product roles (operator, reviewer, engineer, admin, super_admin) and product
   grants still come from `industrial_users`. Every sign-in is audited as
   `login.nxzenai_sso`.

The standalone endpoints `/auth/register` and `/auth/bootstrap` return 410.
Invitations are accepted through `/auth/invitations/preview` and
`/auth/invitations/accept`; see "Giving someone access".

## Giving someone access

**By invitation (normal path).** In Team Access, invite the email with an
organization, a role and product grants. The link has the form
`https://<site>/industrial-suite/invite/accept?token=<token>`. Old
`/industrial-suite/register?invite=<token>` links redirect there with the token
intact. The acceptance page never goes through the sign-in hop
(`/industrial-suite/connect`). Its API is in `server/auth/invitations.py`:

- **No NxZenAI account for the email:** the person sets a password, which must have
  at least 14 characters with uppercase, lowercase and a number. A NxZenAI account is
  then created with that exact email, role `trainee`, no organization, and only
  the `industrial_suite` module.
- **An account already exists:** the person must sign in as that exact account. Only
  `industrial_suite` is added to `allowed_modules`. An explicit denial or an
  organization ceiling is respected.
- **Someone else is signed in:** the page says so and offers
  "Sign out and continue with invitation". The invitation is not consumed.
- **The Industrial user:** it is created, or re-activated if it is in the same
  organization, with the invitation's role and products. This happens in the same
  transaction that marks the invitation used. Super Admin is never granted by
  invitation. If the Industrial step fails, the NxZenAI change is undone.

**Manually.** Grant the **industrial_suite** module in NxZenAI User Management.
super_admin has it by default and admin does not. Then make sure an active
Industrial user exists with the same email and the right role and product grants.

## Secrets

`NXZENAI_GATEWAY_SIGNING_KEY` and `NXZENAI_INTEGRATION_KEY` are generated per
process when they are not set. Python Lab and notebook child processes never
inherit them (`app/core/execution/environment.py`). The MongoDB URI is passed to
the client directly and is never placed in the process environment.
