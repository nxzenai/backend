"""NxZenAI single-origin identity gateway for the six-product client pilot."""
import hashlib, html, os, secrets, sqlite3, time
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from platform_security import LEGACY_ROLE, PRODUCTS, ROLES, PlatformStore, permissions_for
from shared.gateway_identity import HEADER, issue

PRODUCT_CONFIG={
 "docflow":("DocFlow","Streamline procurement documents with extraction, matching, approvals, and traceable evidence.",os.environ.get("NXZENAI_DOCFLOW_INTERNAL_URL","http://docflow.industrial-suite.invalid")),
 "copilot":("Industrial Copilot","Turn production data into clear KPIs, loss insights, and trackable corrective actions.",os.environ.get("NXZENAI_COPILOT_INTERNAL_URL","http://copilot.industrial-suite.invalid")),
 "inventory":("InventoryIQ","Improve stock visibility, replenishment decisions, and inventory reconciliation with data-driven insights.",os.environ.get("NXZENAI_INVENTORY_INTERNAL_URL","http://inventory.industrial-suite.invalid")),
 "quality":("QualityVision","Compare inspection evidence, surface quality issues, and support consistent human-reviewed decisions.",os.environ.get("NXZENAI_QUALITY_INTERNAL_URL","http://quality.industrial-suite.invalid")),
 "maintenance":("Predictive Maintenance","Detect equipment risks early and convert anomalies into actionable maintenance workflows.",os.environ.get("NXZENAI_MAINTENANCE_INTERNAL_URL","http://maintenance.industrial-suite.invalid")),
 "energy":("Energy Intelligence","Monitor energy usage, demand, and cost patterns to uncover operational savings.",os.environ.get("NXZENAI_ENERGY_INTERNAL_URL","http://energy.industrial-suite.invalid"))}
AUDIENCE={"docflow":"docflow","copilot":"industrial-copilot","inventory":"inventoryiq","quality":"qualityvision","maintenance":"predictive-maintenance","energy":"energy-intelligence"}
COOKIE="nxzenai_platform_session";CSRF_COOKIE="nxzenai_csrf";HOP={"connection","keep-alive","proxy-authenticate","proxy-authorization","te","trailers","transfer-encoding","upgrade","host","content-length","cookie",HEADER}
ROOT=Path(__file__).resolve().parent
PRODUCT_MARK={"docflow":"DF","copilot":"IC","inventory":"IQ","quality":"QV","maintenance":"PM","energy":"EI"}
def route_path(target):return target.partition("?")[0] or "/"
def _store(req):return req.app.state.store
def _session(req):return _store(req).session(req.cookies.get(COOKIE,""))
def _principal(s):return {"sub":s["external_sub"],"email":s["email"],"org":s["organization_id"],"role":s["role"],"legacy_role":LEGACY_ROLE[s["role"]],"permissions":permissions_for(s["role"],s["products"]),"sid":s["token_hash"][:20]}
def _require(req,roles=None):
 s=_session(req)
 if not s:raise HTTPException(401,"Sign-in required")
 if roles and s["role"] not in roles:raise HTTPException(403,"Insufficient platform permission")
 return s
def _csrf(req,s):
 supplied=req.headers.get("x-csrf-token","");cookie=req.cookies.get(CSRF_COOKIE,"")
 if not supplied or not secrets.compare_digest(supplied,cookie) or hashlib.sha256(cookie.encode()).hexdigest()!=s["csrf_hash"]:raise HTTPException(403,"Invalid CSRF token")
def _secure():return os.environ.get("NXZENAI_ENV")=="production" or os.environ.get("NXZENAI_SECURE_COOKIE")=="1"
def _can_proxy(s,product,path,method):
 permissions=set(permissions_for(s["role"],s["products"]));available=[x for x in permissions if x.startswith(product+".")]
 if method in ("GET","HEAD","OPTIONS"):return any(x.endswith(".read") for x in available)
 lowered=path.casefold()
 # Explicitly map approval routes whose resource path lacks an approval verb.
 # This keeps operators out while allowing the assigned reviewer to reach the
 # product backend's transactional maker-checker enforcement.
 if product=="inventory" and lowered.startswith("api/requisitions/") and lowered.endswith("/decision"):
  return "inventory.requisitions.approve" in permissions
 if product=="inventory" and lowered in ("api/materials/master/import","api/purchase-orders/confirmed/import"):
  return "inventory.requisitions.approve" in permissions
 if product=="quality" and lowered=="api/capture-profiles":
  return "quality.inspections.review" in permissions
 if any(x in lowered for x in ("approve","review","acknowledge")):return any(x.endswith((".approve",".review")) for x in available)
 return any(x.endswith((".create",".manage")) for x in available)
def _set_session(response,token,csrf):
 response.set_cookie(COOKIE,token,httponly=True,secure=_secure(),samesite="lax",max_age=28800,path="/");response.set_cookie(CSRF_COOKIE,csrf,httponly=False,secure=_secure(),samesite="strict",max_age=28800,path="/")

@asynccontextmanager
async def lifespan(app):
 if app.state.store is None:app.state.store=PlatformStore()
 app.state.http=httpx.AsyncClient(timeout=30,follow_redirects=False);yield;await app.state.http.aclose()
app=FastAPI(title="NxZenAI Unified Industrial Suite",lifespan=lifespan);app.state.store=None

@app.exception_handler(HTTPException)
async def browser_error(req:Request,exc:HTTPException):
 if "text/html" not in req.headers.get("accept","") or req.url.path.startswith("/api/"):return JSONResponse({"detail":exc.detail},status_code=exc.status_code,headers=exc.headers)
 if exc.status_code==401:return RedirectResponse("/login?next="+str(req.url.path),303)
 s=_session(req);title="Access denied" if exc.status_code==403 else "Page unavailable"
 body=f'<section class="card"><div class="eyebrow">{exc.status_code}</div><h1>{title}</h1><p>{html.escape(str(exc.detail))}</p><a class="button" href="/">Return to suite overview</a></section>'
 return HTMLResponse(shell(title,body,s,title),status_code=exc.status_code)

@app.middleware("http")
async def security_headers(req,call_next):
 response=await call_next(req);response.headers.update({"X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY","Referrer-Policy":"no-referrer","Permissions-Policy":"camera=(), microphone=(), geolocation=()","Content-Security-Policy":"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'","Cache-Control":"no-store"});return response

def suite_shell(s,current="",context="Industrial Suite"):
 links=[("","OV","Overview")]+[(p,PRODUCT_MARK[p],PRODUCT_CONFIG[p][0]) for p in s["products"]]
 nav=""
 for p,mark,label in links:
  active='aria-current="page"' if current==(p or "overview") else ""
  nav+=f'<a href="/{p}/" {active}><span class="nx-nav-mark">{mark}</span>{html.escape(label)}</a>' if p else f'<a href="/" {active}><span class="nx-nav-mark">{mark}</span>{label}</a>'
 admin="Team Access" if s["role"] in ("super_admin","organization_admin") else "My Access"
 team_active='aria-current="page"' if current=="team" else ""
 nav+=f'<div class="nx-nav-label" style="margin-top:20px">Access</div><a href="/team/" {team_active}><span class="nx-nav-mark">AC</span>{admin}</a>'
 return f'''<div class="nx-suite-shell"><header class="nx-shell-header"><button class="nx-mobile-menu nx-logout" data-nx-menu aria-label="Open navigation" aria-expanded="false">☰</button><a class="nx-brand" href="/" aria-label="NxZenAI Industrial Suite home"><img src="/assets/nxzenai-logo.webp" alt="NxZenAI"></a><div class="nx-header-context"><small>Industrial Suite</small><b>{html.escape(context)}</b></div><div class="nx-header-spacer"></div><div class="nx-identity"><b>{html.escape(s["email"])}</b><span>{html.escape(s["organization_id"])} · {html.escape(s["role"].replace("_"," ").title())}</span></div><button class="nx-logout" id="nx-platform-logout" type="button">Sign out</button></header><aside class="nx-shell-sidebar"><div class="nx-nav-label">Workspace</div><nav class="nx-shell-nav" aria-label="Suite navigation">{nav}</nav><div class="nx-sidebar-footer">Protected local pilot<br>Six active products · controlled access</div></aside><button class="nx-shell-overlay" data-nx-overlay aria-label="Close navigation"></button></div>'''

def shell(title,body,s=None,breadcrumb=""):
 head=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)} · NxZenAI</title><link rel="stylesheet" href="/assets/industrial-ui.css"></head>'''
 if not s:
  auth=f'''<body><div class="nx-auth"><section class="nx-auth-brand"><img src="/assets/nxzenai-logo.webp" alt="NxZenAI"><div class="nx-eyebrow">Industrial operations workspace</div><h1>Evidence-led decisions across the plant.</h1><p>One secure local workspace for procurement, production, inventory, quality, maintenance and energy operations.</p></section><main class="nx-auth-content">{body}</main></div><script src="/assets/industrial-ui.js"></script></body></html>'''
  return head+auth
 current="team" if (breadcrumb or title) in ("Team Access","My Access") else "overview" if title=="Industrial Suite" else ""
 crumb=f'<div class="nx-breadcrumbs"><a href="/">Industrial Suite</a><span aria-hidden="true">/</span><b>{html.escape(breadcrumb or title)}</b></div>'
 return head+f'''<body><div class="nx-shell">{suite_shell(s,current,breadcrumb or title)}<main class="nx-shell-main"><div class="nx-content">{crumb}{body}</div></main></div><script>const c=document.cookie.match(/(?:^|; )nxzenai_csrf=([^;]+)/);document.getElementById('nx-platform-logout')?.addEventListener('click',async()=>{{await fetch('/auth/logout',{{method:'POST',headers:{{'X-CSRF-Token':decodeURIComponent(c?.[1]||'')}}}});location='/login'}});</script><script src="/assets/industrial-ui.js"></script></body></html>'''

@app.get("/assets/industrial-ui.css")
def industrial_ui_css():return FileResponse(ROOT/"shared"/"industrial_ui.css",media_type="text/css")
@app.get("/assets/industrial-ui.js")
def industrial_ui_js():return FileResponse(ROOT/"shared"/"industrial_ui.js",media_type="text/javascript")
@app.get("/assets/nxzenai-logo.webp")
def nxzenai_logo():return FileResponse(ROOT/"brand-asset"/"nxzenai-logo.webp",media_type="image/png")
@app.get("/health")
def health():return {"status":"healthy","service":"nxzenai-gateway","active_products":6,"knowledge_assistant":"disabled"}
@app.get("/api/products")
def products(req:Request):
 s=_require(req);return {"products":[{"id":p,"name":PRODUCT_CONFIG[p][0],"url":f"/{p}/"} for p in s["products"]],"authentication":"Central local email and password"}
@app.get("/",response_class=HTMLResponse)
async def dashboard(req:Request):
 s=_session(req)
 if not s:return RedirectResponse("/login",303)
 cards=[]
 for p in s["products"]:
  name,description,url=PRODUCT_CONFIG[p];available=False
  try:available=(await req.app.state.http.get(url+"/api/health")).status_code==200
  except httpx.HTTPError:pass
  state_class="ok" if available else "warn";state="Available" if available else "Temporarily unavailable"
  cards.append(f'<article class="card nx-product-card"><div class="nx-product-icon" aria-hidden="true">{PRODUCT_MARK[p]}</div><div><div class="nx-eyebrow">Operational module</div><h2>{html.escape(name)}</h2><p>{html.escape(description)}</p><span class="pill {state_class}">{state}</span></div><a class="button nx-card-action" href="/{p}/" aria-label="Open {html.escape(name)}">Open</a></article>')
 admin="Team Access" if s["role"] in ("super_admin","organization_admin") else "My Access"
 body=f'''<section class="nx-hero"><div class="nx-eyebrow">Applied AI for industrial operations</div><h1>Good to see you. Your operations workspace is ready.</h1><p>Move between authorized workflows without leaving this secure local origin. Synthetic demonstration records remain clearly identified inside each module.</p></section><div class="nx-dashboard-layout"><section><div class="nx-page-heading"><div><div class="nx-eyebrow">Authorized workspace</div><h2>Operational products</h2><p>Service status is checked from the running local applications.</p></div></div><div class="nx-product-list">{''.join(cards) or '<div class="card"><h2>No product access assigned</h2><p>Contact your organization administrator.</p></div>'}</div></section><aside class="nx-access-panel"><section class="card"><div class="nx-eyebrow">Current access</div><h2>{html.escape(s["role"].replace("_"," ").title())}</h2><dl class="nx-meta-list"><div><dt>Organization</dt><dd>{html.escape(s["organization_id"])}</dd></div><div><dt>Products</dt><dd>{len(s["products"])}</dd></div><div><dt>Session</dt><dd>Protected</dd></div></dl><a class="button secondary" href="/team/">Open {admin}</a></section><section class="card"><div class="nx-eyebrow">Environment</div><h2>Client demonstration</h2><p>This local pilot is not an enterprise-production readiness claim. Verify evidence before operational decisions.</p></section></aside></div>'''
 return shell("Industrial Suite",body,s)
@app.get("/login",response_class=HTMLResponse)
def login(req:Request):
 if _session(req):return RedirectResponse("/",303)
 return shell("Sign in",'''<section class="card"><div class="nx-eyebrow">Secure local access</div><h1>Sign in to your workspace</h1><p>Use the email and password registered for your organization.</p><form id="loginForm"><label for="email">Email address</label><input id="email" name="email" type="email" autocomplete="username" required><label for="password">Password</label><input id="password" name="password" type="password" autocomplete="current-password" required minlength="14"><p id="error" role="alert"></p><button>Sign in</button></form><p><a href="/register">Have an invitation? Complete registration</a></p></section><script>loginForm.onsubmit=async e=>{e.preventDefault();error.textContent='';const f=new FormData(e.target),r=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:f.get('email'),password:f.get('password')})});if(r.ok)location='/';else{const d=await r.json();error.textContent=d.detail||'Sign-in failed'}}</script>''')
@app.get("/register",response_class=HTMLResponse)
def register(req:Request,invite:str=""):
 token=html.escape(invite,quote=True)
 return shell("Register",f'''<section class="card" style="max-width:560px;margin:auto"><div class="eyebrow">Invitation required</div><h1>Create your local account</h1><p>Your email must match an unexpired, single-use invitation issued by an administrator.</p><form id="registerForm"><input type="hidden" name="invite" value="{token}"><label for="email">Invited email</label><input id="email" name="email" type="email" autocomplete="username" required><label for="password">New password</label><input id="password" name="password" type="password" autocomplete="new-password" minlength="14" required><label for="confirm">Confirm password</label><input id="confirm" name="confirm" type="password" autocomplete="new-password" minlength="14" required><p class="muted">At least 14 characters with uppercase, lowercase and a number.</p><p id="error" role="alert"></p><button>Complete registration</button></form></section><script>registerForm.onsubmit=async e=>{{e.preventDefault();error.textContent='';const f=new FormData(e.target);if(f.get('password')!==f.get('confirm')){{error.textContent='Passwords do not match';return}}const r=await fetch('/api/auth/register',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{email:f.get('email'),password:f.get('password'),invite_token:f.get('invite')}})}});if(r.ok)location='/';else{{const d=await r.json();error.textContent=d.detail||'Registration failed'}}}}</script>''')
@app.get("/bootstrap",response_class=HTMLResponse)
def bootstrap_page(req:Request):
 return shell("Bootstrap",'''<section class="card" style="max-width:560px;margin:auto"><div class="eyebrow">One-time provisioning</div><h1>Provision Super Administrator</h1><p>Reserved account: bhargav@nxzenai.com. Both the server-side bootstrap token and a new password are required.</p><form id="bootstrapForm"><label for="secret">Bootstrap token</label><input id="secret" name="secret" type="password" autocomplete="off" required minlength="24"><label for="password">New password</label><input id="password" name="password" type="password" autocomplete="new-password" required minlength="14"><p id="error" role="alert"></p><button>Provision account</button></form></section><script>bootstrapForm.onsubmit=async e=>{e.preventDefault();const f=new FormData(e.target),r=await fetch('/api/auth/bootstrap',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({secret:f.get('secret'),password:f.get('password')})});if(r.ok)location='/';else{const d=await r.json();error.textContent=d.detail||'Bootstrap failed'}}</script>''')
class LoginInput(BaseModel):
 email:str=Field(min_length=3,max_length=254);password:str=Field(min_length=1,max_length=256)
class RegistrationInput(BaseModel):
 email:str=Field(min_length=3,max_length=254);password:str=Field(min_length=14,max_length=256);invite_token:str=Field(min_length=20,max_length=256)
class BootstrapInput(BaseModel):
 secret:str=Field(min_length=24,max_length=256);password:str=Field(min_length=14,max_length=256)
@app.post("/api/auth/login")
def local_login(data:LoginInput,req:Request):
 try:user=_store(req).authenticate(data.email,data.password,req.client.host if req.client else "local")
 except ValueError:raise HTTPException(401,"Invalid email or password")
 except PermissionError:raise HTTPException(401,"Invalid email or password")
 except RuntimeError as exc:raise HTTPException(429,str(exc))
 token,csrf=_store(req).create_session(user["id"]);response=JSONResponse({"email":user["email"],"role":user["role"]});_set_session(response,token,csrf);return response
@app.post("/api/auth/register")
def local_register(data:RegistrationInput,req:Request):
 try:user=_store(req).register_invited(data.email,data.password,data.invite_token)
 except ValueError as exc:raise HTTPException(422,str(exc))
 except PermissionError as exc:raise HTTPException(403,str(exc))
 token,csrf=_store(req).create_session(user["id"]);response=JSONResponse({"email":user["email"],"role":user["role"]});_set_session(response,token,csrf);return response
@app.post("/api/auth/bootstrap")
def bootstrap(data:BootstrapInput,req:Request):
 try:user=_store(req).bootstrap_super_admin(data.secret,data.password)
 except ValueError as exc:raise HTTPException(422,str(exc))
 except PermissionError as exc:raise HTTPException(403,str(exc))
 token,csrf=_store(req).create_session(user["id"]);response=JSONResponse({"email":user["email"],"role":user["role"]});_set_session(response,token,csrf);return response
@app.api_route("/auth/google",methods=["GET","POST"])
@app.api_route("/auth/callback",methods=["GET","POST"])
def oauth_retired():return JSONResponse({"detail":"Google OAuth is retired; use local authentication"},status_code=410)
@app.post("/auth/logout")
def logout(req:Request):
 s=_require(req);_csrf(req,s);_store(req).revoke(req.cookies.get(COOKIE,""));_store(req).audit(s["email"],"session.revoked",str(s["user_id"]));response=JSONResponse({"ok":True});response.delete_cookie(COOKIE,path="/");response.delete_cookie(CSRF_COOKIE,path="/");return response
@app.get("/api/auth/me")
def me(req:Request):
 s=_require(req);return {"email":s["email"],"organization":s["organization_id"],"role":s["role"],"products":s["products"],"permissions":permissions_for(s["role"],s["products"])}

class InvitationInput(BaseModel):
 email:str=Field(min_length=3,max_length=254);organization_id:str=Field(min_length=1,max_length=80);role:str;products:list[str];expiry_hours:int=Field(default=24,ge=1,le=168)
class OrganizationInput(BaseModel):
 id:str=Field(min_length=2,max_length=80,pattern=r'^[a-z0-9][a-z0-9-]*$');name:str=Field(min_length=2,max_length=120)
class UserAccessInput(BaseModel):
 role:str;status:str;products:list[str]
@app.post("/api/admin/invitations")
def invite(data:InvitationInput,req:Request):
 s=_require(req,("super_admin","organization_admin"));_csrf(req,s)
 if s["role"]=="organization_admin" and data.organization_id!=s["organization_id"]:raise HTTPException(403,"Organization administrators cannot invite users to another organization")
 if s["role"]=="organization_admin" and data.role=="organization_admin":raise HTTPException(403,"Organization administrators cannot grant an equal or higher administrative role")
 try:token=_store(req).invite(s["user_id"],data.email,data.organization_id,data.role,data.products,lifetime=data.expiry_hours*3600)
 except (ValueError,sqlite3.IntegrityError) as exc:raise HTTPException(422,str(exc))
 expires=int(time.time())+data.expiry_hours*3600
 return {"registration_url":"/register?invite="+token,"expires_at":expires,"expires_in":data.expiry_hours*3600}
@app.post("/api/admin/invitations/{invitation_id}/revoke")
def revoke_invitation(invitation_id:int,req:Request):
 s=_require(req,("super_admin","organization_admin"));_csrf(req,s)
 with _store(req).connect() as c:
  invitation=c.execute("SELECT * FROM invitations WHERE id=?",(invitation_id,)).fetchone()
  if not invitation:raise HTTPException(404,"Invitation not found")
  if s["role"]=="organization_admin" and invitation["organization_id"]!=s["organization_id"]:raise HTTPException(403,"Organization administrator scope exceeded")
  changed=c.execute("UPDATE invitations SET revoked=1 WHERE id=? AND used=0 AND revoked=0",(invitation_id,)).rowcount
 if not changed:raise HTTPException(409,"Invitation is already used or revoked")
 _store(req).audit(s["email"],"invitation.revoked",invitation["email"]);return {"id":invitation_id,"status":"revoked"}
@app.post("/api/admin/organizations")
def create_organization(data:OrganizationInput,req:Request):
 s=_require(req,("super_admin",));_csrf(req,s)
 try:
  with _store(req).connect() as c:c.execute("INSERT INTO organizations VALUES(?,?,?,?)",(data.id,data.name.strip(),"active",int(time.time())))
 except sqlite3.IntegrityError:raise HTTPException(409,"Organization already exists")
 _store(req).audit(s["email"],"organization.created",data.id);return {"id":data.id,"name":data.name.strip(),"status":"active"}
@app.put("/api/admin/users/{user_id}/access")
def update_user_access(user_id:int,data:UserAccessInput,req:Request):
 s=_require(req,("super_admin","organization_admin"));_csrf(req,s)
 if data.role not in ("organization_admin","manager","operator","reviewer","viewer") or data.status not in ("active","suspended"):raise HTTPException(422,"Invalid role or account status")
 if not data.products or any(p not in PRODUCTS for p in data.products):raise HTTPException(422,"Invalid product grants")
 with _store(req).connect() as c:
  c.execute("BEGIN IMMEDIATE");target=c.execute("SELECT * FROM users WHERE id=?",(user_id,)).fetchone()
  if not target:raise HTTPException(404,"User not found")
  if target["role"]=="super_admin" or user_id==s["user_id"]:raise HTTPException(403,"This account cannot be changed through ordinary administration")
  if s["role"]=="organization_admin" and (target["organization_id"]!=s["organization_id"] or target["role"]=="organization_admin" or data.role=="organization_admin"):raise HTTPException(403,"Organization administrator scope exceeded")
  c.execute("UPDATE users SET role=?,status=? WHERE id=?",(data.role,data.status,user_id));c.execute("DELETE FROM product_grants WHERE user_id=?",(user_id,))
  for product in sorted(set(data.products)):c.execute("INSERT INTO product_grants VALUES(?,?)",(user_id,product))
  if data.status=="suspended":c.execute("UPDATE sessions SET revoked=1 WHERE user_id=?",(user_id,))
  c.commit()
 grants=sorted(set(data.products));_store(req).audit(s["email"],"user.access.updated",f"user={user_id}; role={data.role}; status={data.status}; products={','.join(grants)}");return {"id":user_id,"role":data.role,"status":data.status,"products":grants}
@app.post("/api/admin/users/{user_id}/revoke-sessions")
def revoke_user_sessions(user_id:int,req:Request):
 s=_require(req,("super_admin","organization_admin"));_csrf(req,s)
 with _store(req).connect() as c:
  target=c.execute("SELECT * FROM users WHERE id=?",(user_id,)).fetchone()
  if not target:raise HTTPException(404,"User not found")
  if s["role"]=="organization_admin" and (target["organization_id"]!=s["organization_id"] or target["role"] in ("super_admin","organization_admin")):raise HTTPException(403,"Organization administrator scope exceeded")
  changed=c.execute("UPDATE sessions SET revoked=1 WHERE user_id=? AND revoked=0",(user_id,)).rowcount
 _store(req).audit(s["email"],"user.sessions.revoked",str(user_id));return {"user_id":user_id,"revoked_sessions":changed}
@app.get("/api/admin/overview")
def overview(req:Request):
 s=_require(req,("super_admin","organization_admin"));where="" if s["role"]=="super_admin" else " WHERE organization_id=?";args=() if not where else (s["organization_id"],)
 with _store(req).connect() as c:
  users=[]
  for row in c.execute("SELECT id,email,organization_id,role,status,created FROM users"+where+" ORDER BY email",args).fetchall():
   item=dict(row);item["products"]=[x[0] for x in c.execute("SELECT product FROM product_grants WHERE user_id=? ORDER BY product",(row["id"],))];item["active_sessions"]=c.execute("SELECT COUNT(*) FROM sessions WHERE user_id=? AND revoked=0 AND expires>?",(row["id"],int(time.time()))).fetchone()[0];last=c.execute("SELECT created FROM audit WHERE actor=? AND event='login.succeeded' ORDER BY id DESC LIMIT 1",(row["email"],)).fetchone();item["last_login"]=last[0] if last else None;users.append(item)
  orgs=[dict(x) for x in c.execute("SELECT * FROM organizations ORDER BY name")] if s["role"]=="super_admin" else [dict(x) for x in c.execute("SELECT * FROM organizations WHERE id=?",(s["organization_id"],))]
  inv_where="" if s["role"]=="super_admin" else " WHERE i.organization_id=?";invitations=[dict(x) for x in c.execute("SELECT i.id,i.email,i.organization_id,i.role,i.products,i.expires,i.used,i.revoked,i.created,u.email created_by_email FROM invitations i LEFT JOIN users u ON u.id=i.created_by"+inv_where+" ORDER BY i.id DESC LIMIT 100",args).fetchall()]
  if s["role"]=="super_admin":audits=[dict(x) for x in c.execute("SELECT actor,event,target,created FROM audit ORDER BY id DESC LIMIT 150")]
  else:
   identities=[str(x["id"]) for x in users]+[x["email"] for x in users];marks=",".join("?" for _ in identities);audits=[dict(x) for x in c.execute(f"SELECT actor,event,target,created FROM audit WHERE actor IN ({marks}) ORDER BY id DESC LIMIT 150",identities)] if identities else []
 return {"users":users,"organizations":orgs,"invitations":invitations,"audit":audits,"permission_registry":{r:{p:permissions_for(r,[p]) for p in PRODUCTS} for r in ROLES},"products":[{"id":p,"name":PRODUCT_CONFIG[p][0]} for p in PRODUCTS],"viewer":{"email":s["email"],"organization":s["organization_id"],"role":s["role"]}}

@app.get("/admin/",response_class=HTMLResponse)
def admin(req:Request):
 s=_session(req)
 if not s:return RedirectResponse("/login?next=/admin/team",303)
 if s["role"] not in ("super_admin","organization_admin"):return HTMLResponse(shell("Access denied",'<section class="card"><div class="eyebrow">Access restricted</div><h1>Administration is not assigned</h1><p>Your account can view its own access at <a href="/team/">My Access</a>, but cannot manage other users.</p></section>',s,"Access denied"),403)
 return RedirectResponse("/admin/team",303)

@app.get("/team/",response_class=HTMLResponse)
def team_alias(req:Request):
 s=_session(req)
 if not s:return RedirectResponse("/login?next=/team/",303)
 if s["role"] in ("super_admin","organization_admin"):return RedirectResponse("/admin/team",303)
 products=''.join(f'<li><a href="/{p}/">{html.escape(PRODUCT_CONFIG[p][0])}</a></li>' for p in s["products"])
 body=f'<section class="hero"><div class="eyebrow">My Access</div><h1>Your platform permissions</h1><p>Organization <b>{html.escape(s["organization_id"])}</b> · Role <b>{html.escape(s["role"].replace("_"," ").title())}</b></p></section><section class="card" style="margin-top:20px"><h2>Assigned products</h2><ul>{products or "<li>No product access assigned</li>"}</ul><p class="muted">Contact your organization administrator to request a change. This view does not expose other team members.</p></section>'
 return shell("My Access",body,s,"My Access")

TEAM_SCRIPT='''<script>
const csrf=decodeURIComponent((document.cookie.match(/(?:^|; )nxzenai_csrf=([^;]+)/)||[])[1]||'');let state={};
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const when=x=>x?new Date(x*1000).toLocaleString():'Never';
async function api(url,options={}){const r=await fetch(url,{...options,headers:{...(options.headers||{}),'X-CSRF-Token':csrf}}),d=await r.json().catch(()=>({detail:'Unexpected server response'}));if(!r.ok)throw Error(d.detail||'Request failed');return d}
function products(values=[]){return state.products.map(p=>`<label style="display:flex;gap:7px;align-items:center;margin:6px 0"><input style="width:auto;margin:0" type="checkbox" name="products" value="${p.id}" ${values.includes(p.id)?'checked':''}>${esc(p.name)}</label>`).join('')}
function inviteStatus(i){if(i.revoked)return '<span class="pill bad">Revoked</span>';if(i.used)return '<span class="pill ok">Registered</span>';if(i.expires<Math.floor(Date.now()/1000))return '<span class="pill warn">Expired</span>';return '<span class="pill">Pending</span>'}
function render(){const q=document.getElementById('memberSearch').value.toLowerCase(),role=document.getElementById('roleFilter').value;memberRows.innerHTML=state.users.filter(u=>(!q||(u.email+' '+u.organization_id).toLowerCase().includes(q))&&(!role||u.role===role)).map(u=>`<tr><td><b>${esc(u.email)}</b><br><small>#${u.id}</small></td><td>${esc(u.organization_id)}</td><td><span class="pill">${esc(u.role.replaceAll('_',' '))}</span></td><td>${u.products.map(p=>`<span class="pill">${esc(p)}</span>`).join(' ')||'None'}</td><td>${esc(u.status)}<br><small>${u.active_sessions} active session(s)</small></td><td>${when(u.last_login)}</td><td><div class="actions">${u.role==='super_admin'?'Protected Super Admin':`<button class="secondary" onclick="editUser(${u.id})">Edit access</button><button class="secondary" onclick="revokeSessions(${u.id})">Revoke sessions</button>`}</div></td></tr>`).join('')||'<tr><td colspan="7" class="empty">No members match these filters.</td></tr>';
invitationRows.innerHTML=state.invitations.map(i=>`<tr><td>${esc(i.email)}</td><td>${esc(i.organization_id)}</td><td>${esc(i.role.replaceAll('_',' '))}</td><td>${inviteStatus(i)}<br><small>Expires ${when(i.expires)}</small></td><td>${esc(i.created_by_email||'Historical administrator')}</td><td>${!i.used&&!i.revoked&&i.expires>Date.now()/1000?`<button class="danger" onclick="revokeInvite(${i.id})">Revoke</button>`:''}</td></tr>`).join('')||'<tr><td colspan="6" class="empty">No invitations issued.</td></tr>';
auditRows.innerHTML=state.audit.map(a=>`<tr><td>${when(a.created)}</td><td>${esc(a.actor)}</td><td>${esc(a.event)}</td><td>${esc(a.target)}</td></tr>`).join('')||'<tr><td colspan="4" class="empty">No administrative activity in scope.</td></tr>';
roleCards.innerHTML=Object.entries(state.permission_registry).map(([role,byProduct])=>`<article class="card"><h3>${esc(role.replaceAll('_',' '))}</h3><p>${Object.values(byProduct).flat().length} explicit permissions across assigned products.</p><details><summary>View permission registry</summary><ul>${[...new Set(Object.values(byProduct).flat().map(x=>x.split('.').slice(1).join('.')))].map(x=>`<li>${esc(x)}</li>`).join('')}</ul></details></article>`).join('');
orgRows.innerHTML=state.organizations.map(o=>`<tr><td><b>${esc(o.name)}</b><br><small>${esc(o.id)}</small></td><td>${esc(o.status)}</td><td>Dedicated service/database deployment required</td></tr>`).join('');
}
async function load(){try{state=await api('/api/admin/overview');inviteOrg.innerHTML=state.organizations.map(o=>`<option value="${esc(o.id)}">${esc(o.name)} (${esc(o.id)})</option>`).join('');inviteProducts.innerHTML=products(state.products.map(x=>x.id));if(state.viewer.role!=='super_admin')inviteRole.querySelector('option[value="organization_admin"]')?.remove();render()}catch(e){pageError.textContent=e.message}}
function editUser(id){const u=state.users.find(x=>x.id===id);editId.value=id;editEmail.textContent=u.email;editRole.value=u.role;editStatus.value=u.status;editProducts.innerHTML=products(u.products);editDialog.showModal()}
editForm.onsubmit=async e=>{e.preventDefault();try{await api('/api/admin/users/'+editId.value+'/access',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({role:editRole.value,status:editStatus.value,products:[...editProducts.querySelectorAll(':checked')].map(x=>x.value)})});editDialog.close();await load();flash.textContent='Access updated and enforced on subsequent requests.'}catch(e){editError.textContent=e.message}};
inviteForm.onsubmit=async e=>{e.preventDefault();inviteError.textContent='';try{const f=new FormData(e.target),d=await api('/api/admin/invitations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:f.get('email'),organization_id:f.get('organization_id'),role:f.get('role'),products:f.getAll('products'),expiry_hours:Number(f.get('expiry_hours'))})});inviteLink.value=location.origin+d.registration_url;inviteResult.classList.remove('hidden');await load()}catch(e){inviteError.textContent=e.message}};
async function revokeInvite(id){if(!confirm('Revoke this pending invitation?'))return;try{await api('/api/admin/invitations/'+id+'/revoke',{method:'POST'});await load()}catch(e){pageError.textContent=e.message}}
async function revokeSessions(id){if(!confirm('Revoke every active session for this account?'))return;try{await api('/api/admin/users/'+id+'/revoke-sessions',{method:'POST'});await load();flash.textContent='Sessions revoked.'}catch(e){pageError.textContent=e.message}}
copyInvite.onclick=async()=>{await navigator.clipboard.writeText(inviteLink.value);copyInvite.textContent='Copied'};memberSearch.oninput=render;roleFilter.onchange=render;load();
</script>'''

@app.get("/admin/team",response_class=HTMLResponse)
def team_admin(req:Request):
 s=_session(req)
 if not s:return RedirectResponse("/login?next=/admin/team",303)
 if s["role"] not in ("super_admin","organization_admin"):return HTMLResponse(shell("Access denied",'<section class="card"><h1>Team administration is restricted</h1><p>View your own assignments from <a href="/team/">My Access</a>.</p></section>',s,"Access denied"),403)
 body='''<div class="eyebrow">Identity and access governance</div><h1>Team Access</h1><p class="muted">Invite people, assign least-privilege roles, control product access, and review immutable administrative evidence.</p><div id="flash" class="notice" role="status">Access changes are evaluated server-side on every gateway request.</div><p id="pageError" role="alert"></p><div class="tabs"><button class="active" onclick="document.querySelectorAll('.panel').forEach(x=>x.classList.add('hidden'));membersPanel.classList.remove('hidden')">Members</button><button onclick="document.querySelectorAll('.panel').forEach(x=>x.classList.add('hidden'));invitePanel.classList.remove('hidden')">Invite</button><button onclick="document.querySelectorAll('.panel').forEach(x=>x.classList.add('hidden'));rolesPanel.classList.remove('hidden')">Roles</button><button onclick="document.querySelectorAll('.panel').forEach(x=>x.classList.add('hidden'));orgPanel.classList.remove('hidden')">Organizations</button><button onclick="document.querySelectorAll('.panel').forEach(x=>x.classList.add('hidden'));auditPanel.classList.remove('hidden')">Audit</button></div>
<section id="membersPanel" class="panel card"><div class="toolbar"><div><label for="memberSearch">Search team</label><input id="memberSearch" placeholder="Email or organization"></div><div><label for="roleFilter">Role</label><select id="roleFilter"><option value="">All roles</option><option value="super_admin">Super Admin</option><option value="organization_admin">Organization Admin</option><option>manager</option><option>operator</option><option>reviewer</option><option>viewer</option></select></div></div><div class="tablewrap"><table><thead><tr><th>Account</th><th>Organization</th><th>Role</th><th>Products</th><th>Status</th><th>Last login</th><th>Actions</th></tr></thead><tbody id="memberRows"><tr><td colspan="7" class="empty">Loading team…</td></tr></tbody></table></div></section>
<section id="invitePanel" class="panel hidden"><div class="grid two"><form id="inviteForm" class="card"><h2>Invite a team member</h2><label>Email<input name="email" type="email" autocomplete="off" required></label><label>Organization<select id="inviteOrg" name="organization_id" required></select></label><label>Role<select id="inviteRole" name="role"><option value="viewer">Viewer</option><option value="operator">Operator</option><option value="reviewer">Reviewer</option><option value="manager">Manager</option><option value="organization_admin">Organization Admin</option></select></label><label>Invitation expiry<select name="expiry_hours"><option value="8">8 hours</option><option value="24" selected>24 hours</option><option value="72">3 days</option><option value="168">7 days</option></select></label><fieldset><legend>Product access</legend><div id="inviteProducts"></div></fieldset><p id="inviteError" role="alert"></p><button>Issue secure invitation</button></form><div class="card"><h2>Out-of-band delivery</h2><p>No email service is configured. Only the issuing administrator sees the one-time URL in this browser response. Deliver it through an authenticated channel.</p><div id="inviteResult" class="hidden"><label>One-time registration URL<input id="inviteLink" readonly></label><button id="copyInvite" class="secondary">Copy link</button></div></div></div><section class="card"><h2>Invitation status</h2><div class="tablewrap"><table><thead><tr><th>Email</th><th>Organization</th><th>Role</th><th>Status</th><th>Issued by</th><th>Action</th></tr></thead><tbody id="invitationRows"></tbody></table></div></section></section>
<section id="rolesPanel" class="panel hidden"><div class="notice">Roles map to explicit permissions in the existing centralized registry. Product grants constrain the products on which those permissions apply.</div><div id="roleCards" class="grid two"></div></section>
<section id="orgPanel" class="panel hidden"><div class="notice">Organization scope controls administration. Product databases are not row-level multi-tenant: use a dedicated service/database deployment per customer organization.</div><div class="card tablewrap"><table><thead><tr><th>Organization</th><th>Status</th><th>Data boundary</th></tr></thead><tbody id="orgRows"></tbody></table></div></section>
<section id="auditPanel" class="panel hidden card"><h2>Administrative audit history</h2><p class="muted">Append-only evidence shown in reverse chronological order. It cannot be edited or deleted here.</p><div class="tablewrap"><table><thead><tr><th>When</th><th>Administrator</th><th>Event</th><th>Target</th></tr></thead><tbody id="auditRows"></tbody></table></div></section>
<dialog id="editDialog"><form method="dialog" id="editForm" class="card" style="margin:0;min-width:min(520px,90vw)"><div class="eyebrow">Edit access</div><h2 id="editEmail"></h2><input id="editId" type="hidden"><label>Role<select id="editRole"><option value="organization_admin">Organization Admin</option><option>manager</option><option>operator</option><option>reviewer</option><option>viewer</option></select></label><label>Account status<select id="editStatus"><option>active</option><option>suspended</option></select></label><fieldset><legend>Product access</legend><div id="editProducts"></div></fieldset><p id="editError" role="alert"></p><div class="actions"><button value="cancel" formmethod="dialog" class="secondary">Cancel</button><button value="default">Save access</button></div></form></dialog>'''
 return shell("Team Access",body+TEAM_SCRIPT,s,"Team Access")

def _rewrite(content,content_type,prefix,s=None):
 if not any(x in content_type for x in ("text/html","text/css","javascript")):return content
 text=content.decode("utf-8",errors="replace")
 for marker in ('"/api',"'/api",'"/static',"'/static"):text=text.replace(marker,marker[0]+prefix+marker[1:])
 text=text.replace('href="/"',f'href="{prefix}/"')
 if "text/html" in content_type and s and "<body" in text:
  product=prefix.strip("/")
  assets='<link rel="stylesheet" href="/assets/industrial-ui.css"><script defer src="/assets/industrial-ui.js"></script>'
  text=text.replace("</head>",assets+"</head>",1)
  body_start=text.find("<body");body_end=text.find(">",body_start)
  original=text[body_start:body_end+1]
  if "class=" in original:
   original=original.replace('class="','class="nx-gateway ',1)
  else:original=original[:-1]+' class="nx-gateway" data-product="'+html.escape(product)+'">'
  text=text[:body_start]+original+text[body_end+1:]
  bar=suite_shell(s,product,PRODUCT_CONFIG[product][0])
  at=text.find(">",text.find("<body"))+1;text=text[:at]+bar+text[at:]
  logout="""<script>document.getElementById('nx-platform-logout')?.addEventListener('click',async()=>{const c=document.cookie.match(/(?:^|; )nxzenai_csrf=([^;]+)/);await fetch('/auth/logout',{method:'POST',headers:{'X-CSRF-Token':decodeURIComponent(c?.[1]||'')}});location='/login'});</script>"""
  text=text.replace("</body>",logout+"</body>",1)
 return text.encode()
@app.api_route("/{product}/{path:path}",methods=["GET","POST","PUT","PATCH","DELETE","OPTIONS","HEAD"])
async def proxy(product:str,path:str,req:Request):
 if product in ("knowledge-assistant","knowledge","training-hub","training"):raise HTTPException(404,"Module is not available in this client release")
 if product not in PRODUCT_CONFIG:raise HTTPException(404,"Unknown module")
 s=_require(req)
 if product not in s["products"]:raise HTTPException(403,"This product is not assigned to your account")
 if not _can_proxy(s,product,path,req.method):raise HTTPException(403,"The assigned role does not permit this product action")
 if req.method not in ("GET","HEAD","OPTIONS"):
  origin=req.headers.get("origin","")
  expected=f"{req.url.scheme}://{req.headers.get('host','')}"
  if origin and not secrets.compare_digest(origin.rstrip("/"),expected.rstrip("/")):raise HTTPException(403,"Invalid request origin")
 target=PRODUCT_CONFIG[product][2]+"/"+path+("?"+req.url.query if req.url.query else "");headers={k:v for k,v in req.headers.items() if k.lower() not in HOP};headers[HEADER]=issue(_principal(s),AUDIENCE[product]);headers["x-forwarded-prefix"]="/"+product
 try:r=await req.app.state.http.request(req.method,target,headers=headers,content=await req.body())
 except httpx.HTTPError:raise HTTPException(502,"Product service is unavailable")
 out={k:v for k,v in r.headers.items() if k.lower() not in HOP and k.lower() not in ("set-cookie","content-security-policy","x-frame-options","content-type")};location=r.headers.get("location")
 if location:out["location"]="/login" if location.startswith("/login") else (f"/{product}/" if location=="/" else f"/{product}{location}")
 return Response(_rewrite(r.content,r.headers.get("content-type",""),"/"+product,s),status_code=r.status_code,headers=out,media_type=r.headers.get("content-type"))
