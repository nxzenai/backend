"""Local-only authentication shared by independently deployed suite modules."""
import hashlib, hmac, os, secrets, time
from pathlib import Path
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from shared.gateway_identity import AssertionError as GatewayAssertionError, authenticate_request, gateway_mode
from shared.storage import DuplicateKeyError, StorageUnavailable, get_database, register_indexes
from shared.storage.local_auth import LocalAuthStore

ROLES=('admin','operator','uploader','reviewer')
class Credentials(BaseModel):
 username:str=Field(min_length=1,max_length=80)
 password:str=Field(min_length=8,max_length=256)

def require_roles(request,*allowed):
 if request.state.role not in allowed:raise HTTPException(403,'Insufficient permission for this operation')

def install_security(app,store,base,roles=ROLES):
 if not hasattr(store,'prefix'):  # a SQLite path: the disabled modules keep their SQLite storage
  from shared.auth_sqlite import install_security as install_sqlite_security
  return install_sqlite_security(app,store,base,roles)
 """store: the product's shared.storage.Store."""
 base=Path(base);credential_file=Path(os.environ.get('APP_CREDENTIAL_FILE',base/'.local_admin_credentials'));cookie='nx_'+base.name.replace('-','_')+'_session';audience=os.environ.get('NXZENAI_SERVICE_AUDIENCE',base.name)
 auth=LocalAuthStore(store)
 def hashed(password,salt):return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1).hex()
 def first_run_admin(db):
  if not auth.has_users():
   password=os.environ.get('NXZENAI_ADMIN_PASSWORD') or secrets.token_urlsafe(20);salt=secrets.token_hex(16)
   auth.add_user('admin',salt,hashed(password,salt),'admin')
   credential_file.write_text('Username: admin\nPassword: '+password+'\n');os.chmod(credential_file,0o600)
 register_indexes(store.prefix+':first_run_admin',first_run_admin)
 # Standalone runs create the first admin at startup, as before; inside the backend the
 # MongoDB connection opens after import, so it then happens on first use instead.
 try:get_database()
 except StorageUnavailable:pass
 def identity(req):
  token=req.cookies.get(cookie,'')
  if not token:return None
  return auth.identity(hashlib.sha256(token.encode()).hexdigest(),int(time.time()))
 def record(actor,event):auth.record(actor,event)
 failed=[]
 @app.middleware('http')
 async def guard(req:Request,call_next):
  if gateway_mode():
   exempt=req.url.path=='/api/health' or req.url.path.startswith('/api/integration/v1/')
   if not exempt:
    try:who=authenticate_request(req,audience)
    except GatewayAssertionError:return JSONResponse({'detail':'Valid gateway authentication required'},401)
    req.state.user=who['sub'];req.state.email=who['email'];req.state.organization=who['org'];req.state.role=who['legacy_role'];req.state.platform_role=who['role'];req.state.permissions=tuple(who['permissions'])
   if req.url.path in ('/login','/api/auth/login'):return JSONResponse({'detail':'Standalone login is disabled in unified gateway mode'},404)
   return await call_next(req)
  exempt=req.url.path=='/api/health' or req.url.path.startswith('/static/') or req.url.path in ('/login','/api/auth/login')
  if not exempt:
   who=identity(req)
   if not who:
    if req.url.path=='/' and req.method=='GET':return RedirectResponse('/login',303)
    return JSONResponse({'detail':'Login required'},401)
   req.state.user=who['username'];req.state.role=who['role']
   if req.method not in ('GET','HEAD','OPTIONS'):
    origin=req.headers.get('origin')
    if origin and origin!=str(req.base_url).rstrip('/'):return JSONResponse({'detail':'Invalid request origin'},403)
  response=await call_next(req)
  for key,value in {'X-Content-Type-Options':'nosniff','X-Frame-Options':'DENY','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' blob: data:"}.items():response.headers[key]=value
  return response
 @app.get('/login')
 def login_page():return HTMLResponse((base/'static/login.html').read_text())
 @app.post('/api/auth/login')
 def login(data:Credentials):
  now=time.time();failed[:]=[x for x in failed if now-x<300]
  if len(failed)>=10:raise HTTPException(429,'Too many sign-in attempts; retry after five minutes')
  user=auth.user(data.username);row=(user['salt'],user['password_hash'],user['role']) if user else None
  if not row or not hmac.compare_digest(hashed(data.password,row[0]),row[1]):failed.append(now);raise HTTPException(401,'Invalid username or password')
  token=secrets.token_urlsafe(32)
  auth.add_session(hashlib.sha256(token.encode()).hexdigest(),data.username,int(now)+28800)
  record(data.username,'login');response=JSONResponse({'username':data.username,'role':row[2]});response.set_cookie(cookie,token,httponly=True,samesite='strict',secure=os.environ.get('NXZENAI_SECURE_COOKIE')=='1',max_age=28800,path='/');return response
 @app.post('/api/auth/logout')
 def logout(req:Request):
  auth.delete_session(hashlib.sha256(req.cookies.get(cookie,'').encode()).hexdigest())
  response=JSONResponse({'ok':True});response.delete_cookie(cookie,path='/');return response
 @app.get('/api/auth/me')
 def me(req:Request):return {'username':req.state.user,'role':req.state.role}
 class NewUser(BaseModel):
  username:str=Field(min_length=3,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$')
  password:str=Field(min_length=12,max_length=256)
  role:str='reviewer'
 @app.post('/api/auth/users')
 def create_user(data:NewUser,req:Request):
  require_roles(req,'admin')
  if data.role not in roles or data.role=='admin':raise HTTPException(422,'Invalid role')
  salt=secrets.token_hex(16)
  try:auth.add_user(data.username,salt,hashed(data.password,salt),data.role)
  except DuplicateKeyError:raise HTTPException(409,'Username already exists')
  record(req.state.user,'created user '+data.username);return {'username':data.username,'role':data.role}
 @app.get('/api/auth/users')
 def users(req:Request):
  require_roles(req,'admin')
  return [{'username':x['username'],'role':x['role']} for x in auth.users()]
 return record
