"""Standalone local-first authentication for NxZenAI apps.

The initial password is generated randomly on first launch. Never ship an embedded
shared credential. Cookie sessions are hashed at rest in the local database.
"""
import os, sqlite3, secrets, hashlib, hmac, time
from pathlib import Path
from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from fastapi import HTTPException
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from shared.gateway_identity import AssertionError as GatewayAssertionError, authenticate_request, gateway_mode

class Credentials(BaseModel):
    username: str = Field(min_length=1,max_length=80)
    password: str = Field(min_length=8,max_length=256)

ROLES=('admin','operator','uploader','reviewer')

def require_roles(request, *allowed):
    if request.state.role not in allowed:
        raise HTTPException(403,'Insufficient permission for this operation')

def install_security(app, db_path, base):
    base=Path(base)
    credential_file=Path(os.environ.get('APP_CREDENTIAL_FILE',base/'.local_admin_credentials'))
    cookie_name='nx_'+base.name.replace('-','_')+'_session';audience=os.environ.get('NXZENAI_SERVICE_AUDIENCE',base.name)
    def conn():
        c=sqlite3.connect(db_path,timeout=15)
        c.execute('CREATE TABLE IF NOT EXISTS local_users (username TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS local_sessions (token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, expires INTEGER NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS security_events(id INTEGER PRIMARY KEY AUTOINCREMENT,actor TEXT NOT NULL,event TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
        c.commit()
        return c
    def hashed(password, salt): return hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1).hex()
    with conn() as c:
        if not c.execute('SELECT 1 FROM local_users LIMIT 1').fetchone():
            user='admin'; pwd=os.environ.get('NXZENAI_ADMIN_PASSWORD') or secrets.token_urlsafe(20)
            salt=secrets.token_hex(16)
            c.execute('INSERT INTO local_users VALUES(?,?,?,?)',(user,salt,hashed(pwd,salt),'admin'))
            c.commit()
            credential_file.write_text('Username: admin\nPassword: '+pwd+'\n')
            os.chmod(credential_file,0o600)
            print('\n[NxZenAI] First-run credentials saved to:',credential_file,flush=True)
    def identity(req):
        token=req.cookies.get(cookie_name,'')
        if not token:return None
        with conn() as c:
            row=c.execute('SELECT s.username,u.role FROM local_sessions s JOIN local_users u ON u.username=s.username WHERE s.token_hash=? AND s.expires>?',(hashlib.sha256(token.encode()).hexdigest(),int(time.time()))).fetchone()
        return {'username':row[0],'role':row[1]} if row else None
    failed_attempts={}
    def record(actor,action):
        with conn() as c:
            c.execute('INSERT INTO security_events(actor,event) VALUES(?,?)',(actor,action));c.commit()
    @app.middleware('http')
    async def guard(req:Request, call_next):
        path=req.url.path
        if gateway_mode():
            exempt=path=='/api/health' or path.startswith('/api/integration/v1/')
            if not exempt:
                try: identity_value=authenticate_request(req,audience)
                except GatewayAssertionError:return JSONResponse({'detail':'Valid gateway authentication required'},status_code=401)
                req.state.user=identity_value['sub'];req.state.email=identity_value['email'];req.state.organization=identity_value['org'];req.state.role=identity_value['legacy_role'];req.state.platform_role=identity_value['role'];req.state.permissions=tuple(identity_value['permissions'])
            if path in ('/login','/api/auth/login'):return JSONResponse({'detail':'Standalone login is disabled in unified gateway mode'},status_code=404)
            return await call_next(req)
        exempt=path=='/api/health' or path.startswith('/static/') or path.startswith('/api/integration/v1/') or path in ('/login','/api/auth/login')
        if not exempt:
            identity_value=identity(req)
            if not identity_value:
                if path=='/' and req.method=='GET':return RedirectResponse('/login',status_code=303)
                return JSONResponse({'detail':'Login required'},status_code=401)
            req.state.user=identity_value['username']
            req.state.role=identity_value['role']
            if req.method not in ('GET','HEAD','OPTIONS'):
                origin=req.headers.get('origin')
                if origin and origin!=str(req.base_url).rstrip('/'):
                    return JSONResponse({'detail':'Invalid request origin'},status_code=403)
        response=await call_next(req)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='no-referrer'
        return response
    @app.get('/login')
    async def login_page():
        from fastapi.responses import HTMLResponse
        return HTMLResponse((base/'static'/'login.html').read_text())
    @app.post('/api/auth/login')
    async def login(data:Credentials):
        with conn() as c:
            row=c.execute('SELECT salt,password_hash,role FROM local_users WHERE username=?',(data.username,)).fetchone()
        ip='local'
        now=time.time()
        failures=[t for t in failed_attempts.get(ip,[]) if now-t<300]
        if len(failures)>=10:raise HTTPException(429,'Too many sign-in attempts; retry after five minutes')
        valid=bool(row) and hmac.compare_digest(hashed(data.password,row[0]),row[1])
        if not valid:
            failed_attempts[ip]=failures+[now]
            raise HTTPException(401,'Invalid username or password')
        failed_attempts.pop(ip,None)
        token=secrets.token_urlsafe(32)
        with conn() as c:
            c.execute('INSERT INTO local_sessions VALUES(?,?,?)',(hashlib.sha256(token.encode()).hexdigest(),data.username,int(time.time())+8*3600));c.commit()
        record(data.username,'login')
        response=JSONResponse({'username':data.username,'role':row[2]})
        response.set_cookie(cookie_name,token,httponly=True,samesite='strict',secure=os.environ.get('NXZENAI_SECURE_COOKIE')=='1',max_age=8*3600,path='/')
        return response
    @app.post('/api/auth/logout')
    async def logout(req:Request):
        token=req.cookies.get(cookie_name,'')
        with conn() as c:c.execute('DELETE FROM local_sessions WHERE token_hash=?',(hashlib.sha256(token.encode()).hexdigest(),));c.commit()
        response=JSONResponse({'ok':True});response.delete_cookie(cookie_name,path='/');return response
    @app.get('/api/auth/me')
    async def me(req:Request):return {'username':req.state.user,'role':req.state.role}
    @app.get('/api/security/events')
    async def events(req:Request):
        if req.state.role!='admin':raise HTTPException(403,'Administrator only')
        with conn() as c:
            c.row_factory=sqlite3.Row
            return [dict(x) for x in c.execute('SELECT * FROM security_events ORDER BY id DESC LIMIT 100')]
    class CreateUser(BaseModel):
        username: str = Field(min_length=3,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$')
        password: str = Field(min_length=12,max_length=256)
        role: str = 'reviewer'
    @app.post('/api/auth/users')
    async def create_user(data:CreateUser,req:Request):
        if req.state.role!='admin':raise HTTPException(403,'Administrator only')
        if data.role not in ROLES or data.role=='admin':raise HTTPException(422,'Invalid role')
        salt=secrets.token_hex(16)
        try:
            with conn() as c:
                c.execute('INSERT INTO local_users VALUES(?,?,?,?)',(data.username,salt,hashed(data.password,salt),data.role))
                c.commit()
        except sqlite3.IntegrityError:raise HTTPException(409,'Username already exists')
        record(req.state.user,'created user '+data.username)
        return {'username':data.username,'role':data.role}
    @app.get('/api/auth/users')
    async def list_users(req:Request):
        if req.state.role!='admin':raise HTTPException(403,'Administrator only')
        with conn() as c:
            return [{'username':r[0],'role':r[1]} for r in c.execute('SELECT username,role FROM local_users ORDER BY username')]
    @app.get('/team')
    async def team_page(req:Request):
        from fastapi.responses import HTMLResponse
        if req.state.role!='admin':raise HTTPException(403,'Administrator only')
        return HTMLResponse((base/'static'/'team.html').read_text())
    return record
