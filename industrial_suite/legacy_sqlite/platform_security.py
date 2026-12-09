"""Central local identity, memory-hard passwords, sessions, invitations and RBAC."""
import hashlib,hmac,json,os,secrets,sqlite3,time
from pathlib import Path

PRODUCTS=("docflow","copilot","inventory","quality","maintenance","energy")
ROLES=("super_admin","organization_admin","manager","operator","reviewer","viewer")
LEGACY_ROLE={"super_admin":"admin","organization_admin":"admin","manager":"reviewer","operator":"operator","reviewer":"reviewer","viewer":"viewer"}
PRODUCT_ACTIONS={
 "docflow":("documents.read","documents.create","documents.approve","exports.read"),
 "copilot":("production.read","production.create","actions.manage","exports.read"),
 "inventory":("stock.read","movements.create","requisitions.approve","exports.read"),
 "quality":("inspections.read","inspections.create","inspections.review","exports.read"),
 "maintenance":("equipment.read","readings.create","workorders.manage","alerts.review","exports.read"),
 "energy":("meters.read","readings.create","actions.manage","alerts.review","exports.read")}
ROLE_ACTIONS={"super_admin":"all","organization_admin":"all","manager":("read","review","approve","exports"),"operator":("read","create","manage","exports"),"reviewer":("read","review","approve","exports"),"viewer":("read",)}
PASSWORD_SCHEME="scrypt-v1";SCRYPT_N=32768;SCRYPT_R=8;SCRYPT_P=1;SCRYPT_DKLEN=32

def permissions_for(role,products):
 allowed=ROLE_ACTIONS[role];result=[]
 for product in products:
  for action in PRODUCT_ACTIONS[product]:
   verb=action.rsplit(".",1)[-1]
   if allowed=="all" or any(x in verb for x in allowed):result.append(f"{product}.{action}")
 return sorted(result)
def _hash(value):return hashlib.sha256(value.encode()).hexdigest()
def normalize_email(value):
 email=value.strip().casefold()
 if len(email)>254 or "@" not in email or email.startswith("@") or email.endswith("@"):raise ValueError("Invalid email address")
 return email
def validate_password(password):
 if len(password)<14 or len(password)>256:raise ValueError("Password must contain 14 to 256 characters")
 if not(any(c.islower() for c in password) and any(c.isupper() for c in password) and any(c.isdigit() for c in password)):raise ValueError("Password must contain uppercase, lowercase and numeric characters")
def password_record(password,salt=None):
 validate_password(password);salt_bytes=bytes.fromhex(salt) if salt else secrets.token_bytes(16)
 digest=hashlib.scrypt(password.encode(),salt=salt_bytes,n=SCRYPT_N,r=SCRYPT_R,p=SCRYPT_P,dklen=SCRYPT_DKLEN,maxmem=64*1024*1024)
 return PASSWORD_SCHEME,salt_bytes.hex(),digest.hex()
def verify_password(password,scheme,salt,digest):
 if scheme!=PASSWORD_SCHEME or not salt or not digest:return False
 try:actual=hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=SCRYPT_N,r=SCRYPT_R,p=SCRYPT_P,dklen=SCRYPT_DKLEN,maxmem=64*1024*1024).hex()
 except (ValueError,TypeError):return False
 return hmac.compare_digest(actual,digest)

class PlatformStore:
 def __init__(self,path=None):
  self.path=Path(path or os.environ.get("NXZENAI_PLATFORM_DB",Path(__file__).with_name("platform.db")));self.path.parent.mkdir(parents=True,exist_ok=True);self._migrate()
 def connect(self):
  c=sqlite3.connect(self.path,timeout=15);c.row_factory=sqlite3.Row;c.execute("PRAGMA foreign_keys=ON");return c
 def _migrate(self):
  with self.connect() as c:
   c.executescript("""
   CREATE TABLE IF NOT EXISTS organizations(id TEXT PRIMARY KEY,name TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'active',created INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,external_sub TEXT UNIQUE NOT NULL,email TEXT UNIQUE NOT NULL,organization_id TEXT NOT NULL,role TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'active',created INTEGER NOT NULL,FOREIGN KEY(organization_id) REFERENCES organizations(id));
   CREATE TABLE IF NOT EXISTS product_grants(user_id INTEGER NOT NULL,product TEXT NOT NULL,PRIMARY KEY(user_id,product));
   CREATE TABLE IF NOT EXISTS invitations(id INTEGER PRIMARY KEY,email TEXT NOT NULL,organization_id TEXT NOT NULL,role TEXT NOT NULL,products TEXT NOT NULL,token_hash TEXT UNIQUE NOT NULL,expires INTEGER NOT NULL,used INTEGER NOT NULL DEFAULT 0,created_by INTEGER NOT NULL,created INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY,user_id INTEGER NOT NULL,csrf_hash TEXT NOT NULL,expires INTEGER NOT NULL,revoked INTEGER NOT NULL DEFAULT 0,created INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS oauth_transactions(state_hash TEXT PRIMARY KEY,nonce TEXT NOT NULL,verifier TEXT NOT NULL,flow TEXT NOT NULL,invite_token TEXT,expires INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS bootstrap_pending(token_hash TEXT PRIMARY KEY,identity_json TEXT NOT NULL,expires INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,actor TEXT NOT NULL,event TEXT NOT NULL,target TEXT,created INTEGER NOT NULL);
   CREATE TABLE IF NOT EXISTS schema_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
   CREATE TABLE IF NOT EXISTS login_limits(subject_hash TEXT PRIMARY KEY,attempts INTEGER NOT NULL,window_start INTEGER NOT NULL,blocked_until INTEGER NOT NULL);
   """)
   user_columns={x[1] for x in c.execute("PRAGMA table_info(users)")}
   for name,definition in (("auth_source","TEXT NOT NULL DEFAULT 'oauth'"),("password_scheme","TEXT"),("password_salt","TEXT"),("password_hash","TEXT"),("password_changed","INTEGER"),("auth_epoch","INTEGER NOT NULL DEFAULT 0")):
    if name not in user_columns:c.execute(f"ALTER TABLE users ADD COLUMN {name} {definition}")
   session_columns={x[1] for x in c.execute("PRAGMA table_info(sessions)")}
   if "auth_epoch" not in session_columns:c.execute("ALTER TABLE sessions ADD COLUMN auth_epoch INTEGER NOT NULL DEFAULT -1")
   invitation_columns={x[1] for x in c.execute("PRAGMA table_info(invitations)")}
   if "revoked" not in invitation_columns:c.execute("ALTER TABLE invitations ADD COLUMN revoked INTEGER NOT NULL DEFAULT 0")
   c.execute("CREATE INDEX IF NOT EXISTS idx_invitations_org_created ON invitations(organization_id,created DESC)")
   c.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON audit(created DESC)")
   if not c.execute("SELECT 1 FROM schema_meta WHERE key='local_auth_v1'").fetchone():
    c.execute("UPDATE sessions SET revoked=1");c.execute("INSERT INTO schema_meta VALUES('local_auth_v1',?)",(str(int(time.time())),));c.execute("INSERT INTO audit(actor,event,target,created) VALUES('system','local_auth.migrated','legacy sessions revoked',?)",(int(time.time()),))
 def audit(self,actor,event,target=""):
  with self.connect() as c:c.execute("INSERT INTO audit(actor,event,target,created) VALUES(?,?,?,?)",(actor,event,target,int(time.time())))
 def user_by_email(self,email,active_only=True):
  try:email=normalize_email(email)
  except ValueError:return None
  condition=" AND status='active'" if active_only else ""
  with self.connect() as c:
   row=c.execute("SELECT * FROM users WHERE email=?"+condition,(email,)).fetchone()
   if not row:return None
   user=dict(row);user["products"]=[x[0] for x in c.execute("SELECT product FROM product_grants WHERE user_id=?",(row["id"],))];return user
 def create_session(self,user_id,lifetime=28800):
  token=secrets.token_urlsafe(32);csrf=secrets.token_urlsafe(24);now=int(time.time())
  with self.connect() as c:
   row=c.execute("SELECT auth_epoch FROM users WHERE id=? AND status='active'",(user_id,)).fetchone()
   if not row:raise PermissionError("Account is unavailable")
   c.execute("INSERT INTO sessions(token_hash,user_id,csrf_hash,expires,revoked,created,auth_epoch) VALUES(?,?,?,?,0,?,?)",(_hash(token),user_id,_hash(csrf),now+lifetime,now,row[0]))
  return token,csrf
 def session(self,token):
  if not token:return None
  with self.connect() as c:
   row=c.execute("SELECT s.*,u.external_sub,u.email,u.organization_id,u.role FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.revoked=0 AND s.expires>? AND s.auth_epoch=u.auth_epoch AND u.status='active'",(_hash(token),int(time.time()))).fetchone()
   if not row:return None
   result=dict(row);result["products"]=[x[0] for x in c.execute("SELECT product FROM product_grants WHERE user_id=?",(row["user_id"],))];return result
 def revoke(self,token):
  with self.connect() as c:c.execute("UPDATE sessions SET revoked=1 WHERE token_hash=?",(_hash(token),))
 def authenticate(self,email,password,client_key="local"):
  now=int(time.time());subject=_hash(normalize_email(email)+"|"+client_key)
  with self.connect() as c:
   limit=c.execute("SELECT * FROM login_limits WHERE subject_hash=?",(subject,)).fetchone()
   if limit and limit["blocked_until"]>now:raise RuntimeError("Too many sign-in attempts; retry later")
   row=c.execute("SELECT * FROM users WHERE email=? AND status='active'",(normalize_email(email),)).fetchone()
  checked=verify_password(password,row["password_scheme"],row["password_salt"],row["password_hash"]) if row else verify_password(password,PASSWORD_SCHEME,"00"*16,"00"*SCRYPT_DKLEN)
  valid=bool(row) and checked
  if not valid:
   attempts=1 if not limit or now-limit["window_start"]>300 else limit["attempts"]+1;blocked=now+300 if attempts>=5 else 0;window=now if not limit or now-limit["window_start"]>300 else limit["window_start"]
   with self.connect() as c:c.execute("INSERT INTO login_limits VALUES(?,?,?,?) ON CONFLICT(subject_hash) DO UPDATE SET attempts=excluded.attempts,window_start=excluded.window_start,blocked_until=excluded.blocked_until",(subject,attempts,window,blocked))
   self.audit("anonymous","login.failed",subject[:16]);raise PermissionError("Invalid email or password")
  with self.connect() as c:c.execute("DELETE FROM login_limits WHERE subject_hash=?",(subject,))
  self.audit(row["email"],"login.succeeded",row["organization_id"]);return self.user_by_email(row["email"])
 def invite(self,actor,email,org,role,products,lifetime=86400):
  if role not in ROLES or role=="super_admin":raise ValueError("Invalid invitation role")
  if not products or any(x not in PRODUCTS for x in products):raise ValueError("Invalid product grants")
  email=normalize_email(email);token=secrets.token_urlsafe(32);now=int(time.time())
  with self.connect() as c:
   if not c.execute("SELECT 1 FROM organizations WHERE id=? AND status='active'",(org,)).fetchone():raise ValueError("Organization is not active")
   c.execute("INSERT INTO invitations(email,organization_id,role,products,token_hash,expires,created_by,created) VALUES(?,?,?,?,?,?,?,?)",(email,org,role,json.dumps(sorted(set(products))),_hash(token),now+lifetime,actor,now));owner=c.execute("SELECT email FROM users WHERE id=?",(actor,)).fetchone()
  self.audit(owner[0] if owner else str(actor),"invitation.created",email);return token
 def register_invited(self,email,password,invite_token):
  email=normalize_email(email);scheme,salt,digest=password_record(password);now=int(time.time())
  with self.connect() as c:
   c.execute("BEGIN IMMEDIATE");inv=c.execute("SELECT * FROM invitations WHERE token_hash=? AND used=0 AND revoked=0 AND expires>?",(_hash(invite_token),now)).fetchone()
   if not inv or not hmac.compare_digest(inv["email"],email):raise PermissionError("Invitation is invalid, expired, or does not match this email")
   existing=c.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
   if existing:
    if existing["organization_id"]!=inv["organization_id"] or existing["password_hash"]:raise PermissionError("Account cannot be activated with this invitation")
    c.execute("UPDATE users SET auth_source='local_linked',password_scheme=?,password_salt=?,password_hash=?,password_changed=?,auth_epoch=auth_epoch+1,status='active' WHERE id=?",(scheme,salt,digest,now,existing["id"]));uid=existing["id"];event="account.local_activated"
   else:
    external="local:"+secrets.token_urlsafe(24);uid=c.execute("INSERT INTO users(external_sub,email,organization_id,role,status,created,auth_source,password_scheme,password_salt,password_hash,password_changed,auth_epoch) VALUES(?,?,?,?,?,?,?,?,?,?,?,0)",(external,email,inv["organization_id"],inv["role"],"active",now,"local",scheme,salt,digest,now)).lastrowid
    for product in json.loads(inv["products"]):c.execute("INSERT INTO product_grants VALUES(?,?)",(uid,product))
    event="registration.completed"
   c.execute("UPDATE invitations SET used=1 WHERE id=?",(inv["id"],));c.execute("UPDATE sessions SET revoked=1 WHERE user_id=?",(uid,));c.commit()
  self.audit(email,event,inv["organization_id"]);return self.user_by_email(email)
 def bootstrap_super_admin(self,secret,password):
  expected=os.environ.get("NXZENAI_BOOTSTRAP_TOKEN","")
  if len(expected)<24 or not hmac.compare_digest(secret,expected):raise PermissionError("Invalid bootstrap authorization")
  scheme,salt,digest=password_record(password);email="bhargav@nxzenai.com";now=int(time.time())
  with self.connect() as c:
   c.execute("BEGIN IMMEDIATE")
   if c.execute("SELECT 1 FROM users WHERE role='super_admin' AND password_hash IS NOT NULL").fetchone():raise PermissionError("Super Administrator bootstrap is already complete")
   c.execute("INSERT OR IGNORE INTO organizations VALUES('nxzenai','NxZenAI','active',?)",(now,));existing=c.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
   if existing:
    uid=existing["id"];c.execute("UPDATE users SET role='super_admin',organization_id='nxzenai',status='active',auth_source=CASE WHEN auth_source='oauth' THEN 'local_linked' ELSE 'local' END,password_scheme=?,password_salt=?,password_hash=?,password_changed=?,auth_epoch=auth_epoch+1 WHERE id=?",(scheme,salt,digest,now,uid));c.execute("DELETE FROM product_grants WHERE user_id=?",(uid,))
   else:
    uid=c.execute("INSERT INTO users(external_sub,email,organization_id,role,status,created,auth_source,password_scheme,password_salt,password_hash,password_changed,auth_epoch) VALUES(?,?,?,?,?,?,?,?,?,?,?,0)",(f"local:{secrets.token_urlsafe(24)}",email,"nxzenai","super_admin","active",now,"local",scheme,salt,digest,now)).lastrowid
   for product in PRODUCTS:c.execute("INSERT INTO product_grants VALUES(?,?)",(uid,product))
   c.execute("UPDATE sessions SET revoked=1 WHERE user_id=?",(uid,));c.commit()
  self.audit(email,"super_admin.bootstrapped","nxzenai");return self.user_by_email(email)
