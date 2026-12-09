"""Central local identity, memory-hard passwords, sessions, invitations and RBAC."""
import hashlib,hmac,json,os,secrets,time

from industrial_suite.storage import DESCENDING,DuplicateKeyError,Store,index,register_indexes,unique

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


# --- Platform persistence (MongoDB) -------------------------------------------
# Collections (former platform.db tables): industrial_organizations, _users,
# _product_grants, _invitations, _sessions, _oauth_transactions,
# _bootstrap_pending, _audit, _schema_meta, _login_limits.
_platform=Store("industrial")

def _platform_indexes(db):
 col=lambda t:db["industrial_"+t]
 unique(col("users"),"email");unique(col("users"),"external_sub");unique(col("users"),"id")
 unique(col("product_grants"),("user_id","product"))
 unique(col("invitations"),"token_hash");unique(col("invitations"),"id");index(col("invitations"),[("organization_id",1),("created",-1)])
 index(col("sessions"),"user_id")
 unique(col("audit"),"id");index(col("audit"),[("created",-1)]);index(col("audit"),[("actor",1),("event",1),("id",-1)])
 for table in ("users","invitations","audit"):_platform.seed_counter(table)
 # One-time cut-over to local authentication (unchanged from the SQLite store).
 if not col("schema_meta").find_one({"_id":"local_auth_v1"}):
  col("sessions").update_many({},{"$set":{"revoked":1}})
  col("schema_meta").update_one({"_id":"local_auth_v1"},{"$setOnInsert":{"key":"local_auth_v1","value":str(int(time.time()))}},upsert=True)
  _platform.insert("audit",{"actor":"system","event":"local_auth.migrated","target":"legacy sessions revoked","created":int(time.time())})
register_indexes("industrial",_platform_indexes)

class PlatformStore:
 """Platform identity store. Same methods and results as the former SQLite store."""
 def __init__(self):self.s=_platform
 def transaction(self,work):return self.s.transaction(work)
 def audit(self,actor,event,target=""):
  self.s.insert("audit",{"actor":actor,"event":event,"target":target,"created":int(time.time())})
 def _products(self,user_id,session=None):
  return [x["product"] for x in self.s.all("product_grants",{"user_id":user_id},{"product":1},session=session)]
 def user_by_email(self,email,active_only=True):
  try:email=normalize_email(email)
  except ValueError:return None
  query={"email":email}
  if active_only:query["status"]="active"
  user=self.s.one("users",query)
  if not user:return None
  user["products"]=self._products(user["id"]);return user
 def create_session(self,user_id,lifetime=28800):
  token=secrets.token_urlsafe(32);csrf=secrets.token_urlsafe(24);now=int(time.time())
  row=self.s.one("users",{"id":user_id,"status":"active"},{"auth_epoch":1})
  if not row:raise PermissionError("Account is unavailable")
  self.s.insert("sessions",{"token_hash":_hash(token),"user_id":user_id,"csrf_hash":_hash(csrf),"expires":now+lifetime,"revoked":0,"created":now,"auth_epoch":row.get("auth_epoch",0)},key=_hash(token))
  return token,csrf
 def session(self,token):
  if not token:return None
  s=self.s.one("sessions",{"_id":_hash(token),"revoked":0,"expires":{"$gt":int(time.time())}})
  if not s:return None
  u=self.s.one("users",{"id":s["user_id"],"status":"active"},{"external_sub":1,"email":1,"organization_id":1,"role":1,"auth_epoch":1})
  if not u or u.get("auth_epoch",0)!=s.get("auth_epoch",-1):return None
  result={**s,"external_sub":u["external_sub"],"email":u["email"],"organization_id":u["organization_id"],"role":u["role"]}
  result["products"]=self._products(s["user_id"]);return result
 def revoke(self,token):
  self.s.update("sessions",{"_id":_hash(token)},{"revoked":1})
 def authenticate(self,email,password,client_key="local"):
  now=int(time.time());subject=_hash(normalize_email(email)+"|"+client_key)
  limit=self.s.one("login_limits",{"_id":subject})
  if limit and limit["blocked_until"]>now:raise RuntimeError("Too many sign-in attempts; retry later")
  row=self.s.one("users",{"email":normalize_email(email),"status":"active"})
  checked=verify_password(password,row.get("password_scheme"),row.get("password_salt"),row.get("password_hash")) if row else verify_password(password,PASSWORD_SCHEME,"00"*16,"00"*SCRYPT_DKLEN)
  valid=bool(row) and checked
  if not valid:
   attempts=1 if not limit or now-limit["window_start"]>300 else limit["attempts"]+1;blocked=now+300 if attempts>=5 else 0;window=now if not limit or now-limit["window_start"]>300 else limit["window_start"]
   self.s.col("login_limits").update_one({"_id":subject},{"$set":{"subject_hash":subject,"attempts":attempts,"window_start":window,"blocked_until":blocked}},upsert=True)
   self.audit("anonymous","login.failed",subject[:16]);raise PermissionError("Invalid email or password")
  self.s.delete("login_limits",{"_id":subject})
  self.audit(row["email"],"login.succeeded",row["organization_id"]);return self.user_by_email(row["email"])
 def invite(self,actor,email,org,role,products,lifetime=86400):
  if role not in ROLES or role=="super_admin":raise ValueError("Invalid invitation role")
  if not products or any(x not in PRODUCTS for x in products):raise ValueError("Invalid product grants")
  email=normalize_email(email);token=secrets.token_urlsafe(32);now=int(time.time())
  if not self.s.exists("organizations",{"_id":org,"status":"active"}):raise ValueError("Organization is not active")
  self.s.insert("invitations",{"email":email,"organization_id":org,"role":role,"products":json.dumps(sorted(set(products))),"token_hash":_hash(token),"expires":now+lifetime,"used":0,"created_by":actor,"created":now,"revoked":0})
  owner=self.s.one("users",{"id":actor},{"email":1})
  self.audit(owner["email"] if owner else str(actor),"invitation.created",email);return token
 def register_invited(self,email,password,invite_token):
  email=normalize_email(email);scheme,salt,digest=password_record(password);now=int(time.time())
  def work(session):
   inv=self.s.one("invitations",{"token_hash":_hash(invite_token),"used":0,"revoked":0,"expires":{"$gt":now}},session=session)
   if not inv or not hmac.compare_digest(inv["email"],email):raise PermissionError("Invitation is invalid, expired, or does not match this email")
   existing=self.s.one("users",{"email":email},session=session)
   if existing:
    if existing["organization_id"]!=inv["organization_id"] or existing.get("password_hash"):raise PermissionError("Account cannot be activated with this invitation")
    self.s.col("users").update_one({"id":existing["id"]},{"$set":{"auth_source":"local_linked","password_scheme":scheme,"password_salt":salt,"password_hash":digest,"password_changed":now,"status":"active"},"$inc":{"auth_epoch":1}},session=session);uid=existing["id"];event="account.local_activated"
   else:
    uid=self.s.insert("users",{"external_sub":"local:"+secrets.token_urlsafe(24),"email":email,"organization_id":inv["organization_id"],"role":inv["role"],"status":"active","created":now,"auth_source":"local","password_scheme":scheme,"password_salt":salt,"password_hash":digest,"password_changed":now,"auth_epoch":0},session=session)
    for product in json.loads(inv["products"]):self.s.insert("product_grants",{"user_id":uid,"product":product},session=session,key={"user_id":uid,"product":product})
    event="registration.completed"
   self.s.update("invitations",{"id":inv["id"]},{"used":1},session=session);self.s.update("sessions",{"user_id":uid},{"revoked":1},session=session,many=True)
   return inv["organization_id"],event
  org,event=self.transaction(work)
  self.audit(email,event,org);return self.user_by_email(email)
 def bootstrap_super_admin(self,secret,password):
  expected=os.environ.get("NXZENAI_BOOTSTRAP_TOKEN","")
  if len(expected)<24 or not hmac.compare_digest(secret,expected):raise PermissionError("Invalid bootstrap authorization")
  scheme,salt,digest=password_record(password);email="bhargav@nxzenai.com";now=int(time.time())
  def work(session):
   if self.s.exists("users",{"role":"super_admin","password_hash":{"$nin":[None,""]}},session=session):raise PermissionError("Super Administrator bootstrap is already complete")
   self.s.col("organizations").update_one({"_id":"nxzenai"},{"$setOnInsert":{"id":"nxzenai","name":"NxZenAI","status":"active","created":now}},upsert=True,session=session)
   existing=self.s.one("users",{"email":email},session=session)
   if existing:
    uid=existing["id"];source="local_linked" if existing.get("auth_source")=="oauth" else "local"
    self.s.col("users").update_one({"id":uid},{"$set":{"role":"super_admin","organization_id":"nxzenai","status":"active","auth_source":source,"password_scheme":scheme,"password_salt":salt,"password_hash":digest,"password_changed":now},"$inc":{"auth_epoch":1}},session=session)
    self.s.delete("product_grants",{"user_id":uid},session=session)
   else:
    uid=self.s.insert("users",{"external_sub":f"local:{secrets.token_urlsafe(24)}","email":email,"organization_id":"nxzenai","role":"super_admin","status":"active","created":now,"auth_source":"local","password_scheme":scheme,"password_salt":salt,"password_hash":digest,"password_changed":now,"auth_epoch":0},session=session)
   for product in PRODUCTS:self.s.insert("product_grants",{"user_id":uid,"product":product},session=session,key={"user_id":uid,"product":product})
   self.s.update("sessions",{"user_id":uid},{"revoked":1},session=session,many=True)
  self.transaction(work)
  self.audit(email,"super_admin.bootstrapped","nxzenai");return self.user_by_email(email)

 # -- Team Access administration (former inline SQL in portal.py) ---------------
 def invitation(self,invitation_id):return self.s.one("invitations",{"id":invitation_id})
 def revoke_pending_invitation(self,invitation_id):
  return self.s.update("invitations",{"id":invitation_id,"used":0,"revoked":0},{"revoked":1})
 def create_organization(self,org_id,name):
  """Raises DuplicateKeyError if the organization exists."""
  self.s.insert("organizations",{"id":org_id,"name":name,"status":"active","created":int(time.time())},key=org_id)
 def update_user_access(self,user_id,role,status,products,check):
  """check(target) raises to refuse; runs atomically with the update."""
  def work(session):
   target=self.s.one("users",{"id":user_id},session=session);check(target)
   self.s.update("users",{"id":user_id},{"role":role,"status":status},session=session)
   self.s.delete("product_grants",{"user_id":user_id},session=session)
   for product in sorted(set(products)):self.s.insert("product_grants",{"user_id":user_id,"product":product},session=session,key={"user_id":user_id,"product":product})
   if status=="suspended":self.s.update("sessions",{"user_id":user_id},{"revoked":1},session=session,many=True)
  self.transaction(work)
 def revoke_user_sessions(self,user_id,check):
  target=self.s.one("users",{"id":user_id});check(target)
  return self.s.update("sessions",{"user_id":user_id,"revoked":0},{"revoked":1},many=True)
 def admin_overview(self,role,organization_id):
  scoped={} if role=="super_admin" else {"organization_id":organization_id};now=int(time.time())
  users=[]
  for row in self.s.all("users",scoped,{"id":1,"email":1,"organization_id":1,"role":1,"status":1,"created":1},sort=[("email",1)]):
   item=dict(row);item["products"]=sorted(self._products(row["id"]))
   item["active_sessions"]=self.s.count("sessions",{"user_id":row["id"],"revoked":0,"expires":{"$gt":now}})
   last=self.s.one("audit",{"actor":row["email"],"event":"login.succeeded"},{"created":1},sort=[("id",DESCENDING)])
   item["last_login"]=last["created"] if last else None;users.append(item)
  orgs=self.s.all("organizations",{} if role=="super_admin" else {"id":organization_id},sort=[("name",1)])
  invitations=[]
  for i in self.s.all("invitations",scoped,{"id":1,"email":1,"organization_id":1,"role":1,"products":1,"expires":1,"used":1,"revoked":1,"created":1,"created_by":1},sort=[("id",DESCENDING)],limit=100):
   creator=self.s.one("users",{"id":i.pop("created_by",None)},{"email":1});i["created_by_email"]=creator["email"] if creator else None;invitations.append(i)
  fields={"actor":1,"event":1,"target":1,"created":1}
  if role=="super_admin":audits=self.s.all("audit",{},fields,sort=[("id",DESCENDING)],limit=150)
  else:
   identities=[str(x["id"]) for x in users]+[x["email"] for x in users]
   audits=self.s.all("audit",{"actor":{"$in":identities}},fields,sort=[("id",DESCENDING)],limit=150) if identities else []
  return users,orgs,invitations,audits
