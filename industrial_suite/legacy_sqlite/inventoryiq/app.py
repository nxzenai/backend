from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from statistics import mean
import sqlite3, os, csv, io, math, hashlib, re, unicodedata, json, secrets
import httpx
from security import require_roles

BASE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(BASE.parent))
from shared.csv_security import neutralize_csv_row
DB=Path(os.environ.get('APP_DB',BASE/'inventory.db'))
app=FastAPI(title='NxZenAI InventoryIQ',version='4.0.0')
app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')

def reference_key(value):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',value or '')).strip().casefold()

def conn():
 c=sqlite3.connect(DB,timeout=15)
 c.row_factory=sqlite3.Row
 c.execute('PRAGMA foreign_keys=ON')
 c.execute('CREATE TABLE IF NOT EXISTS skus(id INTEGER PRIMARY KEY,sku TEXT NOT NULL UNIQUE,name TEXT NOT NULL,category TEXT NOT NULL,unit TEXT NOT NULL,unit_cost REAL NOT NULL CHECK(unit_cost>=0),supplier TEXT NOT NULL,lead_days INTEGER NOT NULL CHECK(lead_days>=1),safety_stock REAL NOT NULL CHECK(safety_stock>=0),min_order REAL NOT NULL CHECK(min_order>0),location TEXT NOT NULL)')
 c.execute('CREATE TABLE IF NOT EXISTS movements(id INTEGER PRIMARY KEY,sku_id INTEGER NOT NULL REFERENCES skus(id),kind TEXT NOT NULL CHECK(kind IN ("opening","receipt","consumption","adjustment")),qty REAL NOT NULL,reference TEXT NOT NULL,actor TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(sku_id,kind,reference))')
 cols={r[1] for r in c.execute('PRAGMA table_info(movements)')}
 if 'reference_key' not in cols:c.execute('ALTER TABLE movements ADD COLUMN reference_key TEXT')
 if 'reversal_of' not in cols:c.execute('ALTER TABLE movements ADD COLUMN reversal_of INTEGER')
 seen=set()
 for row in c.execute('SELECT id,sku_id,reference,reference_key FROM movements ORDER BY id'):
  key=row['reference_key']
  if not key:
   key=reference_key(row['reference'])
   if (row['sku_id'],key) in seen:key=f'{key}\x1flegacy:{row["id"]}'
   c.execute('UPDATE movements SET reference_key=? WHERE id=?',(key,row['id']))
  seen.add((row['sku_id'],key))
 c.execute('CREATE UNIQUE INDEX IF NOT EXISTS ux_movements_business_reference ON movements(sku_id,reference_key)')
 c.execute('CREATE UNIQUE INDEX IF NOT EXISTS ux_movements_reversal ON movements(reversal_of) WHERE reversal_of IS NOT NULL')
 c.execute('CREATE TABLE IF NOT EXISTS demand(id INTEGER PRIMARY KEY,sku_id INTEGER NOT NULL REFERENCES skus(id),day TEXT NOT NULL,qty REAL NOT NULL CHECK(qty>=0),UNIQUE(sku_id,day))')
 c.execute('CREATE TABLE IF NOT EXISTS requisitions(id INTEGER PRIMARY KEY,sku_id INTEGER NOT NULL REFERENCES skus(id),qty REAL NOT NULL CHECK(qty>0),status TEXT NOT NULL CHECK(status IN ("draft","approved","rejected","received")),reason TEXT NOT NULL,created_by TEXT NOT NULL,reviewed_by TEXT,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,reviewed TEXT,source TEXT NOT NULL DEFAULT "manual")')
 c.execute('CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,actor TEXT NOT NULL,event TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS integration_imports(id INTEGER PRIMARY KEY AUTOINCREMENT,source_system TEXT NOT NULL,source_type TEXT NOT NULL,source_id TEXT NOT NULL,source_fingerprint TEXT NOT NULL,target_key TEXT NOT NULL,idempotency_key TEXT NOT NULL UNIQUE,correlation_id TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ("processing","committed","failed")),request_json TEXT NOT NULL,response_json TEXT,error TEXT,actor TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(source_system,source_id,target_key))')
 c.execute('CREATE TABLE IF NOT EXISTS supplier_material_mappings(id INTEGER PRIMARY KEY AUTOINCREMENT,sku_id INTEGER NOT NULL REFERENCES skus(id),supplier TEXT NOT NULL,supplier_key TEXT NOT NULL,reason TEXT NOT NULL,approved_by TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(sku_id,supplier_key))')
 c.execute('CREATE TABLE IF NOT EXISTS receipt_supplier_exceptions(id INTEGER PRIMARY KEY AUTOINCREMENT,source_id TEXT NOT NULL,source_fingerprint TEXT NOT NULL,sku_id INTEGER NOT NULL REFERENCES skus(id),supplier TEXT NOT NULL,supplier_key TEXT NOT NULL,reason TEXT NOT NULL,approved_by TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(source_fingerprint,sku_id,supplier_key))')
 c.execute('CREATE TABLE IF NOT EXISTS confirmed_purchase_orders(id INTEGER PRIMARY KEY AUTOINCREMENT,source_system TEXT NOT NULL,po_number TEXT NOT NULL,po_key TEXT NOT NULL,sku_id INTEGER NOT NULL REFERENCES skus(id),supplier TEXT NOT NULL,supplier_key TEXT NOT NULL,ordered_qty REAL NOT NULL CHECK(ordered_qty>0),received_qty REAL NOT NULL DEFAULT 0 CHECK(received_qty>=0),status TEXT NOT NULL CHECK(status IN ("confirmed","closed","cancelled")),source_fingerprint TEXT NOT NULL,actor TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(source_system,po_key,sku_id))')
 c.commit();return c

def event(c,actor,name,entity,id):c.execute('INSERT INTO audit(actor,event,entity,entity_id) VALUES(?,?,?,?)',(actor,name,entity,id))
def skurow(c,id):
 r=c.execute('SELECT * FROM skus WHERE id=?',(id,)).fetchone()
 if not r:raise HTTPException(404,'Material not found')
 return dict(r)
def stock(c,id):return round(c.execute('SELECT COALESCE(SUM(qty),0) FROM movements WHERE sku_id=?',(id,)).fetchone()[0],4)
def forecast(c,id,horizon=14):
 history=[dict(x) for x in c.execute('SELECT day,qty FROM demand WHERE sku_id=? ORDER BY day',(id,))]
 if len(history)<7:return {'ready':False,'message':'At least 7 daily demand observations are required'}
 y=[x['qty'] for x in history]
 # Strictly chronological holdout using only information available before each prediction.
 tests=min(14,max(2,len(y)//4));train=y[:-tests];validation=y[-tests:]
 def predict(values,mode):
  if mode=='naive':return values[-1]
  if mode=='moving_average':return mean(values[-min(7,len(values)):])
  # Linear slope truncated to nonnegative, trend fitted on last 14 samples.
  recent=values[-min(14,len(values)):];n=len(recent);xs=list(range(n));xm=mean(xs);ym=mean(recent);den=sum((x-xm)**2 for x in xs)
  slope=sum((x-xm)*(v-ym) for x,v in zip(xs,recent))/den if den else 0
  return max(0,ym+slope*(n-xm))
 scores={}
 for mode in ('naive','moving_average','trend'):
  preds=[predict(train+validation[:i],mode) for i in range(len(validation))]
  scores[mode]=round(mean(abs(v-p) for v,p in zip(validation,preds)),2)
 best=min(scores,key=lambda z:(scores[z],['naive','moving_average','trend'].index(z)))
 residual=sorted(abs(validation[i]-predict(train+validation[:i],best)) for i in range(len(validation)))
 err=residual[max(0,math.ceil(.9*len(residual))-1)]
 values=y[:];points=[]
 last=datetime.strptime(history[-1]['day'],'%Y-%m-%d').date()
 for j in range(horizon):
  p=round(max(0,predict(values,best)),2);values.append(p)
  points.append({'day':str(last+timedelta(days=j+1)),'forecast':p,'lower':round(max(0,p-err),2),'upper':round(p+err,2)})
 return {'ready':True,'model':best,'validation_mae':scores[best],'baseline_mae':scores['naive'],'model_mae':scores,'observations':len(y),'history':history[-35:],'forecast':points,'daily_mean':round(mean(y[-min(14,len(y)):]),2),'uncertainty_method':'Empirical 90th percentile of absolute chronological holdout errors; indicative only, not calibrated probability'}

def detail(c,id):
 item=skurow(c,id);onhand=stock(c,id);f=forecast(c,id)
 use=f.get('daily_mean',0)
 coverage=round(onhand/use,1) if use>0 else None
 reorder=math.ceil(item['lead_days']*use+item['safety_stock'])
 approved_requests=c.execute('SELECT COALESCE(SUM(qty),0) FROM requisitions WHERE sku_id=? AND status="approved"',(id,)).fetchone()[0]
 incoming=round(c.execute('SELECT COALESCE(SUM(MAX(ordered_qty-received_qty,0)),0) FROM confirmed_purchase_orders WHERE sku_id=? AND status="confirmed"',(id,)).fetchone()[0],4)
 available=onhand+incoming
 suggested=max(0,reorder-available)
 if suggested:suggested=max(item['min_order'],math.ceil(suggested/item['min_order'])*item['min_order'])
 risk='critical' if onhand<use*item['lead_days'] else ('warning' if available<=reorder else 'healthy')
 replenishment={'on_hand':onhand,'confirmed_on_order':incoming,'approved_requisition_qty_excluded':approved_requests,'daily_demand_assumption':use,'supplier_lead_days':item['lead_days'],'safety_stock':item['safety_stock'],'minimum_order_qty':item['min_order'],'reorder_point':reorder,'suggested_order':suggested}
 return {**item,'on_hand':onhand,'on_order':incoming,'approved_requisition_qty':approved_requests,'stock_value':round(onhand*item['unit_cost'],2),'days_cover':coverage,'reorder_point':reorder,'suggested_order':suggested,'risk':risk,'forecast':f,'replenishment':replenishment}

@app.get('/',response_class=HTMLResponse)
def home():return (BASE/'static/index.html').read_text()
@app.get('/api/health')
def health():return {'status':'healthy','service':'inventoryiq'}
@app.get('/api/overview')
def overview():
 with conn() as c:
  rows=[detail(c,x[0]) for x in c.execute('SELECT id FROM skus ORDER BY sku')]
  return {'items':rows,'metrics':{'sku_count':len(rows),'inventory_value':round(sum(x['stock_value'] for x in rows),2),'critical':sum(x['risk']=='critical' for x in rows),'warnings':sum(x['risk']=='warning' for x in rows),'suggested_orders':sum(x['suggested_order']>0 for x in rows)},'requisitions':[dict(x) for x in c.execute('SELECT r.*,s.sku,s.name FROM requisitions r JOIN skus s ON s.id=r.sku_id ORDER BY r.id DESC LIMIT 100')]}

class Material(BaseModel):
 sku:str=Field(min_length=2,max_length=60,pattern=r'^[A-Za-z0-9_.-]+$')
 name:str=Field(min_length=2,max_length=160)
 category:str=Field(min_length=1,max_length=80)
 unit:str=Field(min_length=1,max_length=20)
 unit_cost:float=Field(ge=0,le=1e9)
 supplier:str=Field(min_length=2,max_length=120)
 lead_days:int=Field(ge=1,le=365)
 safety_stock:float=Field(ge=0,le=1e9)
 min_order:float=Field(gt=0,le=1e9)
 location:str=Field(min_length=2,max_length=80)
@app.post('/api/materials')
def add_material(m:Material,request:Request):
 require_roles(request,'admin','operator')
 try:
  with conn() as c:
   id=c.execute('INSERT INTO skus(sku,name,category,unit,unit_cost,supplier,lead_days,safety_stock,min_order,location) VALUES(?,?,?,?,?,?,?,?,?,?)',tuple(m.model_dump().values())).lastrowid
   event(c,request.state.user,'created','material',id);c.commit()
  return {'id':id}
 except sqlite3.IntegrityError:raise HTTPException(409,'SKU already exists')
class Movement(BaseModel):
 sku_id:int
 kind:str
 qty:float=Field(gt=0,le=1e9)
 reference:str=Field(min_length=2,max_length=100)
@app.post('/api/movements')
def move(m:Movement,request:Request):
 require_roles(request,'admin','operator')
 if m.kind not in ('receipt','consumption','opening'):raise HTTPException(422,'Invalid movement type')
 if not math.isfinite(m.qty):raise HTTPException(422,'Movement quantity must be finite')
 with conn() as c:
  c.execute('BEGIN IMMEDIATE')
  skurow(c,m.sku_id)
  change=-m.qty if m.kind=='consumption' else m.qty
  if stock(c,m.sku_id)+change < -1e-8:raise HTTPException(409,'Insufficient stock; negative inventory prohibited')
  try:id=c.execute('INSERT INTO movements(sku_id,kind,qty,reference,reference_key,actor) VALUES(?,?,?,?,?,?)',(m.sku_id,m.kind,change,m.reference,reference_key(m.reference),request.state.user)).lastrowid
  except sqlite3.IntegrityError:raise HTTPException(409,'Duplicate stock transaction reference')
  event(c,request.state.user,m.kind,'movement',id);c.commit()
 with conn() as c: balance=stock(c,m.sku_id)
 return {'id':id,'balance':round(balance,2)}

class Reversal(BaseModel):
 reason:str=Field(min_length=5,max_length=500)

@app.post('/api/movements/{movement_id}/reverse')
def reverse_movement(movement_id:int,payload:Reversal,request:Request):
 require_roles(request,'admin','operator')
 with conn() as c:
  c.execute('BEGIN IMMEDIATE')
  original=c.execute('SELECT * FROM movements WHERE id=?',(movement_id,)).fetchone()
  if not original:raise HTTPException(404,'Stock movement not found')
  if original['kind']=='adjustment' or original['reversal_of'] is not None:raise HTTPException(409,'Adjustment movements cannot be reversed')
  existing=c.execute('SELECT id FROM movements WHERE reversal_of=?',(movement_id,)).fetchone()
  if existing:raise HTTPException(409,'Stock movement is already reversed')
  correction=-original['qty']
  if stock(c,original['sku_id'])+correction < -1e-8:raise HTTPException(409,'Reversal would create negative inventory')
  ref=f'REVERSAL-{movement_id}'
  reversal_id=c.execute('INSERT INTO movements(sku_id,kind,qty,reference,reference_key,actor,reversal_of) VALUES(? ,"adjustment",?,?,?,?,?)',(original['sku_id'],correction,ref,reference_key(ref),request.state.user,movement_id)).lastrowid
  event(c,request.state.user,'reversed movement: '+payload.reason,'movement',reversal_id);c.commit()
  balance=stock(c,original['sku_id'])
 return {'id':reversal_id,'reversal_of':movement_id,'balance':round(balance,4),'reason':payload.reason}
# Import independent daily SKU demand histories; reject malformed or duplicate inputs atomically.
@app.post('/api/demand/import')
async def import_demand(request:Request,file:UploadFile=File(...)):
 if request.state.role not in ('admin','operator'):raise HTTPException(403,'Only operators can import demand history')
 if not (file.filename or '').lower().endswith('.csv'):
  raise HTTPException(415,'Upload a CSV file')
 raw=await file.read(1_000_001)
 if len(raw)>1_000_000:raise HTTPException(413,'Demand file limited to 1 MB')
 try:
  reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
  required={'sku','day','qty'}
  if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
   raise ValueError('Required columns: sku,day,qty')
  rows=list(reader)
  if not rows or len(rows)>10000:raise ValueError('Provide 1 to 10000 demand rows')
  normalized=[];seen=set()
  for idx,row in enumerate(rows,2):
   sku=(row.get('sku') or '').strip();day=(row.get('day') or '').strip()
   datetime.strptime(day,'%Y-%m-%d')
   quantity=float(row.get('qty',''))
   if not sku or not math.isfinite(quantity) or quantity<0 or quantity>1e9:raise ValueError('Invalid SKU or demand quantity')
   key=(sku,day)
   if key in seen:raise ValueError(f'Duplicate SKU/day in file at row {idx}')
   seen.add(key);normalized.append((sku,day,quantity))
 except (UnicodeError,ValueError,TypeError,csv.Error) as ex:
  raise HTTPException(422,f'Invalid demand CSV: {str(ex)[:180]}')
 with conn() as c:
  ids={x['sku']:x['id'] for x in c.execute('SELECT id,sku FROM skus')}
  missing=sorted({r[0] for r in normalized if r[0] not in ids})
  if missing:raise HTTPException(422,'Unknown SKUs: '+', '.join(missing[:8]))
  for sku,day,qty in normalized:
   c.execute('INSERT INTO demand(sku_id,day,qty) VALUES(?,?,?) ON CONFLICT(sku_id,day) DO UPDATE SET qty=excluded.qty',(ids[sku],day,qty))
  event(c,request.state.user,'imported demand history','demand',len(normalized));c.commit()
 return {'imported':len(normalized),'skus':len({r[0] for r in normalized}),'mode':'upsert-by-SKU-day','note':'Updated dates are replaced; import event recorded'}

@app.get('/api/demand/export.csv')
def export_demand():
 with conn() as c:
  rows=c.execute('SELECT s.sku,d.day,d.qty FROM demand d JOIN skus s ON s.id=d.sku_id ORDER BY s.sku,d.day').fetchall()
 out=io.StringIO();writer=csv.writer(out);writer.writerow(['sku','day','qty'])
 for r in rows:writer.writerow(neutralize_csv_row(list(r)))
 out.seek(0)
 return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=demand_history.csv'})

@app.get('/api/materials/{id}')
def material_detail(id:int):
 with conn() as c:
  d=detail(c,id)
  d['movements']=[dict(x) for x in c.execute('SELECT * FROM movements WHERE sku_id=? ORDER BY id DESC LIMIT 80',(id,))]
  return d
@app.get('/api/materials/{id}/scenario')
def scenario(id:int,demand_multiplier:float=1,supplier_delay:int=0):
 if not (.5<=demand_multiplier<=3) or not (0<=supplier_delay<=90):raise HTTPException(422,'Scenario values out of bounds')
 with conn() as c:d=detail(c,id)
 mean_daily=d['forecast'].get('daily_mean',0)*demand_multiplier
 lead=d['lead_days']+supplier_delay
 reorder=math.ceil(mean_daily*lead+d['safety_stock']);balance=d['on_hand']+d['on_order']
 shortage=max(0,mean_daily*lead-balance)
 suggested=max(0,reorder-balance)
 if suggested:suggested=max(d['min_order'],math.ceil(suggested/d['min_order'])*d['min_order'])
 return {'sku':d['sku'],'demand_multiplier':demand_multiplier,'lead_days':lead,'reorder_point':reorder,'projected_shortage':round(shortage,2),'recommended_order':suggested,'estimated_order_value':round(suggested*d['unit_cost'],2)}
class Requisition(BaseModel):
 sku_id:int
 qty:float=Field(gt=0,le=1e9)
 reason:str=Field(min_length=5,max_length=500)
 allow_overlap:bool=False
@app.post('/api/requisitions')
def request_order(r:Requisition,request:Request):
 require_roles(request,'admin','operator')
 with conn() as c:
  skurow(c,r.sku_id)
  overlapping=[dict(x) for x in c.execute('SELECT id,qty,status,created_by,created FROM requisitions WHERE sku_id=? AND status IN ("draft","approved") ORDER BY id',(r.sku_id,))]
  id=c.execute('INSERT INTO requisitions(sku_id,qty,status,reason,created_by) VALUES(?, ?,"draft",?,?)',(r.sku_id,r.qty,r.reason,request.state.user)).lastrowid
  event(c,request.state.user,'created','requisition',id);c.commit()
 return {'id':id,'status':'draft','overlap_warning':{'message':'Open or approved requisitions already exist for this material; requests remain separate and require independent review.','overlapping_requisition_ids':[x['id'] for x in overlapping]} if overlapping else None}
class Decision(BaseModel):
 decision:str
 note:str=Field(min_length=3,max_length=500)
@app.post('/api/requisitions/{id}/decision')
def decide(id:int,d:Decision,request:Request):
 require_roles(request,'admin','reviewer')
 if d.decision not in ('approved','rejected'):raise HTTPException(422,'Invalid decision')
 with conn() as c:
  c.execute('BEGIN IMMEDIATE')
  row=c.execute('SELECT * FROM requisitions WHERE id=?',(id,)).fetchone()
  if not row:raise HTTPException(404,'Requisition not found')
  if row['status']!='draft':raise HTTPException(409,'Requisition is already reviewed')
  # A separate reviewer identity is mandatory for maker-checker segregation.
  if row['created_by']==request.state.user:raise HTTPException(403,'Maker-checker separation: creator cannot approve their own requisition')
  changed=c.execute('UPDATE requisitions SET status=?,reviewed_by=?,reviewed=CURRENT_TIMESTAMP WHERE id=? AND status="draft"',(d.decision,request.state.user,id))
  if changed.rowcount!=1:raise HTTPException(409,'Requisition was reviewed concurrently')
  event(c,request.state.user,d.decision+': '+d.note,'requisition',id);c.commit()
 return {'id':id,'status':d.decision}
@app.get('/api/requisitions/export.csv')
def requisition_export(request:Request):
 require_roles(request,'admin','operator','reviewer')
 with conn() as c:rows=[dict(x) for x in c.execute('SELECT r.id,s.sku,s.name,r.qty,r.status,r.created_by,r.reviewed_by,r.created FROM requisitions r JOIN skus s ON s.id=r.sku_id WHERE r.status="approved"')]
 out=io.StringIO();w=csv.writer(out);w.writerow(['id','sku','name','quantity','status','created_by','approved_by','created'])
 for row in rows:w.writerow(neutralize_csv_row(row.values()))
 return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment;filename=approved_requisitions.csv'})
@app.get('/api/audit')
def audit(request:Request):
 require_roles(request,'admin','reviewer')
 with conn() as c:return [dict(x) for x in c.execute('SELECT * FROM audit ORDER BY id DESC LIMIT 150')]
@app.post('/api/demo/seed')
def seed(request:Request):
 require_roles(request,'admin')
 with conn() as c:
  if c.execute('SELECT COUNT(*) FROM skus').fetchone()[0]:raise HTTPException(409,'Demo can only be loaded into an empty catalog')
  today=datetime.now(timezone.utc).date()
  data=[('BRG-6203','Bearing 6203','Components','pcs',125,'Sri City Components Ltd',6,90,50,'Warehouse A',310,23),('SEAL-KIT','Hydraulic Seal Kit','Components','kit',580,'Precision Seals India',12,35,20,'Warehouse A',90,9),('STEEL-PLATE','Steel Plate 4mm','Raw Material','kg',85,'Metal One Processing',8,200,100,'Warehouse B',860,62),('CARTON-L','Export Carton Large','Packaging','pcs',28,'Oji Packaging',5,150,100,'Warehouse B',450,35),('FILTER-01','Industrial Filter','Consumable','pcs',310,'Industrial Supplies',14,40,20,'Warehouse A',62,7),('BRG-10','Bearing Assembly','Components','pcs',100,'Sri City Components Ltd',7,50,25,'Warehouse A',80,6),('BOLT-2','Industrial Bolt Kit','Components','pcs',150,'Sri City Components Ltd',7,50,25,'Warehouse A',75,5)]
  for sku,name,category,unit,cost,supplier,lead,safety,minimum,location,onhand,daily in data:
   id=c.execute('INSERT INTO skus(sku,name,category,unit,unit_cost,supplier,lead_days,safety_stock,min_order,location) VALUES(?,?,?,?,?,?,?,?,?,?)',(sku,name,category,unit,cost,supplier,lead,safety,minimum,location)).lastrowid
   ref='DEMO-OPEN-'+sku
   c.execute('INSERT INTO movements(sku_id,kind,qty,reference,reference_key,actor) VALUES(?,?,?,?,?,?)',(id,'opening',onhand,ref,reference_key(ref),request.state.user))
   for k in range(49):
    day=today-timedelta(days=48-k)
    amount=max(0,round(daily*(1+.20*math.sin(k/4)+.08*math.cos(k/3)+.12*k/49),1))
    c.execute('INSERT INTO demand(sku_id,day,qty) VALUES(?,?,?)',(id,str(day),amount))
  event(c,request.state.user,'demo data seeded','catalog',0);c.commit()
 return {'created':len(data),'days':49,'synthetic':True}


# Versioned authenticated contracts. Source and destination commits remain separate;
# durable inbox state and shared correlation identifiers support reconciliation.
def source_get(base_url,path,correlation=None):
 key=os.environ.get('NXZENAI_INTEGRATION_KEY','')
 if not key:raise HTTPException(503,'Integration credential is not configured')
 headers={'X-NxZenAI-Integration-Key':key}
 if correlation:headers['X-Correlation-ID']=correlation
 try:response=httpx.get(base_url.rstrip('/')+path,headers=headers,timeout=10)
 except httpx.RequestError as ex:raise HTTPException(502,'Source integration unavailable') from ex
 if response.status_code>=400:
  try:detail=response.json().get('detail','Source integration failed')
  except Exception:detail='Source integration failed'
  raise HTTPException(502 if response.status_code>=500 else response.status_code,detail)
 return response.json()

def import_status(c,source_system,source_id,target_key):
 row=c.execute('SELECT * FROM integration_imports WHERE source_system=? AND source_id=? AND target_key=?',(source_system,source_id,target_key)).fetchone()
 return dict(row) if row else None

def replay_or_conflict(existing,fingerprint,request_data):
 if not existing:return None
 if existing['source_fingerprint']!=fingerprint:raise HTTPException(409,'Source fingerprint changed after a previous import attempt')
 if json.loads(existing['request_json'])!=request_data:raise HTTPException(409,'Source record was already imported with different parameters')
 if existing['status']=='committed':return {**json.loads(existing['response_json']),'idempotent_replay':True}
 return None
@app.get('/api/integrations/docflow/preview')
def docflow_preview(request:Request):
 require_roles(request,'admin','operator')
 result=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://docflow.industrial-suite.invalid'),'/api/integration/v1/receipts')
 if result.get('contract_version')!='v1':raise HTTPException(502,'Unsupported DocFlow contract version')
 docs=result['receipts']
 with conn() as c:
  known={x['sku']:x['id'] for x in c.execute('SELECT id,sku FROM skus')}
  for d in docs:
   existing=import_status(c,'docflow',d['source_id'],'stock')
   for line in d['lines']:
    line['material_id']=known.get(line['sku']);line['already_imported']=bool(existing and existing['status']=='committed')
   d['integration_status']=existing['status'] if existing else 'available'
 return {'receipts':docs,'notes':'Preview-only until explicitly imported through the authenticated DocFlow v1 contract.'}
class ImportGRN(BaseModel):
 document_id:int
class MasterMaterial(BaseModel):
 sku:str=Field(min_length=1,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$');name:str=Field(min_length=2,max_length=160);category:str=Field(min_length=1,max_length=100);unit:str=Field(min_length=1,max_length=30);unit_cost:float=Field(ge=0);supplier:str=Field(min_length=2,max_length=160);lead_days:int=Field(ge=1,le=3650);safety_stock:float=Field(ge=0);min_order:float=Field(gt=0);location:str=Field(min_length=1,max_length=120);alternate_suppliers:list[str]=[]
class MasterImport(BaseModel):lines:list[MasterMaterial]
@app.post('/api/materials/master/import')
def import_material_master(payload:MasterImport,request:Request):
 require_roles(request,'admin','reviewer')
 if not payload.lines or len(payload.lines)>5000:raise HTTPException(422,'Master import must contain 1 to 5000 materials')
 with conn() as c:
  c.execute('BEGIN IMMEDIATE');created=mappings=0
  try:
   for line in payload.lines:
    existing=c.execute('SELECT * FROM skus WHERE sku=?',(line.sku,)).fetchone()
    if existing:
     if reference_key(existing['supplier'])!=reference_key(line.supplier):raise HTTPException(409,f'Existing material {line.sku} has a different governed supplier')
     sku_id=existing['id']
    else:
     sku_id=c.execute('INSERT INTO skus(sku,name,category,unit,unit_cost,supplier,lead_days,safety_stock,min_order,location) VALUES(?,?,?,?,?,?,?,?,?,?)',(line.sku,line.name,line.category,line.unit,line.unit_cost,line.supplier,line.lead_days,line.safety_stock,line.min_order,line.location)).lastrowid;created+=1;event(c,request.state.user,'imported governed material master','sku',sku_id)
    for supplier in line.alternate_suppliers:
     supplier=supplier.strip()
     if not supplier:continue
     cur=c.execute('INSERT OR IGNORE INTO supplier_material_mappings(sku_id,supplier,supplier_key,reason,approved_by) VALUES(?,?,?,?,?)',(sku_id,supplier,reference_key(supplier),'Approved material-master import',request.state.user));mappings+=cur.rowcount
   c.commit()
  except Exception:c.rollback();raise
 return {'created':created,'supplier_mappings_created':mappings,'materials_processed':len(payload.lines)}

class ConfirmedPOLine(BaseModel):
 source_system:str=Field(min_length=2,max_length=80);po_number:str=Field(min_length=1,max_length=100);sku:str=Field(min_length=1,max_length=80);supplier:str=Field(min_length=2,max_length=160);ordered_qty:float=Field(gt=0);status:str='confirmed';source_fingerprint:str=Field(min_length=16,max_length=128)
class ConfirmedPOImport(BaseModel):lines:list[ConfirmedPOLine]
@app.post('/api/purchase-orders/confirmed/import')
def import_confirmed_orders(payload:ConfirmedPOImport,request:Request):
 require_roles(request,'admin','reviewer')
 if not payload.lines or len(payload.lines)>10000:raise HTTPException(422,'Confirmed PO import must contain 1 to 10000 lines')
 with conn() as c:
  c.execute('BEGIN IMMEDIATE');created=replayed=0
  try:
   known={row['sku']:dict(row) for row in c.execute('SELECT * FROM skus')}
   for line in payload.lines:
    if line.status not in ('confirmed','closed','cancelled'):raise HTTPException(422,'Invalid confirmed purchase-order status')
    if line.sku not in known:raise HTTPException(422,f'Unknown SKU: {line.sku}')
    material=known[line.sku]
    if reference_key(line.supplier)!=reference_key(material['supplier']) and not c.execute('SELECT 1 FROM supplier_material_mappings WHERE sku_id=? AND supplier_key=?',(material['id'],reference_key(line.supplier))).fetchone():raise HTTPException(422,f'Purchase-order supplier is not governed for {line.sku}')
    existing=c.execute('SELECT * FROM confirmed_purchase_orders WHERE source_system=? AND po_key=? AND sku_id=?',(line.source_system,reference_key(line.po_number),material['id'])).fetchone()
    values=(line.supplier,reference_key(line.supplier),line.ordered_qty,line.status,line.source_fingerprint)
    if existing:
     if (existing['supplier'],existing['supplier_key'],existing['ordered_qty'],existing['status'],existing['source_fingerprint'])!=values:raise HTTPException(409,f'Confirmed purchase order changed after import: {line.po_number}/{line.sku}')
     replayed+=1;continue
    item=c.execute('INSERT INTO confirmed_purchase_orders(source_system,po_number,po_key,sku_id,supplier,supplier_key,ordered_qty,status,source_fingerprint,actor) VALUES(?,?,?,?,?,?,?,?,?,?)',(line.source_system,line.po_number,reference_key(line.po_number),material['id'],*values,request.state.user)).lastrowid;created+=1;event(c,request.state.user,'imported confirmed purchase-order line','confirmed_po',item)
   c.commit()
  except Exception:c.rollback();raise
 return {'created':created,'idempotent_replays':replayed,'processed':len(payload.lines)}

@app.get('/api/purchase-orders/confirmed')
def confirmed_orders():
 with conn() as c:return [dict(x) for x in c.execute('SELECT p.*,s.sku FROM confirmed_purchase_orders p JOIN skus s ON s.id=p.sku_id ORDER BY p.id DESC')]
class SupplierMapping(BaseModel):
 supplier:str=Field(min_length=2,max_length=160)
 reason:str=Field(min_length=5,max_length=500)
@app.post('/api/materials/{sku_id}/suppliers')
def approve_supplier_mapping(sku_id:int,payload:SupplierMapping,request:Request):
 require_roles(request,'admin','reviewer')
 supplier=payload.supplier.strip();key=reference_key(supplier)
 with conn() as c:
  skurow(c,sku_id)
  try:cur=c.execute('INSERT INTO supplier_material_mappings(sku_id,supplier,supplier_key,reason,approved_by) VALUES(?,?,?,?,?)',(sku_id,supplier,key,payload.reason,request.state.user))
  except sqlite3.IntegrityError:raise HTTPException(409,'Supplier is already governed for this material')
  event(c,request.state.user,f'approved alternate supplier mapping: {payload.reason}','supplier_mapping',cur.lastrowid);c.commit()
 return {'sku_id':sku_id,'supplier':supplier,'status':'approved'}
class SupplierException(BaseModel):
 document_id:int
 sku_id:int
 reason:str=Field(min_length=5,max_length=500)
@app.post('/api/integrations/docflow/supplier-exceptions')
def approve_receipt_supplier_exception(payload:SupplierException,request:Request):
 require_roles(request,'admin','reviewer')
 correlation='nx-'+secrets.token_hex(16)
 d=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://docflow.industrial-suite.invalid'),f'/api/integration/v1/receipts/{payload.document_id}',correlation)
 if d.get('contract_version')!='v1' or d.get('source_system')!='docflow' or d.get('status')!='approved':raise HTTPException(502,'Invalid DocFlow receipt contract')
 with conn() as c:
  material=skurow(c,payload.sku_id)
  if material['sku'] not in {line['sku'] for line in d['lines']}:raise HTTPException(422,'Material is not present on this receipt')
  supplier=(d.get('vendor') or '').strip();key=reference_key(supplier)
  if key==reference_key(material['supplier']) or c.execute('SELECT 1 FROM supplier_material_mappings WHERE sku_id=? AND supplier_key=?',(payload.sku_id,key)).fetchone():raise HTTPException(409,'Supplier is already governed for this material; no exception is needed')
  try:cur=c.execute('INSERT INTO receipt_supplier_exceptions(source_id,source_fingerprint,sku_id,supplier,supplier_key,reason,approved_by) VALUES(?,?,?,?,?,?,?)',(d['source_id'],d['source_fingerprint'],payload.sku_id,supplier,key,payload.reason,request.state.user))
  except sqlite3.IntegrityError:raise HTTPException(409,'This receipt supplier exception is already approved')
  event(c,request.state.user,f'approved receipt-specific supplier exception: {payload.reason}','supplier_exception',cur.lastrowid);c.commit()
 return {'document_id':payload.document_id,'sku_id':payload.sku_id,'supplier':supplier,'status':'approved_exception'}
@app.post('/api/integrations/docflow/import')
def docflow_import(payload:ImportGRN,request:Request):
 require_roles(request,'admin','operator')
 correlation='nx-'+secrets.token_hex(16)
 d=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://docflow.industrial-suite.invalid'),f'/api/integration/v1/receipts/{payload.document_id}',correlation)
 if d.get('contract_version')!='v1' or d.get('source_system')!='docflow' or d.get('status')!='approved':raise HTTPException(502,'Invalid DocFlow receipt contract')
 request_data={'document_id':payload.document_id};idempotency_key=hashlib.sha256(('docflow|'+d['source_id']+'|stock').encode()).hexdigest()
 with conn() as c:
  c.execute('BEGIN IMMEDIATE')
  existing=import_status(c,'docflow',d['source_id'],'stock');replay=replay_or_conflict(existing,d['source_fingerprint'],request_data)
  if replay:c.rollback();return replay
  if existing:c.execute('UPDATE integration_imports SET status="processing",correlation_id=?,error=NULL,updated=CURRENT_TIMESTAMP WHERE id=?',(correlation,existing['id']));import_id=existing['id']
  else:import_id=c.execute('INSERT INTO integration_imports(source_system,source_type,source_id,source_fingerprint,target_key,idempotency_key,correlation_id,status,request_json,actor) VALUES(?,?,?,?,?,?,?,"processing",?,?)',('docflow',d['source_type'],d['source_id'],d['source_fingerprint'],'stock',idempotency_key,correlation,json.dumps(request_data,sort_keys=True),request.state.user)).lastrowid
  known={x['sku']:dict(x) for x in c.execute('SELECT * FROM skus')};missing=sorted({line['sku'] for line in d['lines'] if line['sku'] not in known})
  if missing:
   error='Unknown SKUs: '+', '.join(missing);c.execute('UPDATE integration_imports SET status="failed",error=?,updated=CURRENT_TIMESTAMP WHERE id=?',(error,import_id));event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);c.commit();raise HTTPException(422,error)
  supplier=(d.get('vendor') or '').strip();supplier_key=reference_key(supplier);mismatches=[]
  for line in d['lines']:
   material=known[line['sku']];governed=supplier_key==reference_key(material['supplier']) or c.execute('SELECT 1 FROM supplier_material_mappings WHERE sku_id=? AND supplier_key=?',(material['id'],supplier_key)).fetchone()
   exception=c.execute('SELECT 1 FROM receipt_supplier_exceptions WHERE source_fingerprint=? AND sku_id=? AND supplier_key=?',(d['source_fingerprint'],material['id'],supplier_key)).fetchone()
   if not governed and not exception:mismatches.append(line['sku'])
  if mismatches:
   error='Receipt supplier is not governed for materials: '+', '.join(sorted(mismatches));c.execute('UPDATE integration_imports SET status="failed",error=?,updated=CURRENT_TIMESTAMP WHERE id=?',(error,import_id));event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);c.commit();raise HTTPException(422,error)
  confirmed=[]
  for line in d['lines']:
   material=known[line['sku']];order=c.execute('SELECT * FROM confirmed_purchase_orders WHERE po_key=? AND sku_id=? AND status="confirmed" ORDER BY id LIMIT 1',(reference_key(d.get('po_ref','')),material['id'])).fetchone()
   if not order:
    if os.environ.get('NXZENAI_REQUIRE_CONFIRMED_PO')=='1':
     error=f'No confirmed purchase-order line for {d.get("po_ref","")}/{line["sku"]}';c.execute('UPDATE integration_imports SET status="failed",error=?,updated=CURRENT_TIMESTAMP WHERE id=?',(error,import_id));event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);c.commit();raise HTTPException(422,error)
    continue
   if order['supplier_key']!=supplier_key:raise HTTPException(422,f'Confirmed purchase-order supplier differs for {line["sku"]}')
   if order['received_qty']+line['quantity']>order['ordered_qty']+.0001:raise HTTPException(409,f'Receipt exceeds confirmed purchase-order quantity for {line["sku"]}')
   confirmed.append((order,line['quantity']))
  movement_ids=[]
  for line in d['lines']:
   sku_id=known[line['sku']]['id'];ref=f'DOCFLOW-{d["source_fingerprint"][:20]}-{line["sku"]}'
   movement_id=c.execute('INSERT INTO movements(sku_id,kind,qty,reference,reference_key,actor) VALUES(?,"receipt",?,?,?,?)',(sku_id,line['quantity'],ref,reference_key(ref),request.state.user)).lastrowid
   movement_ids.append(movement_id);event(c,request.state.user,f'import approved DocFlow receipt correlation={correlation}','movement',movement_id)
  for order,quantity in confirmed:
   received=order['received_qty']+quantity;status='closed' if received>=order['ordered_qty']-.0001 else 'confirmed';c.execute('UPDATE confirmed_purchase_orders SET received_qty=?,status=?,updated=CURRENT_TIMESTAMP WHERE id=?',(received,status,order['id']))
  response={'import_id':import_id,'imported':len(d['lines']),'document_id':payload.document_id,'movement_ids':movement_ids,'source_id':d['source_id'],'source_fingerprint':d['source_fingerprint'],'correlation_id':correlation,'status':'committed','idempotent_replay':False}
  c.execute('UPDATE integration_imports SET status="committed",response_json=?,updated=CURRENT_TIMESTAMP WHERE id=?',(json.dumps(response,sort_keys=True),import_id));event(c,request.state.user,f'integration committed correlation={correlation}','integration',import_id)
  c.commit()
 return response
@app.get('/api/integrations/copilot/preview')
def copilot_preview(request:Request):
 require_roles(request,'admin','operator')
 result=source_get(os.environ.get('NXZENAI_COPILOT_URL','http://copilot.industrial-suite.invalid'),'/api/integration/v1/production')
 if result.get('contract_version')!='v1':raise HTTPException(502,'Unsupported Copilot contract version')
 rows=result['records']
 return {'records':rows,'notes':'Production output is not automatically the quantity of material consumed. Define units per finished unit and confirm each import.'}
class ProductionUsage(BaseModel):
 production_id:int
 sku_id:int
 units_per_finished:float=Field(gt=0,le=1e5)
@app.post('/api/integrations/copilot/consume')
def import_consumption(x:ProductionUsage,request:Request):
 require_roles(request,'admin','operator')
 correlation='nx-'+secrets.token_hex(16)
 record=source_get(os.environ.get('NXZENAI_COPILOT_URL','http://copilot.industrial-suite.invalid'),f'/api/integration/v1/production/{x.production_id}',correlation)
 if record.get('contract_version')!='v1' or record.get('source_system')!='industrial-copilot':raise HTTPException(502,'Invalid Copilot production contract')
 quantity=round(record['actual']*x.units_per_finished,4)
 request_data={'production_id':x.production_id,'sku_id':x.sku_id,'units_per_finished':x.units_per_finished};target_key=f'sku:{x.sku_id}'
 idempotency_key=hashlib.sha256(('copilot|'+record['source_id']+'|'+target_key).encode()).hexdigest()
 with conn() as c:
  c.execute('BEGIN IMMEDIATE')
  skurow(c,x.sku_id)
  existing=import_status(c,'industrial-copilot',record['source_id'],target_key);replay=replay_or_conflict(existing,record['source_fingerprint'],request_data)
  if replay:c.rollback();return replay
  if existing:c.execute('UPDATE integration_imports SET status="processing",correlation_id=?,error=NULL,updated=CURRENT_TIMESTAMP WHERE id=?',(correlation,existing['id']));import_id=existing['id']
  else:import_id=c.execute('INSERT INTO integration_imports(source_system,source_type,source_id,source_fingerprint,target_key,idempotency_key,correlation_id,status,request_json,actor) VALUES(?,?,?,?,?,?,?,"processing",?,?)',('industrial-copilot',record['source_type'],record['source_id'],record['source_fingerprint'],target_key,idempotency_key,correlation,json.dumps(request_data,sort_keys=True),request.state.user)).lastrowid
  if stock(c,x.sku_id)<quantity:
   error='Insufficient stock for estimated consumption';c.execute('UPDATE integration_imports SET status="failed",error=?,updated=CURRENT_TIMESTAMP WHERE id=?',(error,import_id));event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);c.commit();raise HTTPException(409,error)
  ref=f'COPILOT-{record["source_fingerprint"][:20]}-SKU-{x.sku_id}'
  id=c.execute('INSERT INTO movements(sku_id,kind,qty,reference,reference_key,actor) VALUES(?,"consumption",?,?,?,?)',(x.sku_id,-quantity,ref,reference_key(ref),request.state.user)).lastrowid
  response={'import_id':import_id,'movement_id':id,'quantity':quantity,'reference':ref,'source_id':record['source_id'],'source_fingerprint':record['source_fingerprint'],'correlation_id':correlation,'status':'committed','idempotent_replay':False}
  event(c,request.state.user,f'confirmed production consumption factor {x.units_per_finished} correlation={correlation}','movement',id);c.execute('UPDATE integration_imports SET status="committed",response_json=?,updated=CURRENT_TIMESTAMP WHERE id=?',(json.dumps(response,sort_keys=True),import_id));event(c,request.state.user,f'integration committed correlation={correlation}','integration',import_id);c.commit()
 return response

@app.get('/api/integrations/history')
def integration_history(request:Request):
 require_roles(request,'admin','operator','reviewer')
 with conn() as c:return [dict(x) for x in c.execute('SELECT id,source_system,source_type,source_id,source_fingerprint,target_key,correlation_id,status,error,actor,created,updated,response_json FROM integration_imports ORDER BY id DESC LIMIT 200')]

@app.get('/api/forecast/evaluation.csv')
def forecast_evaluation():
 with conn() as c:
  rows=[]
  for material in c.execute('SELECT id,sku FROM skus ORDER BY sku'):
   result=forecast(c,material['id']);rows.append({'sku':material['sku'],'ready':result.get('ready',False),'observations':result.get('observations',0),'selected_model':result.get('model',''),'validation_mae':result.get('validation_mae',''),'naive_baseline_mae':result.get('baseline_mae',''),'customer_validation':'PENDING'})
 output=io.StringIO();fields=['sku','ready','observations','selected_model','validation_mae','naive_baseline_mae','customer_validation'];writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows(rows);return StreamingResponse(iter([output.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="inventory-forecast-evaluation.csv"'})

from security import install_security
audit_event=install_security(app,DB,BASE)
