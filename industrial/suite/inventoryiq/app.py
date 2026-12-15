from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from statistics import mean
import os, csv, io, math, hashlib, re, unicodedata, json, secrets
import httpx
from security import require_roles

BASE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(BASE.parent))
from shared.csv_security import neutralize_csv_row
from pymongo import UpdateOne
from shared.storage import ASCENDING,DESCENDING,DuplicateKeyError,Store,index as _ix,now_text,register_indexes,unique as _ux
app=FastAPI(title='NxZenAI InventoryIQ',version='4.0.0')
app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')

def reference_key(value):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',value or '')).strip().casefold()

# MongoDB collections (former inventory.db tables): inventory_skus, inventory_movements,
# inventory_demand, inventory_requisitions, inventory_audit, inventory_integration_imports,
# inventory_supplier_material_mappings, inventory_receipt_supplier_exceptions,
# inventory_confirmed_purchase_orders. Integer ids are preserved. In the functions below the
# `c` argument that used to be a SQLite connection is an optional MongoDB session (None outside
# a transaction).
store=Store('inventory')
def _indexes(db):
 movements=store.col('movements');seen=set()
 for row in store.all('movements',{'$or':[{'reference_key':{'$in':[None,'']}}]},sort=[('id',ASCENDING)]):
  # Same one-time reference-key backfill the SQLite schema setup performed.
  key=reference_key(row['reference'])
  if store.exists('movements',{'sku_id':row['sku_id'],'reference_key':key,'id':{'$ne':row['id']}}) or (row['sku_id'],key) in seen:key=f'{key}\x1flegacy:{row["id"]}'
  movements.update_one({'id':row['id']},{'$set':{'reference_key':key}});seen.add((row['sku_id'],key))
 _ux(store.col('skus'),'sku')
 _ux(movements,['sku_id','kind','reference']);_ux(movements,['sku_id','reference_key'])
 _ux(movements,'reversal_of',partialFilterExpression={'reversal_of':{'$type':'number'}},name='ux_movements_reversal')
 _ux(store.col('demand'),['sku_id','day'])
 _ux(store.col('integration_imports'),'idempotency_key');_ux(store.col('integration_imports'),['source_system','source_id','target_key'])
 # Every import attempt gets a fresh correlation id (nx-<128-bit hex>), so it identifies exactly one ledger row.
 _ux(store.col('integration_imports'),'correlation_id')
 _ux(store.col('supplier_material_mappings'),['sku_id','supplier_key'])
 _ux(store.col('receipt_supplier_exceptions'),['source_fingerprint','sku_id','supplier_key'])
 _ux(store.col('confirmed_purchase_orders'),['source_system','po_key','sku_id']);_ix(store.col('confirmed_purchase_orders'),[('po_key',ASCENDING),('sku_id',ASCENDING)])
 _ix(store.col('requisitions'),[('sku_id',ASCENDING),('status',ASCENDING)])
 for table in ('skus','movements','demand','requisitions','audit','integration_imports','supplier_material_mappings','receipt_supplier_exceptions','confirmed_purchase_orders'):store.seed_counter(table)
register_indexes('inventory',_indexes)

def event(c,actor,name,entity,id):store.insert('audit',{'actor':actor,'event':name,'entity':entity,'entity_id':id,'created':now_text()},c)
def skurow(c,id):
 r=store.one('skus',{'id':id},session=c)
 if not r:raise HTTPException(404,'Material not found')
 return r
# SQLite summed REAL values left to right in its scan order (here the (sku_id, reference_key)
# index, then rowid); adding in the same order returns bit-identical balances.
def stock(c,id):return round(sum(x['qty'] for x in store.all('movements',{'sku_id':id},{'qty':1},sort=[('reference_key',ASCENDING),('id',ASCENDING)],session=c)),4)
def new_movement(c,sku_id,kind,qty,reference,actor,reversal_of=None):
 return store.insert('movements',{'sku_id':sku_id,'kind':kind,'qty':qty,'reference':reference,'actor':actor,'created':now_text(),'reference_key':reference_key(reference),'reversal_of':reversal_of},c)
def mark_import(c,import_id,**values):store.update('integration_imports',{'id':import_id},{**values,'updated':now_text()},c)
def forecast(c,id,horizon=14):
 history=[{'day':x['day'],'qty':x['qty']} for x in store.all('demand',{'sku_id':id},{'day':1,'qty':1},sort=[('day',ASCENDING)],session=c)]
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
 approved_requests=sum((x['qty'] for x in store.all('requisitions',{'sku_id':id,'status':'approved'},{'qty':1},sort=[('id',ASCENDING)],session=c)),0)
 incoming=round(sum((max(x['ordered_qty']-x['received_qty'],0) for x in store.all('confirmed_purchase_orders',{'sku_id':id,'status':'confirmed'},{'ordered_qty':1,'received_qty':1},sort=[('id',ASCENDING)],session=c)),0),4)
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
 catalog=store.all('skus',sort=[('sku',ASCENDING)]);by_id={x['id']:x for x in catalog}
 rows=[detail(None,x['id']) for x in catalog]
 requisitions=[{**r,'sku':by_id[r['sku_id']]['sku'],'name':by_id[r['sku_id']]['name']} for r in store.all('requisitions',sort=[('id',DESCENDING)]) if r['sku_id'] in by_id][:100]
 return {'items':rows,'metrics':{'sku_count':len(rows),'inventory_value':round(sum(x['stock_value'] for x in rows),2),'critical':sum(x['risk']=='critical' for x in rows),'warnings':sum(x['risk']=='warning' for x in rows),'suggested_orders':sum(x['suggested_order']>0 for x in rows)},'requisitions':requisitions}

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
 def work(c):
  id=store.insert('skus',m.model_dump(),c)
  event(c,request.state.user,'created','material',id);return id
 try:return {'id':store.transaction(work)}
 except DuplicateKeyError:raise HTTPException(409,'SKU already exists')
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
 def work(c):
  skurow(c,m.sku_id)
  change=-m.qty if m.kind=='consumption' else m.qty
  if stock(c,m.sku_id)+change < -1e-8:raise HTTPException(409,'Insufficient stock; negative inventory prohibited')
  id=new_movement(c,m.sku_id,m.kind,change,m.reference,request.state.user)
  event(c,request.state.user,m.kind,'movement',id);return id
 try:id=store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'Duplicate stock transaction reference')
 balance=stock(None,m.sku_id)
 return {'id':id,'balance':round(balance,2)}

class Reversal(BaseModel):
 reason:str=Field(min_length=5,max_length=500)

@app.post('/api/movements/{movement_id}/reverse')
def reverse_movement(movement_id:int,payload:Reversal,request:Request):
 require_roles(request,'admin','operator')
 def work(c):
  original=store.one('movements',{'id':movement_id},session=c)
  if not original:raise HTTPException(404,'Stock movement not found')
  if original['kind']=='adjustment' or original.get('reversal_of') is not None:raise HTTPException(409,'Adjustment movements cannot be reversed')
  if store.exists('movements',{'reversal_of':movement_id},c):raise HTTPException(409,'Stock movement is already reversed')
  correction=-original['qty']
  if stock(c,original['sku_id'])+correction < -1e-8:raise HTTPException(409,'Reversal would create negative inventory')
  ref=f'REVERSAL-{movement_id}'
  reversal_id=new_movement(c,original['sku_id'],'adjustment',correction,ref,request.state.user,movement_id)
  event(c,request.state.user,'reversed movement: '+payload.reason,'movement',reversal_id)
  return reversal_id,stock(c,original['sku_id'])
 try:reversal_id,balance=store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'Stock movement is already reversed')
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
 ids={x['sku']:x['id'] for x in store.all('skus',{},{'id':1,'sku':1})}
 missing=sorted({r[0] for r in normalized if r[0] not in ids})
 if missing:raise HTTPException(422,'Unknown SKUs: '+', '.join(missing[:8]))
 def work(c):
  # INSERT ... ON CONFLICT(sku_id,day) DO UPDATE SET qty=excluded.qty
  existing={(x['sku_id'],x['day']) for x in store.all('demand',{'sku_id':{'$in':sorted({ids[r[0]] for r in normalized})}},{'sku_id':1,'day':1},session=c)}
  updates=[UpdateOne({'sku_id':ids[sku],'day':day},{'$set':{'qty':qty}}) for sku,day,qty in normalized if (ids[sku],day) in existing]
  if updates:store.col('demand').bulk_write(updates,ordered=True,session=c)
  store.insert_many('demand',[{'sku_id':ids[sku],'day':day,'qty':qty} for sku,day,qty in normalized if (ids[sku],day) not in existing],c)
  event(c,request.state.user,'imported demand history','demand',len(normalized))
 store.transaction(work)
 return {'imported':len(normalized),'skus':len({r[0] for r in normalized}),'mode':'upsert-by-SKU-day','note':'Updated dates are replaced; import event recorded'}

@app.get('/api/demand/export.csv')
def export_demand():
 skus={x['id']:x['sku'] for x in store.all('skus',{},{'id':1,'sku':1})}
 rows=sorted(([skus[d['sku_id']],d['day'],d['qty']] for d in store.all('demand') if d['sku_id'] in skus),key=lambda r:(r[0],r[1]))
 out=io.StringIO();writer=csv.writer(out);writer.writerow(['sku','day','qty'])
 for r in rows:writer.writerow(neutralize_csv_row(list(r)))
 out.seek(0)
 return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=demand_history.csv'})

@app.get('/api/materials/{id}')
def material_detail(id:int):
 d=detail(None,id)
 d['movements']=store.all('movements',{'sku_id':id},sort=[('id',DESCENDING)],limit=80)
 return d
@app.get('/api/materials/{id}/scenario')
def scenario(id:int,demand_multiplier:float=1,supplier_delay:int=0):
 if not (.5<=demand_multiplier<=3) or not (0<=supplier_delay<=90):raise HTTPException(422,'Scenario values out of bounds')
 d=detail(None,id)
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
 def work(c):
  skurow(c,r.sku_id)
  overlapping=store.all('requisitions',{'sku_id':r.sku_id,'status':{'$in':['draft','approved']}},{'id':1,'qty':1,'status':1,'created_by':1,'created':1},sort=[('id',ASCENDING)],session=c)
  id=store.insert('requisitions',{'sku_id':r.sku_id,'qty':r.qty,'status':'draft','reason':r.reason,'created_by':request.state.user,'reviewed_by':None,'created':now_text(),'reviewed':None,'source':'manual'},c)
  event(c,request.state.user,'created','requisition',id);return id,overlapping
 id,overlapping=store.transaction(work)
 return {'id':id,'status':'draft','overlap_warning':{'message':'Open or approved requisitions already exist for this material; requests remain separate and require independent review.','overlapping_requisition_ids':[x['id'] for x in overlapping]} if overlapping else None}
class Decision(BaseModel):
 decision:str
 note:str=Field(min_length=3,max_length=500)
@app.post('/api/requisitions/{id}/decision')
def decide(id:int,d:Decision,request:Request):
 require_roles(request,'admin','reviewer')
 if d.decision not in ('approved','rejected'):raise HTTPException(422,'Invalid decision')
 def work(c):
  row=store.one('requisitions',{'id':id},session=c)
  if not row:raise HTTPException(404,'Requisition not found')
  if row['status']!='draft':raise HTTPException(409,'Requisition is already reviewed')
  # A separate reviewer identity is mandatory for maker-checker segregation.
  if row['created_by']==request.state.user:raise HTTPException(403,'Maker-checker separation: creator cannot approve their own requisition')
  if store.update('requisitions',{'id':id,'status':'draft'},{'status':d.decision,'reviewed_by':request.state.user,'reviewed':now_text()},c)!=1:raise HTTPException(409,'Requisition was reviewed concurrently')
  event(c,request.state.user,d.decision+': '+d.note,'requisition',id)
 store.transaction(work)
 return {'id':id,'status':d.decision}
@app.get('/api/requisitions/export.csv')
def requisition_export(request:Request):
 require_roles(request,'admin','operator','reviewer')
 skus={x['id']:x for x in store.all('skus',{},{'id':1,'sku':1,'name':1})}
 rows=[{'id':r['id'],'sku':skus[r['sku_id']]['sku'],'name':skus[r['sku_id']]['name'],'qty':r['qty'],'status':r['status'],'created_by':r['created_by'],'reviewed_by':r.get('reviewed_by'),'created':r['created']} for r in store.all('requisitions',{'status':'approved'},sort=[('id',ASCENDING)]) if r['sku_id'] in skus]
 out=io.StringIO();w=csv.writer(out);w.writerow(['id','sku','name','quantity','status','created_by','approved_by','created'])
 for row in rows:w.writerow(neutralize_csv_row(row.values()))
 return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment;filename=approved_requisitions.csv'})
@app.get('/api/audit')
def audit(request:Request):
 require_roles(request,'admin','reviewer')
 return store.all('audit',sort=[('id',DESCENDING)],limit=150)
@app.post('/api/demo/seed')
def seed(request:Request):
 require_roles(request,'admin')
 def work(c):
  if store.count('skus',session=c):raise HTTPException(409,'Demo can only be loaded into an empty catalog')
  today=datetime.now(timezone.utc).date()
  data=[('BRG-6203','Bearing 6203','Components','pcs',125,'Sri City Components Ltd',6,90,50,'Warehouse A',310,23),('SEAL-KIT','Hydraulic Seal Kit','Components','kit',580,'Precision Seals India',12,35,20,'Warehouse A',90,9),('STEEL-PLATE','Steel Plate 4mm','Raw Material','kg',85,'Metal One Processing',8,200,100,'Warehouse B',860,62),('CARTON-L','Export Carton Large','Packaging','pcs',28,'Oji Packaging',5,150,100,'Warehouse B',450,35),('FILTER-01','Industrial Filter','Consumable','pcs',310,'Industrial Supplies',14,40,20,'Warehouse A',62,7),('BRG-10','Bearing Assembly','Components','pcs',100,'Sri City Components Ltd',7,50,25,'Warehouse A',80,6),('BOLT-2','Industrial Bolt Kit','Components','pcs',150,'Sri City Components Ltd',7,50,25,'Warehouse A',75,5)]
  for sku,name,category,unit,cost,supplier,lead,safety,minimum,location,onhand,daily in data:
   id=store.insert('skus',{'sku':sku,'name':name,'category':category,'unit':unit,'unit_cost':cost,'supplier':supplier,'lead_days':lead,'safety_stock':safety,'min_order':minimum,'location':location},c)
   ref='DEMO-OPEN-'+sku
   new_movement(c,id,'opening',onhand,ref,request.state.user)
   history=[]
   for k in range(49):
    day=today-timedelta(days=48-k)
    amount=max(0,round(daily*(1+.20*math.sin(k/4)+.08*math.cos(k/3)+.12*k/49),1))
    history.append({'sku_id':id,'day':str(day),'qty':amount})
   store.insert_many('demand',history,c)
  event(c,request.state.user,'demo data seeded','catalog',0);return data
 data=store.transaction(work)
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
 return store.one('integration_imports',{'source_system':source_system,'source_id':source_id,'target_key':target_key},session=c)

def replay_or_conflict(existing,fingerprint,request_data):
 if not existing:return None
 if existing['source_fingerprint']!=fingerprint:raise HTTPException(409,'Source fingerprint changed after a previous import attempt')
 if json.loads(existing['request_json'])!=request_data:raise HTTPException(409,'Source record was already imported with different parameters')
 if existing['status']=='committed':return {**json.loads(existing['response_json']),'idempotent_replay':True}
 return None
@app.get('/api/integrations/docflow/preview')
def docflow_preview(request:Request):
 require_roles(request,'admin','operator')
 result=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://127.0.0.1:8101'),'/api/integration/v1/receipts')
 if result.get('contract_version')!='v1':raise HTTPException(502,'Unsupported DocFlow contract version')
 docs=result['receipts']
 if True:
  c=None;known={x['sku']:x['id'] for x in store.all('skus',{},{'id':1,'sku':1})}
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
 def work(c):
  created=mappings=0
  if True:
   for line in payload.lines:
    existing=store.one('skus',{'sku':line.sku},session=c)
    if existing:
     if reference_key(existing['supplier'])!=reference_key(line.supplier):raise HTTPException(409,f'Existing material {line.sku} has a different governed supplier')
     sku_id=existing['id']
    else:
     sku_id=store.insert('skus',line.model_dump(exclude={'alternate_suppliers'}),c);created+=1;event(c,request.state.user,'imported governed material master','sku',sku_id)
    for supplier in line.alternate_suppliers:
     supplier=supplier.strip()
     if not supplier:continue
     if not store.exists('supplier_material_mappings',{'sku_id':sku_id,'supplier_key':reference_key(supplier)},c):  # INSERT OR IGNORE
      store.insert('supplier_material_mappings',{'sku_id':sku_id,'supplier':supplier,'supplier_key':reference_key(supplier),'reason':'Approved material-master import','approved_by':request.state.user,'created':now_text()},c);mappings+=1
  return created,mappings
 created,mappings=store.transaction(work)
 return {'created':created,'supplier_mappings_created':mappings,'materials_processed':len(payload.lines)}

class ConfirmedPOLine(BaseModel):
 source_system:str=Field(min_length=2,max_length=80);po_number:str=Field(min_length=1,max_length=100);sku:str=Field(min_length=1,max_length=80);supplier:str=Field(min_length=2,max_length=160);ordered_qty:float=Field(gt=0);status:str='confirmed';source_fingerprint:str=Field(min_length=16,max_length=128)
class ConfirmedPOImport(BaseModel):lines:list[ConfirmedPOLine]
@app.post('/api/purchase-orders/confirmed/import')
def import_confirmed_orders(payload:ConfirmedPOImport,request:Request):
 require_roles(request,'admin','reviewer')
 if not payload.lines or len(payload.lines)>10000:raise HTTPException(422,'Confirmed PO import must contain 1 to 10000 lines')
 def work(c):
  created=replayed=0
  if True:
   known={row['sku']:row for row in store.all('skus',session=c)}
   for line in payload.lines:
    if line.status not in ('confirmed','closed','cancelled'):raise HTTPException(422,'Invalid confirmed purchase-order status')
    if line.sku not in known:raise HTTPException(422,f'Unknown SKU: {line.sku}')
    material=known[line.sku]
    if reference_key(line.supplier)!=reference_key(material['supplier']) and not store.exists('supplier_material_mappings',{'sku_id':material['id'],'supplier_key':reference_key(line.supplier)},c):raise HTTPException(422,f'Purchase-order supplier is not governed for {line.sku}')
    existing=store.one('confirmed_purchase_orders',{'source_system':line.source_system,'po_key':reference_key(line.po_number),'sku_id':material['id']},session=c)
    values=(line.supplier,reference_key(line.supplier),line.ordered_qty,line.status,line.source_fingerprint)
    if existing:
     if (existing['supplier'],existing['supplier_key'],existing['ordered_qty'],existing['status'],existing['source_fingerprint'])!=values:raise HTTPException(409,f'Confirmed purchase order changed after import: {line.po_number}/{line.sku}')
     replayed+=1;continue
    stamp=now_text();item=store.insert('confirmed_purchase_orders',{'source_system':line.source_system,'po_number':line.po_number,'po_key':reference_key(line.po_number),'sku_id':material['id'],'supplier':values[0],'supplier_key':values[1],'ordered_qty':values[2],'received_qty':0,'status':values[3],'source_fingerprint':values[4],'actor':request.state.user,'created':stamp,'updated':stamp},c);created+=1;event(c,request.state.user,'imported confirmed purchase-order line','confirmed_po',item)
  return created,replayed
 created,replayed=store.transaction(work)
 return {'created':created,'idempotent_replays':replayed,'processed':len(payload.lines)}

@app.get('/api/purchase-orders/confirmed')
def confirmed_orders():
 skus={x['id']:x['sku'] for x in store.all('skus',{},{'id':1,'sku':1})}
 return [{**p,'sku':skus[p['sku_id']]} for p in store.all('confirmed_purchase_orders',sort=[('id',DESCENDING)]) if p['sku_id'] in skus]
class SupplierMapping(BaseModel):
 supplier:str=Field(min_length=2,max_length=160)
 reason:str=Field(min_length=5,max_length=500)
@app.post('/api/materials/{sku_id}/suppliers')
def approve_supplier_mapping(sku_id:int,payload:SupplierMapping,request:Request):
 require_roles(request,'admin','reviewer')
 supplier=payload.supplier.strip();key=reference_key(supplier)
 skurow(None,sku_id)
 def work(c):
  mapping=store.insert('supplier_material_mappings',{'sku_id':sku_id,'supplier':supplier,'supplier_key':key,'reason':payload.reason,'approved_by':request.state.user,'created':now_text()},c)
  event(c,request.state.user,f'approved alternate supplier mapping: {payload.reason}','supplier_mapping',mapping)
 try:store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'Supplier is already governed for this material')
 return {'sku_id':sku_id,'supplier':supplier,'status':'approved'}
class SupplierException(BaseModel):
 document_id:int
 sku_id:int
 reason:str=Field(min_length=5,max_length=500)
@app.post('/api/integrations/docflow/supplier-exceptions')
def approve_receipt_supplier_exception(payload:SupplierException,request:Request):
 require_roles(request,'admin','reviewer')
 correlation='nx-'+secrets.token_hex(16)
 d=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://127.0.0.1:8101'),f'/api/integration/v1/receipts/{payload.document_id}',correlation)
 if d.get('contract_version')!='v1' or d.get('source_system')!='docflow' or d.get('status')!='approved':raise HTTPException(502,'Invalid DocFlow receipt contract')
 material=skurow(None,payload.sku_id)
 if material['sku'] not in {line['sku'] for line in d['lines']}:raise HTTPException(422,'Material is not present on this receipt')
 supplier=(d.get('vendor') or '').strip();key=reference_key(supplier)
 if key==reference_key(material['supplier']) or store.exists('supplier_material_mappings',{'sku_id':payload.sku_id,'supplier_key':key}):raise HTTPException(409,'Supplier is already governed for this material; no exception is needed')
 def work(c):
  exception_id=store.insert('receipt_supplier_exceptions',{'source_id':d['source_id'],'source_fingerprint':d['source_fingerprint'],'sku_id':payload.sku_id,'supplier':supplier,'supplier_key':key,'reason':payload.reason,'approved_by':request.state.user,'created':now_text()},c)
  event(c,request.state.user,f'approved receipt-specific supplier exception: {payload.reason}','supplier_exception',exception_id)
 try:store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'This receipt supplier exception is already approved')
 return {'document_id':payload.document_id,'sku_id':payload.sku_id,'supplier':supplier,'status':'approved_exception'}
@app.post('/api/integrations/docflow/import')
def docflow_import(payload:ImportGRN,request:Request):
 require_roles(request,'admin','operator')
 correlation='nx-'+secrets.token_hex(16)
 d=source_get(os.environ.get('NXZENAI_DOCFLOW_URL','http://127.0.0.1:8101'),f'/api/integration/v1/receipts/{payload.document_id}',correlation)
 if d.get('contract_version')!='v1' or d.get('source_system')!='docflow' or d.get('status')!='approved':raise HTTPException(502,'Invalid DocFlow receipt contract')
 request_data={'document_id':payload.document_id};idempotency_key=hashlib.sha256(('docflow|'+d['source_id']+'|stock').encode()).hexdigest()
 def work(c):
  # Failure paths that SQLite committed before raising are returned as ('failed', status, error)
  # so the failed import record and its audit event are committed before the HTTP error.
  existing=import_status(c,'docflow',d['source_id'],'stock');replay=replay_or_conflict(existing,d['source_fingerprint'],request_data)
  if replay:return 'replay',replay
  if existing:mark_import(c,existing['id'],status='processing',correlation_id=correlation,error=None);import_id=existing['id']
  else:stamp=now_text();import_id=store.insert('integration_imports',{'source_system':'docflow','source_type':d['source_type'],'source_id':d['source_id'],'source_fingerprint':d['source_fingerprint'],'target_key':'stock','idempotency_key':idempotency_key,'correlation_id':correlation,'status':'processing','request_json':json.dumps(request_data,sort_keys=True),'response_json':None,'error':None,'actor':request.state.user,'created':stamp,'updated':stamp},c)
  def failed(status,error):
   mark_import(c,import_id,status='failed',error=error);event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);return 'failed',(status,error)
  known={x['sku']:x for x in store.all('skus',session=c)};missing=sorted({line['sku'] for line in d['lines'] if line['sku'] not in known})
  if missing:return failed(422,'Unknown SKUs: '+', '.join(missing))
  supplier=(d.get('vendor') or '').strip();supplier_key=reference_key(supplier);mismatches=[]
  for line in d['lines']:
   material=known[line['sku']];governed=supplier_key==reference_key(material['supplier']) or store.exists('supplier_material_mappings',{'sku_id':material['id'],'supplier_key':supplier_key},c)
   exception=store.exists('receipt_supplier_exceptions',{'source_fingerprint':d['source_fingerprint'],'sku_id':material['id'],'supplier_key':supplier_key},c)
   if not governed and not exception:mismatches.append(line['sku'])
  if mismatches:return failed(422,'Receipt supplier is not governed for materials: '+', '.join(sorted(mismatches)))
  confirmed=[]
  for line in d['lines']:
   material=known[line['sku']];order=store.one('confirmed_purchase_orders',{'po_key':reference_key(d.get('po_ref','')),'sku_id':material['id'],'status':'confirmed'},sort=[('id',ASCENDING)],session=c)
   if not order:
    if os.environ.get('NXZENAI_REQUIRE_CONFIRMED_PO')=='1':
     return failed(422,f'No confirmed purchase-order line for {d.get("po_ref","")}/{line["sku"]}')
    continue
   if order['supplier_key']!=supplier_key:raise HTTPException(422,f'Confirmed purchase-order supplier differs for {line["sku"]}')
   if order['received_qty']+line['quantity']>order['ordered_qty']+.0001:raise HTTPException(409,f'Receipt exceeds confirmed purchase-order quantity for {line["sku"]}')
   confirmed.append((order,line['quantity']))
  movement_ids=[]
  for line in d['lines']:
   sku_id=known[line['sku']]['id'];ref=f'DOCFLOW-{d["source_fingerprint"][:20]}-{line["sku"]}'
   movement_id=new_movement(c,sku_id,'receipt',line['quantity'],ref,request.state.user)
   movement_ids.append(movement_id);event(c,request.state.user,f'import approved DocFlow receipt correlation={correlation}','movement',movement_id)
  for order,quantity in confirmed:
   received=order['received_qty']+quantity;status='closed' if received>=order['ordered_qty']-.0001 else 'confirmed';store.update('confirmed_purchase_orders',{'id':order['id']},{'received_qty':received,'status':status,'updated':now_text()},c)
  response={'import_id':import_id,'imported':len(d['lines']),'document_id':payload.document_id,'movement_ids':movement_ids,'source_id':d['source_id'],'source_fingerprint':d['source_fingerprint'],'correlation_id':correlation,'status':'committed','idempotent_replay':False}
  mark_import(c,import_id,status='committed',response_json=json.dumps(response,sort_keys=True));event(c,request.state.user,f'integration committed correlation={correlation}','integration',import_id)
  return 'committed',response
 outcome,result=store.transaction(work)
 if outcome=='failed':raise HTTPException(*result)
 response=result
 return response
@app.get('/api/integrations/copilot/preview')
def copilot_preview(request:Request):
 require_roles(request,'admin','operator')
 result=source_get(os.environ.get('NXZENAI_COPILOT_URL','http://127.0.0.1:8102'),'/api/integration/v1/production')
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
 record=source_get(os.environ.get('NXZENAI_COPILOT_URL','http://127.0.0.1:8102'),f'/api/integration/v1/production/{x.production_id}',correlation)
 if record.get('contract_version')!='v1' or record.get('source_system')!='industrial-copilot':raise HTTPException(502,'Invalid Copilot production contract')
 quantity=round(record['actual']*x.units_per_finished,4)
 request_data={'production_id':x.production_id,'sku_id':x.sku_id,'units_per_finished':x.units_per_finished};target_key=f'sku:{x.sku_id}'
 idempotency_key=hashlib.sha256(('copilot|'+record['source_id']+'|'+target_key).encode()).hexdigest()
 def work(c):
  skurow(c,x.sku_id)
  existing=import_status(c,'industrial-copilot',record['source_id'],target_key);replay=replay_or_conflict(existing,record['source_fingerprint'],request_data)
  if replay:return 'replay',replay
  if existing:mark_import(c,existing['id'],status='processing',correlation_id=correlation,error=None);import_id=existing['id']
  else:stamp=now_text();import_id=store.insert('integration_imports',{'source_system':'industrial-copilot','source_type':record['source_type'],'source_id':record['source_id'],'source_fingerprint':record['source_fingerprint'],'target_key':target_key,'idempotency_key':idempotency_key,'correlation_id':correlation,'status':'processing','request_json':json.dumps(request_data,sort_keys=True),'response_json':None,'error':None,'actor':request.state.user,'created':stamp,'updated':stamp},c)
  if stock(c,x.sku_id)<quantity:
   error='Insufficient stock for estimated consumption';mark_import(c,import_id,status='failed',error=error);event(c,request.state.user,f'integration failed {correlation}: {error}','integration',import_id);return 'failed',(409,error)
  ref=f'COPILOT-{record["source_fingerprint"][:20]}-SKU-{x.sku_id}'
  id=new_movement(c,x.sku_id,'consumption',-quantity,ref,request.state.user)
  response={'import_id':import_id,'movement_id':id,'quantity':quantity,'reference':ref,'source_id':record['source_id'],'source_fingerprint':record['source_fingerprint'],'correlation_id':correlation,'status':'committed','idempotent_replay':False}
  event(c,request.state.user,f'confirmed production consumption factor {x.units_per_finished} correlation={correlation}','movement',id);mark_import(c,import_id,status='committed',response_json=json.dumps(response,sort_keys=True));event(c,request.state.user,f'integration committed correlation={correlation}','integration',import_id)
  return 'committed',response
 outcome,result=store.transaction(work)
 if outcome=='failed':raise HTTPException(*result)
 response=result
 return response

@app.get('/api/integrations/history')
def integration_history(request:Request):
 require_roles(request,'admin','operator','reviewer')
 columns=('id','source_system','source_type','source_id','source_fingerprint','target_key','correlation_id','status','error','actor','created','updated','response_json')
 return [{k:x.get(k) for k in columns} for x in store.all('integration_imports',sort=[('id',DESCENDING)],limit=200)]

@app.get('/api/forecast/evaluation.csv')
def forecast_evaluation():
 if True:
  rows=[];c=None
  for material in store.all('skus',{},{'id':1,'sku':1},sort=[('sku',ASCENDING)]):
   result=forecast(c,material['id']);rows.append({'sku':material['sku'],'ready':result.get('ready',False),'observations':result.get('observations',0),'selected_model':result.get('model',''),'validation_mae':result.get('validation_mae',''),'naive_baseline_mae':result.get('baseline_mae',''),'customer_validation':'PENDING'})
 output=io.StringIO();fields=['sku','ready','observations','selected_model','validation_mae','naive_baseline_mae','customer_validation'];writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows(rows);return StreamingResponse(iter([output.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="inventory-forecast-evaluation.csv"'})

from security import install_security
audit_event=install_security(app,store,BASE)
