from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import HTMLResponse,StreamingResponse,Response
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from datetime import datetime,timezone
import os,csv,io,json,hashlib,math,hmac
from fastapi import Request
from pydantic import BaseModel,Field
import pandas as pd
from security import require_roles
BASE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(BASE.parent))
from shared.csv_security import neutralize_csv_row
from shared.storage import ASCENDING,DESCENDING,DuplicateKeyError,Store,index as _ix,now_text,register_indexes,unique as _ux
app=FastAPI(title='NxZenAI Industrial Copilot',version='4.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
FIELDS=['date','shift','line','planned','actual','defects','downtime_min']
OPTIONAL=['downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds']
# MongoDB collections (former copilot.db tables): copilot_batches, copilot_production,
# copilot_action_events, copilot_corrective_actions, copilot_batch_sources (_id = batch_id),
# copilot_integration_events. Integer ids are preserved; rows keep every former column.
store=Store('copilot')
def _indexes(db):
 # One batch per source file: the SHA-256 of the uploaded CSV is unique (NULL-safe like SQLite).
 _ux(store.col('batches'),'sha256',name='ux_batches_sha256',partialFilterExpression={'sha256':{'$type':'string'}})
 _ix(store.col('production'),[('batch_id',ASCENDING),('date',ASCENDING),('shift',ASCENDING)])
 _ix(store.col('production'),[('date',ASCENDING),('shift',ASCENDING),('line',ASCENDING)])
 _ix(store.col('corrective_actions'),'batch_id')
 _ix(store.col('action_events'),'action_id');_ix(store.col('integration_events'),'correlation_id')
 for table in ('batches','production','action_events','corrective_actions','integration_events'):store.seed_counter(table)
register_indexes('copilot',_indexes)
@app.get('/',response_class=HTMLResponse)
def index():return (BASE/'static'/'index.html').read_text()
@app.get('/api/health')
def health():return {'status':'healthy','service':'industrial-copilot'}
@app.post('/api/production/upload')
async def upload(request:Request,file:UploadFile=File(...)):
 require_roles(request,'admin','operator','uploader')
 if not (file.filename or '').lower().endswith('.csv'):raise HTTPException(415,'CSV required')
 raw=await file.read(2_000_001)
 if len(raw)>2_000_000:raise HTTPException(413,'CSV exceeds 2 MB')
 try:
  frame=pd.read_csv(io.BytesIO(raw),dtype={'date':str,'shift':str,'line':str});frame.columns=[c.strip() for c in frame.columns]
  if not all(x in frame.columns for x in FIELDS) or any(x not in FIELDS+OPTIONAL for x in frame.columns):raise ValueError('Required columns: '+', '.join(FIELDS)+'; optional: '+', '.join(OPTIONAL))
  if frame[FIELDS].isna().any().any():raise ValueError('Required fields cannot be missing')
  frame['shift']=frame['shift'].str.strip().str.upper()
  frame['line']=frame['line'].str.strip()
  if not frame['shift'].str.fullmatch(r'[A-Z0-9_-]{1,20}').all() or not frame['line'].str.fullmatch(r'[A-Za-z0-9 _-]{1,60}').all():raise ValueError('Shift or line identifier invalid')
  if frame.duplicated(subset=['date','shift','line']).any():raise ValueError('Duplicate date/shift/line records within this upload')
  if frame.empty or len(frame)>10000:raise ValueError('Upload 1 to 10,000 rows')
  for col in ('planned','actual','defects','downtime_min'):frame[col]=pd.to_numeric(frame[col],errors='raise')
  for col in ('planned','actual','defects'):
   if (frame[col]%1!=0).any():raise ValueError(col+' must be whole numbers')
  numeric=('planned','actual','defects','downtime_min')
  if frame[list(numeric)].isna().any().any() or not frame[list(numeric)].map(math.isfinite).all().all():raise ValueError('Numeric fields must be finite')
  if (frame[['planned','actual','defects']]<0).any().any() or (frame[['planned','actual','defects']]>1_000_000_000).any().any() or (frame['downtime_min']<0).any() or (frame['downtime_min']>10080).any() or (frame['defects']>frame['actual']).any():raise ValueError('Invalid production range or defects exceed actual production')
  if pd.to_datetime(frame['date'],format='%Y-%m-%d',errors='coerce').isna().any():raise ValueError('Dates must be YYYY-MM-DD')
  if 'downtime_reason' not in frame:frame['downtime_reason']='Unspecified'
  frame['downtime_reason']=frame['downtime_reason'].fillna('Unspecified').astype(str).str.strip().str.slice(0,80)
  for col in ('planned_time_min','run_time_min','ideal_cycle_seconds'):
   if col not in frame:frame[col]=float('nan')
   else:frame[col]=pd.to_numeric(frame[col],errors='raise')
  for _,r in frame.iterrows():
   vals=[r[x] for x in ('planned_time_min','run_time_min','ideal_cycle_seconds')]
   if any(pd.notna(v) for v in vals):
    if any(pd.isna(v) or not math.isfinite(float(v)) or v<=0 for v in vals) or r.planned_time_min>10080 or r.run_time_min>10080 or r.ideal_cycle_seconds>86400 or r.run_time_min>r.planned_time_min or abs((r.planned_time_min-r.run_time_min)-r.downtime_min)>.01 or (r.actual*r.ideal_cycle_seconds/60)>r.run_time_min+0.000001:
     raise ValueError('Invalid OEE inputs; require finite positive bounded times, downtime = planned time - run time, and ideal output time <= run time')
  if frame[['shift','line']].isna().any().any():raise ValueError('Shift and line cannot be missing')
 except Exception as e:raise HTTPException(422,str(e))
 digest=hashlib.sha256(raw).hexdigest()
 rows=[{'batch_id':None,'date':str(r.date),'shift':str(r.shift),'line':str(r.line),'planned':int(r.planned),'actual':int(r.actual),'defects':int(r.defects),'downtime_min':float(r.downtime_min),'downtime_reason':str(r.downtime_reason),'planned_time_min':None if pd.isna(r.planned_time_min) else float(r.planned_time_min),'run_time_min':None if pd.isna(r.run_time_min) else float(r.run_time_min),'ideal_cycle_seconds':None if pd.isna(r.ideal_cycle_seconds) else float(r.ideal_cycle_seconds)} for r in frame.itertuples(index=False)]
 def work(s):
  if store.exists('batches',{'sha256':digest},s):raise HTTPException(409,'This CSV file was already imported')
  existing={(r['date'],r['shift'],r['line'].casefold()) for r in store.all('production',{},{'date':1,'shift':1,'line':1},session=s)}
  if any((x['date'],x['shift'],x['line'].casefold()) in existing for x in rows):
   raise HTTPException(409,'One or more date/shift/line records already exist in another batch; prevent double counting by correcting or using a new reporting interval')
  batch=store.insert('batches',{'filename':Path(file.filename).name,'created':datetime.now(timezone.utc).isoformat(),'sha256':digest},s)
  store.insert('batch_sources',{'batch_id':batch,'content_type':file.content_type or 'text/csv','sha256':digest,'size':len(raw),'content':raw,'created':now_text()},s,key=batch)
  for x in rows:x['batch_id']=batch
  store.insert_many('production',rows,s)
  return batch
 try:batch=store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'This CSV file was already imported')
 audit_event(request.state.user,'uploaded production batch '+str(batch))
 return {'batch_id':batch,'rows':len(frame)}
def record_oee(record):
 required=('planned_time_min','run_time_min','ideal_cycle_seconds')
 if any(record.get(field) is None for field in required):return None
 planned=float(record['planned_time_min']);runtime=float(record['run_time_min']);ideal_cycle=float(record['ideal_cycle_seconds'])
 if planned<=0 or runtime<=0 or ideal_cycle<=0 or runtime>planned or record['actual']<0 or record['defects']<0 or record['defects']>record['actual']:return None
 availability=runtime/planned;performance=(record['actual']*ideal_cycle/60)/runtime;quality=(record['actual']-record['defects'])/record['actual'] if record['actual'] else 0
 return {'availability_pct':round(availability*100,2),'performance_pct':round(performance*100,2),'quality_pct':round(quality*100,2),'oee_pct':round(availability*performance*quality*100,2)}

@app.get('/api/report')
def report(batch_id:int|None=None,line:str|None=None,shift:str|None=None):
 latest=store.one('batches',{},{'id':1},sort=[('id',DESCENDING)])
 if not latest:return {'empty':True,'message':'Upload a CSV or load the included sample dataset'}
 if batch_id is None:batch_id=latest['id']
 batch=store.one('batches',{'id':batch_id})
 if not batch:raise HTTPException(404,'Batch not found')
 columns=('date','shift','line','planned','actual','defects','downtime_min','downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds')
 records=[{k:r.get(k) for k in columns} for r in store.all('production',{'batch_id':batch_id},sort=[('date',ASCENDING),('shift',ASCENDING),('id',ASCENDING)])]
 if line:records=[r for r in records if r['line']==line]
 if shift:records=[r for r in records if r['shift']==shift]
 planned=sum(x['planned'] for x in records);actual=sum(x['actual'] for x in records);defects=sum(x['defects'] for x in records);down=sum(x['downtime_min'] for x in records)
 def summarize(field):
  acc={}
  for x in records:
   k=x[field];z=acc.setdefault(k,{'name':k,'planned':0,'actual':0,'defects':0,'downtime_min':0})
   for f in ('planned','actual','defects','downtime_min'):z[f]+=x[f]
  return sorted(acc.values(),key=lambda x:x['name'])
 reasons={}
 for r in records:
  key=r['downtime_reason'] or 'Unspecified';reasons[key]=reasons.get(key,0)+r['downtime_min']
 pareto=[{'reason':k,'minutes':round(v,2)} for k,v in sorted(reasons.items(),key=lambda x:-x[1])]
 oee=None
 if records and all(record_oee(x) is not None for x in records):
  tplan=sum(x['planned_time_min'] for x in records);trun=sum(x['run_time_min'] for x in records)
  ideal=sum(x['actual']*x['ideal_cycle_seconds']/60 for x in records)
  availability=trun/tplan;performance=ideal/trun if trun else 0;quality=(actual-defects)/actual if actual else 0
  oee={'availability_pct':round(availability*100,2),'performance_pct':round(performance*100,2),'quality_pct':round(quality*100,2),'oee_pct':round(availability*performance*quality*100,2)}
 kpi={'planned':planned,'actual':actual,'variance':actual-planned,'attainment_pct':round(actual/planned*100,2) if planned else None,'defect_rate_pct':round(defects/actual*100,2) if actual else None,'downtime_min':down,'records':len(records)}
 notes=[f'{actual:,} units recorded against a plan of {planned:,}.',f'{defects:,} recorded defects, {round(defects/actual*100,2) if actual else "N/A"}% of actual output.',f'{down:g} minutes of reported downtime.']
 if planned:notes.append(f'Production was {abs(actual-planned):,} units '+('below' if actual<planned else 'above')+' plan.' if actual!=planned else 'Production matched the plan.')
 daily={}
 for row in records:
  item=daily.setdefault(row['date'],{'date':row['date'],'planned':0,'actual':0,'defects':0,'downtime_min':0})
  for key in ('planned','actual','defects','downtime_min'):item[key]+=row[key]
 flags=[]
 if kpi['attainment_pct'] is not None and kpi['attainment_pct']<95:flags.append({'severity':'high','title':'Production below 95% target','evidence':f"{kpi['attainment_pct']}% attainment"})
 if kpi['defect_rate_pct'] is not None and kpi['defect_rate_pct']>3:flags.append({'severity':'high','title':'Defect rate exceeds 3%','evidence':f"{kpi['defect_rate_pct']}% defect rate"})
 if down>60:flags.append({'severity':'medium','title':'High downtime recorded','evidence':f'{down:g} minutes downtime'})
 return {'daily_trends':sorted(daily.values(),key=lambda r:r['date']),'alerts':flags,'empty':False,'batch':dict(batch),'kpi':kpi,'notes':notes,'by_shift':summarize('shift'),'by_line':summarize('line'),'downtime_pareto':pareto,'oee':oee,'filters':{'line':line,'shift':shift},'records':records}
@app.post('/api/sample/load')
async def sample(request:Request):
 require_roles(request,'admin','operator','uploader')
 raw=(BASE/'samples'/'production.csv').read_bytes()
 return await upload(request,UploadFile(filename='sample_production.csv',file=io.BytesIO(raw)))
class ActionIn(BaseModel):
 batch_id:int
 line:str=Field(min_length=1,max_length=60)
 title:str=Field(min_length=5,max_length=250)
 owner:str=Field(min_length=1,max_length=80)
@app.post('/api/actions')
def add_action(data:ActionIn,request:Request):
 require_roles(request,'admin','operator')
 if not store.exists('batches',{'id':data.batch_id}):raise HTTPException(404,'Batch not found')
 if not store.exists('production',{'batch_id':data.batch_id,'line':data.line}):raise HTTPException(422,'Action line must exist in selected production batch')
 def work(s):
  action_id=store.insert('corrective_actions',{'batch_id':data.batch_id,'line':data.line,'title':data.title,'owner':data.owner,'status':'open','created':now_text(),'closed':None},s)
  store.insert('action_events',{'action_id':action_id,'actor':request.state.user,'event':'created','created':now_text()},s)
  return action_id
 action_id=store.transaction(work)
 audit_event(request.state.user,'created action '+str(action_id))
 return {'id':action_id,'status':'open'}
@app.get('/api/actions')
def actions(batch_id:int|None=None):
 return store.all('corrective_actions',{} if batch_id is None else {'batch_id':batch_id},sort=[('id',DESCENDING)])
@app.post('/api/actions/{action_id}/close')
def close_action(action_id:int,request:Request):
 require_roles(request,'admin','operator')
 def work(s):
  if not store.update('corrective_actions',{'id':action_id,'status':'open'},{'status':'closed','closed':now_text()},s):raise HTTPException(409,'Action is missing or already closed')
  store.insert('action_events',{'action_id':action_id,'actor':request.state.user,'event':'closed','created':now_text()},s)
 store.transaction(work)
 audit_event(request.state.user,'closed action '+str(action_id))
 return {'id':action_id,'status':'closed'}
@app.get('/api/actions/{action_id}/history')
def action_history(action_id:int):
 if not store.exists('corrective_actions',{'id':action_id}):raise HTTPException(404,'Action not found')
 return [{k:x.get(k) for k in ('actor','event','created')} for x in store.all('action_events',{'action_id':action_id},sort=[('id',ASCENDING)])]

@app.get('/api/batches')
def batches():
 return [{k:x.get(k) for k in ('id','filename','created')} for x in store.all('batches',sort=[('id',DESCENDING)],limit=100)]

@app.get('/api/batches/{batch_id}/source')
def batch_source(batch_id:int,request:Request):
 require_roles(request,'admin','operator','uploader')
 source=store.one('batch_sources',{'batch_id':batch_id});owner=store.one('batches',{'id':batch_id}) if source else None
 row={'filename':owner['filename'],'content_type':source['content_type'],'sha256':source['sha256'],'content':bytes(source['content'])} if source and owner else None
 if not row:raise HTTPException(404,'Original production source unavailable')
 name=Path(row['filename']).name.replace('"','')
 return Response(content=row['content'],media_type=row['content_type'],headers={'Content-Disposition':f'attachment; filename="{name}"','X-Content-SHA256':row['sha256']})

@app.get('/api/report/export.csv')
def export(batch_id:int|None=None,line:str|None=None,shift:str|None=None):
 data=report(batch_id,line,shift)
 if data.get('empty'):raise HTTPException(404,'No report')
 export_fields=['date','shift','line','planned','actual','rejected_units','downtime_min','downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds','row_availability_pct','row_performance_pct','row_quality_pct','row_oee_pct','aggregate_availability_pct','aggregate_performance_pct','aggregate_quality_pct','aggregate_oee_pct']
 out=io.StringIO();w=csv.writer(out);w.writerow(export_fields)
 for r in data['records']:
  row_oee=record_oee(r) or {};aggregate=data.get('oee') or {}
  values=[r['date'],r['shift'],r['line'],r['planned'],r['actual'],r['defects'],r['downtime_min'],r['downtime_reason'],r['planned_time_min'],r['run_time_min'],r['ideal_cycle_seconds'],row_oee.get('availability_pct',''),row_oee.get('performance_pct',''),row_oee.get('quality_pct',''),row_oee.get('oee_pct',''),aggregate.get('availability_pct',''),aggregate.get('performance_pct',''),aggregate.get('quality_pct',''),aggregate.get('oee_pct','')]
  w.writerow(neutralize_csv_row(values))
 return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':f'attachment;filename=production_report_batch_{data["batch"]["id"]}.csv','X-Report-Batch-ID':str(data['batch']['id']),'X-Report-Line':line or '','X-Report-Shift':shift or ''})

def require_integration(request:Request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','');supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'Integration contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')

def production_contract(row):
 found=store.one('batches',{'id':row['batch_id']},{'sha256':1});batch=(found.get('sha256'),) if found else None
 if not batch or not batch[0]:raise HTTPException(409,'Production provenance unavailable')
 fields={k:row[k] for k in ['id','batch_id','date','shift','line','planned','actual','defects','downtime_min','downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds']}
 fingerprint=hashlib.sha256((batch[0]+json.dumps(fields,sort_keys=True,separators=(',',':'))).encode()).hexdigest()
 return {'contract_version':'v1','source_system':'industrial-copilot','source_type':'production_record','source_id':f'copilot:production:{batch[0]}:{row["id"]}','source_record_id':row['id'],'source_fingerprint':fingerprint,'batch_fingerprint':batch[0],**fields}

@app.get('/api/integration/v1/production')
def integration_production(request:Request):
 require_integration(request)
 rows=store.all('production',sort=[('id',DESCENDING)],limit=100)
 return {'contract_version':'v1','records':[production_contract(row) for row in rows]}

@app.get('/api/integration/v1/production/{production_id}')
def integration_production_record(production_id:int,request:Request):
 require_integration(request)
 correlation=request.headers.get('x-correlation-id','').strip()[:120]
 if not correlation:raise HTTPException(422,'Correlation identifier required')
 row=store.one('production',{'id':production_id})
 if not row:raise HTTPException(404,'Production record not found')
 result=production_contract(row)
 store.insert('integration_events',{'correlation_id':correlation,'event':'production record exported','entity_id':production_id,'created':now_text()})
 return {**result,'correlation_id':correlation}

# Auth is installed after routes to keep each application self-contained.
from security import install_security
audit_event = install_security(app, store, BASE)
