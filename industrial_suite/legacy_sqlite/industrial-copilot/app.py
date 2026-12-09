from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import HTMLResponse,StreamingResponse,Response
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from datetime import datetime,timezone
import os,sqlite3,csv,io,json,hashlib,math,hmac
from fastapi import Request
from pydantic import BaseModel,Field
import pandas as pd
from security import require_roles
BASE=Path(__file__).resolve().parent;DB=Path(os.environ.get('APP_DB',str(BASE/'copilot.db')))
import sys
sys.path.insert(0,str(BASE.parent))
from shared.csv_security import neutralize_csv_row
app=FastAPI(title='NxZenAI Industrial Copilot',version='4.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
FIELDS=['date','shift','line','planned','actual','defects','downtime_min']
OPTIONAL=['downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds']
def connect():
 c=sqlite3.connect(DB);c.row_factory=sqlite3.Row
 c.execute('CREATE TABLE IF NOT EXISTS batches(id INTEGER PRIMARY KEY,filename TEXT NOT NULL,created TEXT NOT NULL,sha256 TEXT)')
 c.execute('CREATE TABLE IF NOT EXISTS production(id INTEGER PRIMARY KEY,batch_id INTEGER NOT NULL,date TEXT NOT NULL,shift TEXT NOT NULL,line TEXT NOT NULL,planned INTEGER NOT NULL,actual INTEGER NOT NULL,defects INTEGER NOT NULL,downtime_min REAL NOT NULL,FOREIGN KEY(batch_id) REFERENCES batches(id))')
 cols={r[1] for r in c.execute('PRAGMA table_info(production)')}
 for col,typ in [('downtime_reason','TEXT'),('planned_time_min','REAL'),('run_time_min','REAL'),('ideal_cycle_seconds','REAL')]:
  if col not in cols:c.execute(f'ALTER TABLE production ADD COLUMN {col} {typ}')
 if 'sha256' not in {r[1] for r in c.execute('PRAGMA table_info(batches)')}:c.execute('ALTER TABLE batches ADD COLUMN sha256 TEXT')
 c.execute('CREATE TABLE IF NOT EXISTS action_events(id INTEGER PRIMARY KEY AUTOINCREMENT,action_id INTEGER NOT NULL,actor TEXT NOT NULL,event TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS corrective_actions(id INTEGER PRIMARY KEY AUTOINCREMENT,batch_id INTEGER NOT NULL,line TEXT NOT NULL,title TEXT NOT NULL,owner TEXT NOT NULL,status TEXT NOT NULL DEFAULT "open",created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,closed TEXT)')
 c.execute('CREATE TABLE IF NOT EXISTS batch_sources(batch_id INTEGER PRIMARY KEY,content_type TEXT NOT NULL,sha256 TEXT NOT NULL,size INTEGER NOT NULL,content BLOB NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS integration_events(id INTEGER PRIMARY KEY AUTOINCREMENT,correlation_id TEXT NOT NULL,event TEXT NOT NULL,entity_id INTEGER NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.commit();return c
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
 with connect() as c:
  if c.execute('SELECT 1 FROM batches WHERE sha256=?',(digest,)).fetchone():raise HTTPException(409,'This CSV file was already imported')
  overlaps=c.execute('SELECT date,shift,line FROM production').fetchall()
  existing={(r['date'],r['shift'],r['line'].casefold()) for r in overlaps}
  if any((str(r.date),str(r.shift),str(r.line).casefold()) in existing for r in frame.itertuples(index=False)):
   raise HTTPException(409,'One or more date/shift/line records already exist in another batch; prevent double counting by correcting or using a new reporting interval')
  batch=c.execute('INSERT INTO batches(filename,created,sha256) VALUES(?,?,?)',(Path(file.filename).name,datetime.now(timezone.utc).isoformat(),digest)).lastrowid
  c.execute('INSERT INTO batch_sources(batch_id,content_type,sha256,size,content) VALUES(?,?,?,?,?)',(batch,file.content_type or 'text/csv',digest,len(raw),raw))
  c.executemany('INSERT INTO production(batch_id,date,shift,line,planned,actual,defects,downtime_min,downtime_reason,planned_time_min,run_time_min,ideal_cycle_seconds) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',[(batch,str(r.date),str(r.shift),str(r.line),int(r.planned),int(r.actual),int(r.defects),float(r.downtime_min),str(r.downtime_reason),None if pd.isna(r.planned_time_min) else float(r.planned_time_min),None if pd.isna(r.run_time_min) else float(r.run_time_min),None if pd.isna(r.ideal_cycle_seconds) else float(r.ideal_cycle_seconds)) for r in frame.itertuples(index=False)])
  c.commit()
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
 with connect() as c:
  latest=c.execute('SELECT id,filename,created FROM batches ORDER BY id DESC LIMIT 1').fetchone()
  if not latest:return {'empty':True,'message':'Upload a CSV or load the included sample dataset'}
  if batch_id is None:batch_id=latest['id']
  batch=c.execute('SELECT * FROM batches WHERE id=?',(batch_id,)).fetchone()
  if not batch:raise HTTPException(404,'Batch not found')
  records=[dict(r) for r in c.execute('SELECT date,shift,line,planned,actual,defects,downtime_min,downtime_reason,planned_time_min,run_time_min,ideal_cycle_seconds FROM production WHERE batch_id=? ORDER BY date,shift',(batch_id,))]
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
 with connect() as c:
  if not c.execute('SELECT 1 FROM batches WHERE id=?',(data.batch_id,)).fetchone():raise HTTPException(404,'Batch not found')
  if not c.execute('SELECT 1 FROM production WHERE batch_id=? AND line=?',(data.batch_id,data.line)).fetchone():raise HTTPException(422,'Action line must exist in selected production batch')
  action_id=c.execute('INSERT INTO corrective_actions(batch_id,line,title,owner) VALUES(?,?,?,?)',(data.batch_id,data.line,data.title,data.owner)).lastrowid
  c.execute('INSERT INTO action_events(action_id,actor,event) VALUES(?,?,?)',(action_id,request.state.user,'created'))
  c.commit()
 audit_event(request.state.user,'created action '+str(action_id))
 return {'id':action_id,'status':'open'}
@app.get('/api/actions')
def actions(batch_id:int|None=None):
 with connect() as c:
  return [dict(x) for x in c.execute('SELECT * FROM corrective_actions WHERE (? IS NULL OR batch_id=?) ORDER BY id DESC',(batch_id,batch_id))]
@app.post('/api/actions/{action_id}/close')
def close_action(action_id:int,request:Request):
 require_roles(request,'admin','operator')
 with connect() as c:
  r=c.execute("UPDATE corrective_actions SET status='closed',closed=CURRENT_TIMESTAMP WHERE id=? AND status='open'",(action_id,))
  if not r.rowcount:raise HTTPException(409,'Action is missing or already closed')
  c.execute('INSERT INTO action_events(action_id,actor,event) VALUES(?,?,?)',(action_id,request.state.user,'closed'))
  c.commit()
 audit_event(request.state.user,'closed action '+str(action_id))
 return {'id':action_id,'status':'closed'}
@app.get('/api/actions/{action_id}/history')
def action_history(action_id:int):
 with connect() as c:
  if not c.execute('SELECT 1 FROM corrective_actions WHERE id=?',(action_id,)).fetchone():raise HTTPException(404,'Action not found')
  return [dict(x) for x in c.execute('SELECT actor,event,created FROM action_events WHERE action_id=? ORDER BY id',(action_id,))]

@app.get('/api/batches')
def batches():
 with connect() as c:return [dict(x) for x in c.execute('SELECT id,filename,created FROM batches ORDER BY id DESC LIMIT 100')]

@app.get('/api/batches/{batch_id}/source')
def batch_source(batch_id:int,request:Request):
 require_roles(request,'admin','operator','uploader')
 with connect() as c:
  row=c.execute('SELECT b.filename,s.content_type,s.sha256,s.content FROM batch_sources s JOIN batches b ON b.id=s.batch_id WHERE s.batch_id=?',(batch_id,)).fetchone()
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

def production_contract(c,row):
 batch=c.execute('SELECT sha256 FROM batches WHERE id=?',(row['batch_id'],)).fetchone()
 if not batch or not batch[0]:raise HTTPException(409,'Production provenance unavailable')
 fields={k:row[k] for k in ['id','batch_id','date','shift','line','planned','actual','defects','downtime_min','downtime_reason','planned_time_min','run_time_min','ideal_cycle_seconds']}
 fingerprint=hashlib.sha256((batch[0]+json.dumps(fields,sort_keys=True,separators=(',',':'))).encode()).hexdigest()
 return {'contract_version':'v1','source_system':'industrial-copilot','source_type':'production_record','source_id':f'copilot:production:{batch[0]}:{row["id"]}','source_record_id':row['id'],'source_fingerprint':fingerprint,'batch_fingerprint':batch[0],**fields}

@app.get('/api/integration/v1/production')
def integration_production(request:Request):
 require_integration(request)
 with connect() as c:
  rows=c.execute('SELECT * FROM production ORDER BY id DESC LIMIT 100').fetchall()
  return {'contract_version':'v1','records':[production_contract(c,dict(row)) for row in rows]}

@app.get('/api/integration/v1/production/{production_id}')
def integration_production_record(production_id:int,request:Request):
 require_integration(request)
 correlation=request.headers.get('x-correlation-id','').strip()[:120]
 if not correlation:raise HTTPException(422,'Correlation identifier required')
 with connect() as c:
  row=c.execute('SELECT * FROM production WHERE id=?',(production_id,)).fetchone()
  if not row:raise HTTPException(404,'Production record not found')
  result=production_contract(c,dict(row))
  c.execute('INSERT INTO integration_events(correlation_id,event,entity_id) VALUES(?,?,?)',(correlation,'production record exported',production_id));c.commit()
 return {**result,'correlation_id':correlation}

# Auth is installed after routes to keep each application self-contained.
from security import install_security
audit_event = install_security(app, DB, BASE)
