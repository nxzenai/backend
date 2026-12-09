from pathlib import Path
import csv,hashlib,hmac,io,json,math,os,sqlite3,statistics,sys
from datetime import datetime,timezone
from fastapi import FastAPI,File,Form,HTTPException,Request,UploadFile
from fastapi.responses import HTMLResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE.parent))
from shared.auth import install_security,require_roles
from shared.csv_security import neutralize_csv_dict
DB=Path(os.environ.get('APP_DB',BASE/'maintenance.db'));DETECTOR='seasonal-persistent-z/2.0';MAX_ROWS=10000;BASELINE_PERIODS=7;PERSISTENCE_WINDOW=5;PERSISTENCE_REQUIRED=3;INCIDENT_GAP_HOURS=6
app=FastAPI(title='NxZenAI Predictive Maintenance',version='1.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
def connect():
 c=sqlite3.connect(DB,timeout=20);c.row_factory=sqlite3.Row
 c.execute('CREATE TABLE IF NOT EXISTS equipment(id INTEGER PRIMARY KEY AUTOINCREMENT,identifier TEXT UNIQUE NOT NULL,type TEXT NOT NULL,site TEXT NOT NULL,line TEXT NOT NULL,metadata TEXT NOT NULL,creator TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS sensors(id INTEGER PRIMARY KEY AUTOINCREMENT,equipment_id INTEGER NOT NULL,name TEXT NOT NULL,unit TEXT NOT NULL,min_value REAL NOT NULL,max_value REAL NOT NULL,warning_z REAL NOT NULL,critical_z REAL NOT NULL,UNIQUE(equipment_id,name))')
 sensor_columns={x[1] for x in c.execute('PRAGMA table_info(sensors)')}
 if 'aliases_json' not in sensor_columns:c.execute("ALTER TABLE sensors ADD COLUMN aliases_json TEXT NOT NULL DEFAULT '[]'")
 c.execute('CREATE TABLE IF NOT EXISTS readings(id INTEGER PRIMARY KEY AUTOINCREMENT,equipment_id INTEGER NOT NULL,sensor_id INTEGER NOT NULL,timestamp TEXT NOT NULL,value REAL NOT NULL,score REAL,severity TEXT NOT NULL,evidence TEXT NOT NULL,detector_version TEXT NOT NULL,UNIQUE(sensor_id,timestamp))')
 c.execute('CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT,reading_id INTEGER UNIQUE NOT NULL,equipment_id INTEGER NOT NULL,severity TEXT NOT NULL,message TEXT NOT NULL,status TEXT NOT NULL DEFAULT "open",acknowledged_by TEXT,acknowledged_at TEXT,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS work_orders(id INTEGER PRIMARY KEY AUTOINCREMENT,alert_id INTEGER,equipment_id INTEGER NOT NULL,title TEXT NOT NULL,assignee TEXT NOT NULL,status TEXT NOT NULL,notes TEXT NOT NULL,creator TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS work_order_history(id INTEGER PRIMARY KEY AUTOINCREMENT,work_order_id INTEGER NOT NULL,actor TEXT NOT NULL,status TEXT NOT NULL,note TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT,actor TEXT NOT NULL,event TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS ingestion_batches(id INTEGER PRIMARY KEY AUTOINCREMENT,equipment_id INTEGER NOT NULL,sha256 TEXT NOT NULL,response_json TEXT NOT NULL,actor TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,UNIQUE(equipment_id,sha256))')
 reading_columns={x[1] for x in c.execute('PRAGMA table_info(readings)')}
 if 'operating_mode' not in reading_columns:c.execute("ALTER TABLE readings ADD COLUMN operating_mode TEXT NOT NULL DEFAULT ''")
 if 'load_value' not in reading_columns:c.execute('ALTER TABLE readings ADD COLUMN load_value REAL')
 columns={x[1] for x in c.execute('PRAGMA table_info(alerts)')}
 for name,definition in {'last_reading_id':'INTEGER','occurrences':'INTEGER NOT NULL DEFAULT 1','event_start':'TEXT','event_end':'TEXT','detector_version':'TEXT','evidence':'TEXT','updated':'TEXT'}.items():
  if name not in columns:c.execute(f'ALTER TABLE alerts ADD COLUMN {name} {definition}')
 c.commit();return c
connect().close();security_event=install_security(app,DB,BASE)
def audit(actor,event,entity,item=None):
 with connect() as c:c.execute('INSERT INTO audit(actor,event,entity,entity_id) VALUES(?,?,?,?)',(actor,event,entity,item));c.commit()
def parse_time(value):
 try:d=datetime.fromisoformat(value.replace('Z','+00:00'))
 except ValueError:raise HTTPException(422,f'Invalid ISO timestamp: {value}')
 if d.tzinfo is None:raise HTTPException(422,'Timestamps must include an explicit timezone')
 return d.astimezone(timezone.utc).isoformat()
class Sensor(BaseModel):
 name:str=Field(min_length=1,max_length=80);unit:str=Field(min_length=1,max_length=30);min_value:float;max_value:float;warning_z:float=3;critical_z:float=5;aliases:list[str]=[]
class Equipment(BaseModel):
 identifier:str=Field(min_length=2,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$');type:str=Field(min_length=2,max_length=100);site:str=Field(min_length=2,max_length=100);line:str=Field(min_length=1,max_length=100);metadata:dict={};sensors:list[Sensor]
@app.get('/',response_class=HTMLResponse)
def page():return (BASE/'static/index.html').read_text()
@app.get('/api/health')
def health():return {'status':'healthy','service':'predictive-maintenance','detector':DETECTOR,'failure_prediction':False,'rul':False}
@app.post('/api/equipment')
def create_equipment(data:Equipment,request:Request):
 require_roles(request,'admin','operator')
 if not data.sensors:raise HTTPException(422,'At least one sensor configuration is required')
 identities=[]
 for s in data.sensors:
  if not all(map(math.isfinite,[s.min_value,s.max_value,s.warning_z,s.critical_z])) or s.min_value>=s.max_value or not 0<s.warning_z<s.critical_z:raise HTTPException(422,'Invalid sensor range or anomaly thresholds')
  aliases=[a.strip() for a in s.aliases if a.strip()]
  if len(aliases)>20 or any(len(a)>80 for a in aliases):raise HTTPException(422,'A sensor supports at most 20 aliases of 80 characters each')
  identities.extend([s.name.casefold(),*(a.casefold() for a in aliases)])
 if len(set(identities))!=len(identities):raise HTTPException(422,'Sensor names and aliases must be unique for the equipment')
 try:
  with connect() as c:
   c.execute('BEGIN IMMEDIATE');cur=c.execute('INSERT INTO equipment(identifier,type,site,line,metadata,creator) VALUES(?,?,?,?,?,?)',(data.identifier,data.type,data.site,data.line,json.dumps(data.metadata),request.state.user));item=cur.lastrowid
   c.executemany('INSERT INTO sensors(equipment_id,name,unit,min_value,max_value,warning_z,critical_z,aliases_json) VALUES(?,?,?,?,?,?,?,?)',[(item,s.name,s.unit,s.min_value,s.max_value,s.warning_z,s.critical_z,json.dumps([a.strip() for a in s.aliases if a.strip()])) for s in data.sensors]);c.commit()
 except sqlite3.IntegrityError:raise HTTPException(409,'Equipment identifier already exists')
 audit(request.state.user,'created','equipment',item);return {'id':item,'identifier':data.identifier}
def analyze(history,value,sensor,timestamp,operating_mode='',load_value=None):
 hour=datetime.fromisoformat(timestamp).hour
 def comparable(x):
  if datetime.fromisoformat(x[0]).hour!=hour:return False
  if operating_mode and x[2]!=operating_mode:return False
  if load_value is not None and x[3] is not None and abs(x[3]-load_value)>max(abs(load_value)*.2,1):return False
  return True
 window=[x[1] for x in history if comparable(x)][-28:]
 if len(window)<BASELINE_PERIODS:return None,'normal',f'Seasonal baseline forming: {len(window)}/{BASELINE_PERIODS} prior observations for UTC hour {hour:02d}.'
 median=statistics.median(window);mad=statistics.median(abs(x-median) for x in window);scale=1.4826*mad
 if scale<1e-9:
  scale=statistics.pstdev(window)
 if scale<1e-9:score=0 if abs(value-median)<1e-9 else 99
 else:score=abs(value-median)/scale
 severity='critical' if score>=sensor['critical_z'] else ('warning' if score>=sensor['warning_z'] else 'normal')
 context=f'; mode={operating_mode}' if operating_mode else '; mode=unspecified';context+=f'; load={load_value:g}' if load_value is not None else '; load=unspecified'
 return round(score,3),severity,f'value={value:g}; contextual seasonal median={median:g}; robust scale={scale:g}; score={score:.3f}; thresholds warning={sensor["warning_z"]:g}, critical={sensor["critical_z"]:g}; UTC hour={hour:02d}{context}'
@app.post('/api/equipment/{item}/readings/import')
async def import_readings(item:int,request:Request,file:UploadFile=File(...)):
 require_roles(request,'admin','operator','uploader');raw=await file.read(2_000_001)
 if len(raw)>2_000_000:raise HTTPException(413,'Maximum CSV size is 2 MB')
 try:text=raw.decode('utf-8-sig');reader=csv.DictReader(io.StringIO(text));rows=list(reader)
 except Exception:raise HTTPException(422,'CSV must be valid UTF-8')
 if reader.fieldnames is None or not {'timestamp','sensor','value','unit'}.issubset(reader.fieldnames):raise HTTPException(422,'CSV columns required: timestamp,sensor,value,unit')
 if not rows or len(rows)>MAX_ROWS:raise HTTPException(422,'CSV must contain 1 to 10000 rows')
 with connect() as c:
  equipment=c.execute('SELECT * FROM equipment WHERE id=?',(item,)).fetchone()
  if not equipment:raise HTTPException(404,'Equipment not found')
  digest=hashlib.sha256(raw).hexdigest();prior_batch=c.execute('SELECT response_json FROM ingestion_batches WHERE equipment_id=? AND sha256=?',(item,digest)).fetchone()
  if prior_batch:return {**json.loads(prior_batch['response_json']),'idempotent_replay':True}
  sensor_rows=list(c.execute('SELECT * FROM sensors WHERE equipment_id=?',(item,)));sensors={};
  for configured in sensor_rows:
   sensors[configured['name'].strip().casefold()]=configured
   for alias in json.loads(configured['aliases_json'] or '[]'):sensors[alias.strip().casefold()]=configured
  parsed=[];seen=set()
  for row in rows:
   sensor=sensors.get((row.get('sensor') or '').strip().casefold())
   if not sensor:raise HTTPException(422,f'Unknown sensor: {row.get("sensor","")}. Use a configured sensor name or alias shown on the equipment detail.')
   if row.get('unit')!=sensor['unit']:raise HTTPException(422,f'Unit mismatch for {sensor["name"]}: expected {sensor["unit"]}')
   try:value=float(row['value'])
   except (TypeError,ValueError):raise HTTPException(422,'Sensor values must be numeric')
   if not math.isfinite(value):raise HTTPException(422,'Sensor values must be finite')
   if not sensor['min_value']<=value<=sensor['max_value']:raise HTTPException(422,f'Value outside configured realistic range for {sensor["name"]}')
   operating_mode=(row.get('operating_mode') or '').strip()[:80]
   try:load_value=float(row['load']) if row.get('load','').strip() else None
   except ValueError:raise HTTPException(422,'Load context must be numeric')
   if load_value is not None and not math.isfinite(load_value):raise HTTPException(422,'Load context must be finite')
   timestamp=parse_time(row['timestamp']);key=(sensor['id'],timestamp)
   if key in seen:raise HTTPException(409,'Duplicate sensor timestamp in upload')
   seen.add(key);parsed.append((timestamp,sensor,value,operating_mode,load_value))
  parsed.sort(key=lambda x:x[0]);c.execute('BEGIN IMMEDIATE');inserted=alerts=0
  try:
   for timestamp,sensor,value,operating_mode,load_value in parsed:
    history=[(x['timestamp'],x['value'],x['operating_mode'],x['load_value']) for x in c.execute('SELECT timestamp,value,operating_mode,load_value FROM readings WHERE sensor_id=? AND timestamp<? ORDER BY timestamp',(sensor['id'],timestamp))]
    score,severity,evidence=analyze(history,value,sensor,timestamp,operating_mode,load_value);cur=c.execute('INSERT INTO readings(equipment_id,sensor_id,timestamp,value,score,severity,evidence,detector_version,operating_mode,load_value) VALUES(?,?,?,?,?,?,?,?,?,?)',(item,sensor['id'],timestamp,value,score,severity,evidence,DETECTOR,operating_mode,load_value));inserted+=1
    recent=[x[0] for x in c.execute('SELECT severity FROM readings WHERE sensor_id=? AND timestamp<=? ORDER BY timestamp DESC LIMIT ?',(sensor['id'],timestamp,PERSISTENCE_WINDOW))]
    persistent=sum(x!='normal' for x in recent)>=PERSISTENCE_REQUIRED
    if severity!='normal' and persistent:
     prior=c.execute('''SELECT a.* FROM alerts a JOIN readings r ON r.id=a.reading_id WHERE r.sensor_id=? AND a.status='open' ORDER BY a.id DESC LIMIT 1''',(sensor['id'],)).fetchone();merged=False
     if prior and prior['event_end']:
      gap=(datetime.fromisoformat(timestamp)-datetime.fromisoformat(prior['event_end'])).total_seconds()/3600
      if 0<=gap<=INCIDENT_GAP_HOURS:
       combined='critical' if 'critical' in (prior['severity'],severity) else 'warning';c.execute('UPDATE alerts SET last_reading_id=?,occurrences=occurrences+1,event_end=?,severity=?,message=?,detector_version=?,evidence=?,updated=? WHERE id=?',(cur.lastrowid,timestamp,combined,f'{sensor["name"]} persistent {combined}: {evidence}',DETECTOR,evidence,datetime.now(timezone.utc).isoformat(),prior['id']));merged=True
     if not merged:
      c.execute('''INSERT INTO alerts(reading_id,equipment_id,severity,message,last_reading_id,occurrences,event_start,event_end,detector_version,evidence,updated) VALUES(?,?,?,?,?,1,?,?,?,?,?)''',(cur.lastrowid,item,severity,f'{sensor["name"]} persistent {severity}: {evidence}',cur.lastrowid,timestamp,timestamp,DETECTOR,evidence,datetime.now(timezone.utc).isoformat()));alerts+=1
   response={'inserted':inserted,'alerts_created':alerts,'detector_version':DETECTOR,'idempotent_replay':False};c.execute('INSERT INTO ingestion_batches(equipment_id,sha256,response_json,actor) VALUES(?,?,?,?)',(item,digest,json.dumps(response,sort_keys=True),request.state.user));c.commit()
  except sqlite3.IntegrityError:c.rollback();raise HTTPException(409,'A sensor reading with this timestamp already exists')
 audit(request.state.user,f'imported {inserted} readings','equipment',item);return response
@app.get('/api/equipment')
def equipment_list():
 with connect() as c:return [dict(x) for x in c.execute('''SELECT e.*,COUNT(DISTINCT r.id) readings,COUNT(DISTINCT CASE WHEN a.status='open' THEN a.id END) open_alerts FROM equipment e LEFT JOIN readings r ON r.equipment_id=e.id LEFT JOIN alerts a ON a.equipment_id=e.id GROUP BY e.id ORDER BY e.identifier''')]
@app.get('/api/equipment/{item}')
def equipment_detail(item:int):
 with connect() as c:
  equipment=c.execute('SELECT * FROM equipment WHERE id=?',(item,)).fetchone()
  if not equipment:raise HTTPException(404,'Equipment not found')
  sensors=[dict(x) for x in c.execute('SELECT * FROM sensors WHERE equipment_id=?',(item,))]
  readings=[dict(x) for x in c.execute('''SELECT r.*,s.name sensor,s.unit FROM readings r JOIN sensors s ON s.id=r.sensor_id WHERE r.equipment_id=? ORDER BY r.timestamp''',(item,))]
 return {'equipment':dict(equipment),'sensors':sensors,'readings':readings}
@app.get('/api/alerts')
def alerts():
 with connect() as c:return [dict(x) for x in c.execute('''SELECT a.*,e.identifier,s.name sensor FROM alerts a JOIN equipment e ON e.id=a.equipment_id JOIN readings r ON r.id=a.reading_id JOIN sensors s ON s.id=r.sensor_id ORDER BY a.id DESC''')]
@app.post('/api/alerts/{item}/acknowledge')
def acknowledge(item:int,request:Request):
 require_roles(request,'admin','reviewer')
 with connect() as c:
  c.execute('BEGIN IMMEDIATE');changed=c.execute('UPDATE alerts SET status="acknowledged",acknowledged_by=?,acknowledged_at=CURRENT_TIMESTAMP WHERE id=? AND status="open"',(request.state.user,item))
  if changed.rowcount!=1:raise HTTPException(409,'Alert is missing or already acknowledged')
  c.commit()
 audit(request.state.user,'acknowledged','alert',item);return {'id':item,'status':'acknowledged'}
class WorkOrderCreate(BaseModel):
 alert_id:int|None=None;equipment_id:int;title:str=Field(min_length=3,max_length=160);assignee:str=Field(min_length=2,max_length=100);notes:str=Field(default='',max_length=1000)
@app.post('/api/work-orders')
def create_order(data:WorkOrderCreate,request:Request):
 require_roles(request,'admin','operator')
 with connect() as c:
  c.execute('BEGIN IMMEDIATE')
  if not c.execute('SELECT 1 FROM equipment WHERE id=?',(data.equipment_id,)).fetchone():raise HTTPException(404,'Equipment not found')
  if data.alert_id and not c.execute('SELECT 1 FROM alerts WHERE id=? AND equipment_id=?',(data.alert_id,data.equipment_id)).fetchone():raise HTTPException(422,'Alert does not belong to equipment')
  cur=c.execute('INSERT INTO work_orders(alert_id,equipment_id,title,assignee,status,notes,creator) VALUES(?,?,?,?,"open",?,?)',(data.alert_id,data.equipment_id,data.title,data.assignee,data.notes,request.state.user));item=cur.lastrowid;c.execute('INSERT INTO work_order_history(work_order_id,actor,status,note) VALUES(?,?,?,?)',(item,request.state.user,'open',data.notes));c.commit()
 audit(request.state.user,'created','work_order',item);return {'id':item,'status':'open'}
class WorkUpdate(BaseModel):status:str;assignee:str=Field(min_length=2,max_length=100);note:str=Field(min_length=2,max_length=1000)
@app.post('/api/work-orders/{item}/update')
def update_order(item:int,data:WorkUpdate,request:Request):
 require_roles(request,'admin','operator')
 if data.status not in ('open','in_progress','closed'):raise HTTPException(422,'Invalid work-order status')
 with connect() as c:
  c.execute('BEGIN IMMEDIATE');changed=c.execute('UPDATE work_orders SET status=?,assignee=?,notes=?,updated=CURRENT_TIMESTAMP WHERE id=?',(data.status,data.assignee,data.note,item))
  if changed.rowcount!=1:raise HTTPException(404,'Work order not found')
  c.execute('INSERT INTO work_order_history(work_order_id,actor,status,note) VALUES(?,?,?,?)',(item,request.state.user,data.status,data.note));c.commit()
 audit(request.state.user,'updated '+data.status,'work_order',item);return {'id':item,'status':data.status}
@app.get('/api/work-orders')
def work_orders():
 with connect() as c:return [dict(x) for x in c.execute('''SELECT w.*,e.identifier FROM work_orders w JOIN equipment e ON e.id=w.equipment_id ORDER BY w.id DESC''')]
@app.get('/api/work-orders/{item}/history')
def work_history(item:int):
 with connect() as c:return [dict(x) for x in c.execute('SELECT * FROM work_order_history WHERE work_order_id=? ORDER BY id',(item,))]
@app.get('/api/export.csv')
def export():
 with connect() as c:rows=[dict(x) for x in c.execute('''SELECT e.identifier,s.name sensor,s.unit,r.timestamp,r.value,r.score,r.severity,r.evidence,r.detector_version FROM readings r JOIN equipment e ON e.id=r.equipment_id JOIN sensors s ON s.id=r.sensor_id ORDER BY r.timestamp''')]
 out=io.StringIO();fields=['identifier','sensor','unit','timestamp','value','score','severity','evidence','detector_version'];w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(neutralize_csv_dict(row) for row in rows);return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="maintenance-readings.csv"'})
@app.get('/api/audit')
def audit_log(request:Request):
 require_roles(request,'admin','reviewer')
 with connect() as c:return [dict(x) for x in c.execute('SELECT * FROM audit ORDER BY id DESC LIMIT 200')]

def require_integration(request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','');supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'CMMS integration contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')
@app.get('/api/integration/v1/work-orders')
def cmms_contract(request:Request):
 require_integration(request)
 with connect() as c:rows=[dict(x) for x in c.execute('''SELECT w.*,e.identifier,a.severity alert_severity,a.event_start,a.event_end,a.detector_version FROM work_orders w JOIN equipment e ON e.id=w.equipment_id LEFT JOIN alerts a ON a.id=w.alert_id ORDER BY w.id''')]
 return {'contract_version':'v1','source_system':'predictive-maintenance','capability':'advisory_statistical_anomaly','work_orders':rows}
