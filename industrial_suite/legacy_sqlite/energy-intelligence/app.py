from pathlib import Path
import csv,hashlib,hmac,io,json,math,os,sqlite3,statistics,sys
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from fastapi import FastAPI,File,HTTPException,Request,UploadFile
from fastapi.responses import HTMLResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE.parent))
from shared.auth import install_security,require_roles
from shared.csv_security import neutralize_csv_dict
DB=Path(os.environ.get('APP_DB',BASE/'energy.db'));LOCAL_ZONE=ZoneInfo(os.environ.get('NXZENAI_ENERGY_TIMEZONE','Asia/Kolkata'));ANALYZER='interval-energy-accounting/1.0'
app=FastAPI(title='NxZenAI Energy Intelligence',version='1.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
def connect():
 c=sqlite3.connect(DB,timeout=20);c.row_factory=sqlite3.Row
 c.execute('CREATE TABLE IF NOT EXISTS meters(id INTEGER PRIMARY KEY AUTOINCREMENT,identifier TEXT UNIQUE NOT NULL,facility TEXT NOT NULL,reading_type TEXT NOT NULL,energy_unit TEXT NOT NULL,demand_unit TEXT NOT NULL,expected_interval_min INTEGER NOT NULL,tariff_per_kwh REAL NOT NULL,creator TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS readings(id INTEGER PRIMARY KEY AUTOINCREMENT,meter_id INTEGER NOT NULL,timestamp TEXT NOT NULL,raw_value REAL NOT NULL,unit TEXT NOT NULL,consumption_kwh REAL,demand_kw REAL,production_units REAL,cost_estimate REAL,missing_before INTEGER NOT NULL,reset_detected INTEGER NOT NULL,anomaly TEXT NOT NULL,evidence TEXT NOT NULL,UNIQUE(meter_id,timestamp))')
 c.execute('CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT,reading_id INTEGER UNIQUE NOT NULL,meter_id INTEGER NOT NULL,message TEXT NOT NULL,status TEXT NOT NULL DEFAULT "open",reviewed_by TEXT,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS actions(id INTEGER PRIMARY KEY AUTOINCREMENT,meter_id INTEGER NOT NULL,alert_id INTEGER,title TEXT NOT NULL,owner TEXT NOT NULL,status TEXT NOT NULL,note TEXT NOT NULL,creator TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS action_history(id INTEGER PRIMARY KEY AUTOINCREMENT,action_id INTEGER NOT NULL,actor TEXT NOT NULL,status TEXT NOT NULL,note TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 c.execute('CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT,actor TEXT NOT NULL,event TEXT NOT NULL,entity TEXT NOT NULL,entity_id INTEGER,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)')
 meter_columns={x[1] for x in c.execute('PRAGMA table_info(meters)')}
 for name,definition in {'tariff_schedule_json':"TEXT NOT NULL DEFAULT '[]'",'demand_charge_per_kw':'REAL NOT NULL DEFAULT 0','tax_pct':'REAL NOT NULL DEFAULT 0','fixed_adjustment':'REAL NOT NULL DEFAULT 0','anomaly_multiplier':'REAL NOT NULL DEFAULT 1.5'}.items():
  if name not in meter_columns:c.execute(f'ALTER TABLE meters ADD COLUMN {name} {definition}')
 reading_columns={x[1] for x in c.execute('PRAGMA table_info(readings)')}
 for name,definition in {'source_sha256':"TEXT NOT NULL DEFAULT ''",'source_name':"TEXT NOT NULL DEFAULT ''",'operating_mode':"TEXT NOT NULL DEFAULT ''"}.items():
  if name not in reading_columns:c.execute(f'ALTER TABLE readings ADD COLUMN {name} {definition}')
 c.commit();return c
connect().close();security_event=install_security(app,DB,BASE)
def audit(actor,event,entity,item=None):
 with connect() as c:c.execute('INSERT INTO audit(actor,event,entity,entity_id) VALUES(?,?,?,?)',(actor,event,entity,item));c.commit()
def timestamp(value):
 try:d=datetime.fromisoformat(value.replace('Z','+00:00'))
 except ValueError:raise HTTPException(422,f'Invalid ISO timestamp: {value}')
 if d.tzinfo is None:raise HTTPException(422,'Timestamp requires explicit timezone')
 return d.astimezone(timezone.utc)
class TariffPeriod(BaseModel):
 start_hour:int=Field(ge=0,le=23);end_hour:int=Field(ge=1,le=24);rate_per_kwh:float=Field(ge=0,le=1000)
class Meter(BaseModel):
 identifier:str=Field(min_length=2,max_length=80,pattern=r'^[A-Za-z0-9_.-]+$');facility:str=Field(min_length=2,max_length=120);reading_type:str;energy_unit:str='kWh';demand_unit:str='kW';expected_interval_min:int=Field(ge=1,le=1440);tariff_per_kwh:float=Field(ge=0,le=1000);tariff_schedule:list[TariffPeriod]=[];demand_charge_per_kw:float=Field(default=0,ge=0,le=100000);tax_pct:float=Field(default=0,ge=0,le=100);fixed_adjustment:float=Field(default=0,ge=-1e7,le=1e7);anomaly_multiplier:float=Field(default=1.5,gt=1,le=100)
@app.get('/',response_class=HTMLResponse)
def page():return (BASE/'static/index.html').read_text()
@app.get('/api/health')
def health():return {'status':'healthy','service':'energy-intelligence','timezone':str(LOCAL_ZONE),'analyzer':ANALYZER}
@app.post('/api/meters')
def create_meter(data:Meter,request:Request):
 require_roles(request,'admin','operator')
 if data.reading_type not in ('cumulative','interval'):raise HTTPException(422,'Reading type must be cumulative or interval')
 if data.energy_unit!='kWh' or data.demand_unit!='kW':raise HTTPException(422,'Energy must use kWh and demand must use kW')
 if not math.isfinite(data.tariff_per_kwh):raise HTTPException(422,'Tariff must be finite')
 periods=sorted(data.tariff_schedule,key=lambda x:x.start_hour)
 if any(x.start_hour>=x.end_hour for x in periods) or any(periods[i].end_hour>periods[i+1].start_hour for i in range(len(periods)-1)):raise HTTPException(422,'Tariff periods must be non-overlapping ranges')
 try:
  with connect() as c:cur=c.execute('INSERT INTO meters(identifier,facility,reading_type,energy_unit,demand_unit,expected_interval_min,tariff_per_kwh,creator,tariff_schedule_json,demand_charge_per_kw,tax_pct,fixed_adjustment,anomaly_multiplier) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(data.identifier,data.facility,data.reading_type,data.energy_unit,data.demand_unit,data.expected_interval_min,data.tariff_per_kwh,request.state.user,json.dumps([x.model_dump() for x in periods],sort_keys=True),data.demand_charge_per_kw,data.tax_pct,data.fixed_adjustment,data.anomaly_multiplier));item=cur.lastrowid;c.commit()
 except sqlite3.IntegrityError:raise HTTPException(409,'Meter identifier already exists')
 audit(request.state.user,'created','meter',item);return {'id':item}
@app.post('/api/meters/{item}/readings/import')
async def ingest(item:int,request:Request,file:UploadFile=File(...)):
 require_roles(request,'admin','operator','uploader');raw=await file.read(2_000_001)
 if len(raw)>2_000_000:raise HTTPException(413,'Maximum CSV size is 2 MB')
 try:reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')));rows=list(reader)
 except Exception:raise HTTPException(422,'CSV must be valid UTF-8')
 if not reader.fieldnames or not {'timestamp','value','unit'}.issubset(reader.fieldnames):raise HTTPException(422,'CSV columns required: timestamp,value,unit; optional demand_kw,production_units')
 if not rows or len(rows)>20000:raise HTTPException(422,'CSV must contain 1 to 20000 rows')
 with connect() as c:
  meter=c.execute('SELECT * FROM meters WHERE id=?',(item,)).fetchone()
  if not meter:raise HTTPException(404,'Meter not found')
  parsed=[];seen=set();source_sha256=hashlib.sha256(raw).hexdigest();source_name=Path(file.filename or 'readings.csv').name
  for row in rows:
   t=timestamp(row['timestamp']);key=t.isoformat()
   if key in seen:raise HTTPException(409,'Duplicate timestamp in upload')
   seen.add(key)
   if row['unit']!='kWh':raise HTTPException(422,'Energy readings must be kWh; kW is demand, not energy')
   try:value=float(row['value']);demand=float(row['demand_kw']) if row.get('demand_kw','').strip() else None;production=float(row['production_units']) if row.get('production_units','').strip() else None
   except ValueError:raise HTTPException(422,'Readings must be numeric')
   if not math.isfinite(value) or value<0 or demand is not None and (not math.isfinite(demand) or demand<0) or production is not None and (not math.isfinite(production) or production<0):raise HTTPException(422,'Readings must be finite and non-negative')
   parsed.append((t,value,demand,production,(row.get('operating_mode') or '').strip()[:80]))
  parsed.sort();c.execute('BEGIN IMMEDIATE');inserted=resets=missing=anomalies=0
  try:
   existing_times={x[0] for x in c.execute('SELECT timestamp FROM readings WHERE meter_id=?',(item,))}
   duplicates=sorted(key for key in seen if key in existing_times)
   if duplicates:raise HTTPException(409,'A reading already exists for this meter and timestamp')
   latest=c.execute('SELECT timestamp FROM readings WHERE meter_id=? ORDER BY timestamp DESC LIMIT 1',(item,)).fetchone()
   if latest and parsed[0][0] <= datetime.fromisoformat(latest['timestamp']):
    raise HTTPException(409,'Out-of-order/backfill import rejected: readings must append after the latest stored timestamp so cumulative intervals, demand and cost remain reliable')
   schedule=json.loads(meter['tariff_schedule_json'] or '[]')
   for t,value,demand,production,operating_mode in parsed:
    prev=c.execute('SELECT * FROM readings WHERE meter_id=? AND timestamp<? ORDER BY timestamp DESC LIMIT 1',(item,t.isoformat())).fetchone();gap_min=(t-datetime.fromisoformat(prev['timestamp'])).total_seconds()/60 if prev else meter['expected_interval_min'];missing_before=max(0,math.ceil(gap_min/meter['expected_interval_min'])-1) if prev else 0;reset=0
    if meter['reading_type']=='cumulative':
     consumption=None if not prev else value-prev['raw_value']
     if consumption is not None and consumption<0:reset=1;consumption=None
    else:consumption=value
    calculated_demand=demand
    if calculated_demand is None and consumption is not None and gap_min>0:calculated_demand=consumption/(gap_min/60)
    history=[x[0] for x in c.execute('SELECT consumption_kwh FROM readings WHERE meter_id=? AND consumption_kwh IS NOT NULL AND (?="" OR operating_mode=?) ORDER BY timestamp DESC LIMIT 30',(item,operating_mode,operating_mode))]
    local_hour=t.astimezone(LOCAL_ZONE).hour;rate=next((period['rate_per_kwh'] for period in schedule if period['start_hour']<=local_hour<period['end_hour']),meter['tariff_per_kwh'])
    anomaly='normal';evidence=f'{meter["reading_type"]} kWh reading; interval={gap_min:g} min; timezone={LOCAL_ZONE}; tariff assumption={rate:g} INR/kWh; mode={operating_mode or "unspecified"}'
    if reset:anomaly='meter_reset';evidence+='; negative cumulative delta detected and excluded'
    elif consumption is not None and len(history)>=5:
     med=statistics.median(history)
     if med>0 and consumption>med*meter['anomaly_multiplier']:anomaly='high_consumption';evidence+=f'; consumption {consumption:g} exceeds {meter["anomaly_multiplier"]:g}x rolling median {med:g}'
    cost=consumption*rate if consumption is not None else None;cur=c.execute('INSERT INTO readings(meter_id,timestamp,raw_value,unit,consumption_kwh,demand_kw,production_units,cost_estimate,missing_before,reset_detected,anomaly,evidence,source_sha256,source_name,operating_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(item,t.isoformat(),value,'kWh',consumption,calculated_demand,production,cost,missing_before,reset,anomaly,evidence,source_sha256,source_name,operating_mode));inserted+=1;resets+=reset;missing+=missing_before
    if anomaly!='normal':c.execute('INSERT INTO alerts(reading_id,meter_id,message) VALUES(?,?,?)',(cur.lastrowid,item,evidence));anomalies+=1
   c.commit()
  except HTTPException:c.rollback();raise
  except sqlite3.IntegrityError:c.rollback();raise HTTPException(409,'A reading already exists for this meter and timestamp')
 audit(request.state.user,f'imported {inserted} readings','meter',item);return {'inserted':inserted,'resets':resets,'missing_intervals':missing,'anomalies':anomalies}
@app.get('/api/meters')
def meters():
 with connect() as c:return [dict(x) for x in c.execute('''SELECT m.*,COUNT(r.id) readings,COALESCE(SUM(r.consumption_kwh),0) consumption_kwh,COALESCE(SUM(r.cost_estimate),0) estimated_cost FROM meters m LEFT JOIN readings r ON r.meter_id=m.id GROUP BY m.id ORDER BY m.identifier''')]
@app.get('/api/meters/{item}')
def meter_detail(item:int):
 with connect() as c:
  meter=c.execute('SELECT * FROM meters WHERE id=?',(item,)).fetchone()
  if not meter:raise HTTPException(404,'Meter not found')
  readings=[dict(x) for x in c.execute('SELECT * FROM readings WHERE meter_id=? ORDER BY timestamp',(item,))]
 local=[]
 for r in readings:
  x=dict(r);x['local_day']=datetime.fromisoformat(x['timestamp']).astimezone(LOCAL_ZONE).date().isoformat();local.append(x)
 def summarize(key):
  grouped={}
  for x in local:
   period=key(datetime.fromisoformat(x['timestamp']).astimezone(LOCAL_ZONE));d=grouped.setdefault(period,{'consumption_kwh':0,'estimated_cost':0,'peak_demand_kw':0,'production_units':0})
   d['consumption_kwh']+=x['consumption_kwh'] or 0;d['estimated_cost']+=x['cost_estimate'] or 0;d['peak_demand_kw']=max(d['peak_demand_kw'],x['demand_kw'] or 0);d['production_units']+=x['production_units'] or 0
  return [{'period':k,**v,'intensity_kwh_per_unit':round(v['consumption_kwh']/v['production_units'],4) if v['production_units'] else None} for k,v in sorted(grouped.items())]
 daily=summarize(lambda d:d.date().isoformat());weekly=summarize(lambda d:f'{d.isocalendar().year}-W{d.isocalendar().week:02d}');monthly=summarize(lambda d:d.strftime('%Y-%m'))
 energy_charge=sum(x['cost_estimate'] or 0 for x in local);peak=max((x['demand_kw'] or 0 for x in local),default=0);demand_charge=peak*meter['demand_charge_per_kw'];pre_tax=energy_charge+demand_charge+meter['fixed_adjustment'];tax=max(0,pre_tax)*meter['tax_pct']/100
 billing={'energy_charge':round(energy_charge,4),'peak_demand_kw':round(peak,4),'demand_charge':round(demand_charge,4),'fixed_adjustment':meter['fixed_adjustment'],'tax':round(tax,4),'estimated_total':round(pre_tax+tax,4),'status':'estimate_only'}
 return {'meter':dict(meter),'readings':local,'daily':daily,'weekly':weekly,'monthly':monthly,'billing_estimate':billing,'assumptions':{'timezone':str(LOCAL_ZONE),'cost':'Estimate only; not an invoiced charge','tariff_per_kwh':meter['tariff_per_kwh'],'schedule':json.loads(meter['tariff_schedule_json'] or '[]')}}
@app.get('/api/alerts')
def alerts():
 with connect() as c:rows=[dict(x) for x in c.execute('''SELECT a.*,m.identifier,m.expected_interval_min,r.timestamp,r.consumption_kwh observed_consumption_kwh,r.demand_kw,r.anomaly,r.evidence FROM alerts a JOIN meters m ON m.id=a.meter_id JOIN readings r ON r.id=a.reading_id ORDER BY a.meter_id,r.timestamp''')]
 incident=0;previous={};groups={}
 for row in rows:
  prior=previous.get(row['meter_id']);current=datetime.fromisoformat(row['timestamp'])
  contiguous=prior and row['anomaly']==prior['anomaly'] and (current-prior['time']).total_seconds()<=row['expected_interval_min']*90
  if not contiguous:incident+=1
  row['incident_id']=f'ENERGY-{incident:06d}';previous[row['meter_id']]={'time':current,'anomaly':row['anomaly']};groups[row['incident_id']]=groups.get(row['incident_id'],0)+1
 for row in rows:row['incident_size']=groups[row['incident_id']]
 return list(reversed(rows))
@app.post('/api/alerts/{item}/review')
def review_alert(item:int,request:Request):
 require_roles(request,'admin','reviewer')
 with connect() as c:
  changed=c.execute('UPDATE alerts SET status="reviewed",reviewed_by=? WHERE id=? AND status="open"',(request.state.user,item));c.commit()
  if changed.rowcount!=1:raise HTTPException(409,'Alert missing or already reviewed')
 audit(request.state.user,'reviewed','alert',item);return {'id':item,'status':'reviewed'}
class Action(BaseModel):meter_id:int;alert_id:int|None=None;title:str=Field(min_length=3,max_length=160);owner:str=Field(min_length=2,max_length=100);note:str=Field(min_length=2,max_length=1000)
@app.post('/api/actions')
def create_action(data:Action,request:Request):
 require_roles(request,'admin','operator')
 with connect() as c:
  if not c.execute('SELECT 1 FROM meters WHERE id=?',(data.meter_id,)).fetchone():raise HTTPException(404,'Meter not found')
  if data.alert_id and not c.execute('SELECT 1 FROM alerts WHERE id=? AND meter_id=?',(data.alert_id,data.meter_id)).fetchone():raise HTTPException(422,'Alert does not belong to selected meter')
  cur=c.execute('INSERT INTO actions(meter_id,alert_id,title,owner,status,note,creator) VALUES(?,?,?,?,"open",?,?)',(data.meter_id,data.alert_id,data.title,data.owner,data.note,request.state.user));item=cur.lastrowid;c.execute('INSERT INTO action_history(action_id,actor,status,note) VALUES(?,?,"open",?)',(item,request.state.user,data.note));c.commit()
 audit(request.state.user,'created','action',item);return {'id':item,'status':'open'}
@app.post('/api/actions/{item}/close')
def close_action(item:int,request:Request):
 require_roles(request,'admin','operator')
 with connect() as c:
  changed=c.execute('UPDATE actions SET status="closed",updated=CURRENT_TIMESTAMP WHERE id=? AND status="open"',(item,));
  if changed.rowcount!=1:raise HTTPException(409,'Action missing or already closed')
  c.execute('INSERT INTO action_history(action_id,actor,status,note) VALUES(?,?,"closed","Closed after documented follow-up; savings not claimed")',(item,request.state.user));c.commit()
 audit(request.state.user,'closed','action',item);return {'id':item,'status':'closed'}
@app.get('/api/actions')
def actions():
 with connect() as c:return [dict(x) for x in c.execute('SELECT a.*,m.identifier FROM actions a JOIN meters m ON m.id=a.meter_id ORDER BY a.id DESC')]
@app.get('/api/export.csv')
def export():
 with connect() as c:rows=[dict(x) for x in c.execute('''SELECT m.identifier,m.facility,m.reading_type,r.timestamp,r.raw_value,r.unit,r.consumption_kwh,r.demand_kw,r.production_units,r.cost_estimate,r.missing_before,r.reset_detected,r.anomaly,r.evidence FROM readings r JOIN meters m ON m.id=r.meter_id ORDER BY r.timestamp''')]
 out=io.StringIO();fields=list(rows[0]) if rows else ['identifier','facility','reading_type','timestamp','raw_value','unit','consumption_kwh','demand_kw','production_units','cost_estimate','missing_before','reset_detected','anomaly','evidence'];w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(neutralize_csv_dict(row) for row in rows);return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="energy-report.csv"'})
@app.get('/api/audit')
def audit_log(request:Request):
 require_roles(request,'admin','reviewer')
 with connect() as c:return [dict(x) for x in c.execute('SELECT * FROM audit ORDER BY id DESC LIMIT 200')]

def require_integration(request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','');supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'Meter adapter contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')
@app.get('/api/integration/v1/meters')
def meter_adapter_contract(request:Request):
 require_integration(request)
 with connect() as c:meters=[dict(x) for x in c.execute('SELECT * FROM meters ORDER BY identifier')]
 return {'contract_version':'v1','source_system':'energy-intelligence','required_reading_fields':['timestamp','value','unit'],'optional_reading_fields':['demand_kw','production_units','operating_mode'],'meters':meters}
