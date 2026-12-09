from pathlib import Path
import bisect,csv,hashlib,hmac,io,json,math,os,statistics,sys
from datetime import datetime,timezone
from fastapi import FastAPI,File,Form,HTTPException,Request,UploadFile
from fastapi.responses import HTMLResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE.parent))
from shared.auth import install_security,require_roles
from shared.csv_security import neutralize_csv_dict
from industrial_suite.storage import ASCENDING,DESCENDING,DuplicateKeyError,Store,index as _ix,now_text,register_indexes,unique as _ux
DETECTOR='seasonal-persistent-z/2.0';MAX_ROWS=10000;BASELINE_PERIODS=7;PERSISTENCE_WINDOW=5;PERSISTENCE_REQUIRED=3;INCIDENT_GAP_HOURS=6
app=FastAPI(title='NxZenAI Predictive Maintenance',version='1.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
# MongoDB collections (former maintenance.db tables): maintenance_equipment, maintenance_sensors,
# maintenance_readings, maintenance_alerts, maintenance_work_orders, maintenance_work_order_history,
# maintenance_audit, maintenance_ingestion_batches. Integer ids are preserved.
store=Store('maintenance')
def _indexes(db):
 _ux(store.col('equipment'),'identifier');_ux(store.col('sensors'),['equipment_id','name']);_ux(store.col('readings'),['sensor_id','timestamp'])
 _ux(store.col('alerts'),'reading_id');_ux(store.col('ingestion_batches'),['equipment_id','sha256'])
 _ix(store.col('readings'),[('equipment_id',ASCENDING),('timestamp',ASCENDING)]);_ix(store.col('alerts'),[('equipment_id',ASCENDING),('status',ASCENDING)]);_ix(store.col('work_order_history'),'work_order_id')
 for table in ('equipment','sensors','readings','alerts','work_orders','work_order_history','audit','ingestion_batches'):store.seed_counter(table)
register_indexes('maintenance',_indexes)
security_event=install_security(app,store,BASE)
def audit(actor,event,entity,item=None):
 store.insert('audit',{'actor':actor,'event':event,'entity':entity,'entity_id':item,'created':now_text()})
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
 def work(session):
  item=store.insert('equipment',{'identifier':data.identifier,'type':data.type,'site':data.site,'line':data.line,'metadata':json.dumps(data.metadata),'creator':request.state.user,'created':now_text()},session)
  store.insert_many('sensors',[{'equipment_id':item,'name':s.name,'unit':s.unit,'min_value':s.min_value,'max_value':s.max_value,'warning_z':s.warning_z,'critical_z':s.critical_z,'aliases_json':json.dumps([a.strip() for a in s.aliases if a.strip()])} for s in data.sensors],session)
  return item
 try:item=store.transaction(work)
 except DuplicateKeyError:raise HTTPException(409,'Equipment identifier already exists')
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
 if True:
  equipment=store.one('equipment',{'id':item})
  if not equipment:raise HTTPException(404,'Equipment not found')
  digest=hashlib.sha256(raw).hexdigest();prior_batch=store.one('ingestion_batches',{'equipment_id':item,'sha256':digest},{'response_json':1})
  if prior_batch:return {**json.loads(prior_batch['response_json']),'idempotent_replay':True}
  sensor_rows=store.all('sensors',{'equipment_id':item},sort=[('id',ASCENDING)]);sensors={};
  for configured in sensor_rows:
   sensors[configured['name'].strip().casefold()]=configured
   for alias in json.loads(configured.get('aliases_json') or '[]'):sensors[alias.strip().casefold()]=configured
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
  parsed.sort(key=lambda x:x[0])
  def work(session):
   inserted=alerts=0
   # Per-sensor readings ordered by timestamp, loaded once; replaces the per-row SELECTs
   # (history before the timestamp, last PERSISTENCE_WINDOW severities up to it).
   sensor_ids=sorted({x[1]['id'] for x in parsed});series={sid:[] for sid in sensor_ids}
   for r in store.all('readings',{'sensor_id':{'$in':sensor_ids}},{'id':1,'sensor_id':1,'timestamp':1,'value':1,'operating_mode':1,'load_value':1,'severity':1},sort=[('timestamp',ASCENDING),('id',ASCENDING)],session=session):
    series[r['sensor_id']].append(r)
   if any(t in {x['timestamp'] for x in series[sid]} for sid,t in seen):raise HTTPException(409,'A sensor reading with this timestamp already exists')
   reading_of={}
   for r in store.all('readings',{'id':{'$in':[a['reading_id'] for a in store.all('alerts',{'equipment_id':item,'status':'open'},{'reading_id':1},session=session)]}},{'id':1,'sensor_id':1},session=session):reading_of[r['id']]=r['sensor_id']
   open_alert={}  # sensor_id -> latest open alert (highest id), as the JOIN ... ORDER BY a.id DESC LIMIT 1 found it
   for a in store.all('alerts',{'equipment_id':item,'status':'open'},sort=[('id',ASCENDING)],session=session):
    sid=reading_of.get(a['reading_id'])
    if sid is not None:open_alert[sid]=a
   first_reading=store.reserve_ids('readings',len(parsed),session);new_readings=[];new_alerts=[];changed_alerts={};stamp=datetime.now(timezone.utc).isoformat
   for offset,(timestamp,sensor,value,operating_mode,load_value) in enumerate(parsed):
    timeline=series[sensor['id']];times=[x['timestamp'] for x in timeline];position=bisect.bisect_left(times,timestamp)
    history=[(x['timestamp'],x['value'],x.get('operating_mode',''),x.get('load_value')) for x in timeline[:position]]
    score,severity,evidence=analyze(history,value,sensor,timestamp,operating_mode,load_value);reading_id=first_reading+offset
    reading={'_id':reading_id,'id':reading_id,'equipment_id':item,'sensor_id':sensor['id'],'timestamp':timestamp,'value':value,'score':score,'severity':severity,'evidence':evidence,'detector_version':DETECTOR,'operating_mode':operating_mode,'load_value':load_value}
    new_readings.append(reading);timeline.insert(position,reading);inserted+=1
    recent=[x['severity'] for x in reversed(timeline[:position+1])][:PERSISTENCE_WINDOW]
    persistent=sum(x!='normal' for x in recent)>=PERSISTENCE_REQUIRED
    if severity!='normal' and persistent:
     prior=open_alert.get(sensor['id']);merged=False
     if prior and prior.get('event_end'):
      gap=(datetime.fromisoformat(timestamp)-datetime.fromisoformat(prior['event_end'])).total_seconds()/3600
      if 0<=gap<=INCIDENT_GAP_HOURS:
       combined='critical' if 'critical' in (prior['severity'],severity) else 'warning'
       prior.update({'last_reading_id':reading_id,'occurrences':(prior.get('occurrences') or 0)+1,'event_end':timestamp,'severity':combined,'message':f'{sensor["name"]} persistent {combined}: {evidence}','detector_version':DETECTOR,'evidence':evidence,'updated':stamp()})
       if 'id' in prior:changed_alerts[prior['id']]=prior
       merged=True
     if not merged:
      alert={'reading_id':reading_id,'equipment_id':item,'severity':severity,'message':f'{sensor["name"]} persistent {severity}: {evidence}','status':'open','acknowledged_by':None,'acknowledged_at':None,'created':now_text(),'last_reading_id':reading_id,'occurrences':1,'event_start':timestamp,'event_end':timestamp,'detector_version':DETECTOR,'evidence':evidence,'updated':stamp()}
      new_alerts.append(alert);open_alert[sensor['id']]=alert;alerts+=1
   store.col('readings').insert_many(new_readings,ordered=True,session=session)
   for a in changed_alerts.values():
    store.update('alerts',{'id':a['id']},{k:a[k] for k in ('last_reading_id','occurrences','event_end','severity','message','detector_version','evidence','updated')},session)
   store.insert_many('alerts',new_alerts,session)
   response={'inserted':inserted,'alerts_created':alerts,'detector_version':DETECTOR,'idempotent_replay':False}
   store.insert('ingestion_batches',{'equipment_id':item,'sha256':digest,'response_json':json.dumps(response,sort_keys=True),'actor':request.state.user,'created':now_text()},session)
   return inserted,response
  try:inserted,response=store.transaction(work)
  except DuplicateKeyError:raise HTTPException(409,'A sensor reading with this timestamp already exists')
 audit(request.state.user,f'imported {inserted} readings','equipment',item);return response
@app.get('/api/equipment')
def equipment_list():
 readings={x['_id']:x['n'] for x in store.col('readings').aggregate([{'$group':{'_id':'$equipment_id','n':{'$sum':1}}}])}
 open_alerts={x['_id']:x['n'] for x in store.col('alerts').aggregate([{'$match':{'status':'open'}},{'$group':{'_id':'$equipment_id','n':{'$sum':1}}}])}
 return [{**e,'readings':readings.get(e['id'],0),'open_alerts':open_alerts.get(e['id'],0)} for e in store.all('equipment',sort=[('identifier',ASCENDING)])]
@app.get('/api/equipment/{item}')
def equipment_detail(item:int):
 equipment=store.one('equipment',{'id':item})
 if not equipment:raise HTTPException(404,'Equipment not found')
 sensors=store.all('sensors',{'equipment_id':item},sort=[('id',ASCENDING)]);by_id={x['id']:x for x in sensors}
 readings=[{**r,'sensor':by_id[r['sensor_id']]['name'],'unit':by_id[r['sensor_id']]['unit']} for r in store.all('readings',{'equipment_id':item},sort=[('timestamp',ASCENDING),('id',ASCENDING)]) if r['sensor_id'] in by_id]
 return {'equipment':dict(equipment),'sensors':sensors,'readings':readings}
@app.get('/api/alerts')
def alerts():
 rows=store.all('alerts',sort=[('id',DESCENDING)])
 identifiers={e['id']:e['identifier'] for e in store.all('equipment',{},{'id':1,'identifier':1})}
 sensor_of={r['id']:r['sensor_id'] for r in store.all('readings',{'id':{'$in':[a['reading_id'] for a in rows]}},{'id':1,'sensor_id':1})}
 names={x['id']:x['name'] for x in store.all('sensors',{},{'id':1,'name':1})}
 return [{**a,'identifier':identifiers[a['equipment_id']],'sensor':names[sensor_of[a['reading_id']]]} for a in rows if a['equipment_id'] in identifiers and sensor_of.get(a['reading_id']) in names]
@app.post('/api/alerts/{item}/acknowledge')
def acknowledge(item:int,request:Request):
 require_roles(request,'admin','reviewer')
 if store.update('alerts',{'id':item,'status':'open'},{'status':'acknowledged','acknowledged_by':request.state.user,'acknowledged_at':now_text()})!=1:raise HTTPException(409,'Alert is missing or already acknowledged')
 audit(request.state.user,'acknowledged','alert',item);return {'id':item,'status':'acknowledged'}
class WorkOrderCreate(BaseModel):
 alert_id:int|None=None;equipment_id:int;title:str=Field(min_length=3,max_length=160);assignee:str=Field(min_length=2,max_length=100);notes:str=Field(default='',max_length=1000)
@app.post('/api/work-orders')
def create_order(data:WorkOrderCreate,request:Request):
 require_roles(request,'admin','operator')
 def work(session):
  if not store.exists('equipment',{'id':data.equipment_id},session):raise HTTPException(404,'Equipment not found')
  if data.alert_id and not store.exists('alerts',{'id':data.alert_id,'equipment_id':data.equipment_id},session):raise HTTPException(422,'Alert does not belong to equipment')
  stamp=now_text();item=store.insert('work_orders',{'alert_id':data.alert_id,'equipment_id':data.equipment_id,'title':data.title,'assignee':data.assignee,'status':'open','notes':data.notes,'creator':request.state.user,'created':stamp,'updated':stamp},session)
  store.insert('work_order_history',{'work_order_id':item,'actor':request.state.user,'status':'open','note':data.notes,'created':stamp},session);return item
 item=store.transaction(work)
 audit(request.state.user,'created','work_order',item);return {'id':item,'status':'open'}
class WorkUpdate(BaseModel):status:str;assignee:str=Field(min_length=2,max_length=100);note:str=Field(min_length=2,max_length=1000)
@app.post('/api/work-orders/{item}/update')
def update_order(item:int,data:WorkUpdate,request:Request):
 require_roles(request,'admin','operator')
 if data.status not in ('open','in_progress','closed'):raise HTTPException(422,'Invalid work-order status')
 def work(session):
  if store.update('work_orders',{'id':item},{'status':data.status,'assignee':data.assignee,'notes':data.note,'updated':now_text()},session)!=1:raise HTTPException(404,'Work order not found')
  store.insert('work_order_history',{'work_order_id':item,'actor':request.state.user,'status':data.status,'note':data.note,'created':now_text()},session)
 store.transaction(work)
 audit(request.state.user,'updated '+data.status,'work_order',item);return {'id':item,'status':data.status}
@app.get('/api/work-orders')
def work_orders():
 identifiers={e['id']:e['identifier'] for e in store.all('equipment',{},{'id':1,'identifier':1})}
 return [{**w,'identifier':identifiers[w['equipment_id']]} for w in store.all('work_orders',sort=[('id',DESCENDING)]) if w['equipment_id'] in identifiers]
@app.get('/api/work-orders/{item}/history')
def work_history(item:int):
 return store.all('work_order_history',{'work_order_id':item},sort=[('id',ASCENDING)])
@app.get('/api/export.csv')
def export():
 identifiers={e['id']:e['identifier'] for e in store.all('equipment',{},{'id':1,'identifier':1})};sensor_map={x['id']:x for x in store.all('sensors')}
 rows=[{'identifier':identifiers[r['equipment_id']],'sensor':sensor_map[r['sensor_id']]['name'],'unit':sensor_map[r['sensor_id']]['unit'],**{k:r.get(k) for k in ('timestamp','value','score','severity','evidence','detector_version')}} for r in store.all('readings',sort=[('timestamp',ASCENDING),('id',ASCENDING)]) if r['equipment_id'] in identifiers and r['sensor_id'] in sensor_map]
 out=io.StringIO();fields=['identifier','sensor','unit','timestamp','value','score','severity','evidence','detector_version'];w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(neutralize_csv_dict(row) for row in rows);return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="maintenance-readings.csv"'})
@app.get('/api/audit')
def audit_log(request:Request):
 require_roles(request,'admin','reviewer')
 return store.all('audit',sort=[('id',DESCENDING)],limit=200)

def require_integration(request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','');supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'CMMS integration contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')
@app.get('/api/integration/v1/work-orders')
def cmms_contract(request:Request):
 require_integration(request)
 identifiers={e['id']:e['identifier'] for e in store.all('equipment',{},{'id':1,'identifier':1})};alert_map={a['id']:a for a in store.all('alerts',{},{'id':1,'severity':1,'event_start':1,'event_end':1,'detector_version':1})}
 rows=[]
 for w in store.all('work_orders',sort=[('id',ASCENDING)]):
  if w['equipment_id'] not in identifiers:continue
  a=alert_map.get(w.get('alert_id')) or {};rows.append({**w,'identifier':identifiers[w['equipment_id']],'alert_severity':a.get('severity'),'event_start':a.get('event_start'),'event_end':a.get('event_end'),'detector_version':a.get('detector_version')})
 return {'contract_version':'v1','source_system':'predictive-maintenance','capability':'advisory_statistical_anomaly','work_orders':rows}
