from pathlib import Path
import csv,hashlib,hmac,io,json,math,os,statistics,sys
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from fastapi import FastAPI,File,HTTPException,Request,UploadFile
from fastapi.responses import HTMLResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE.parent))
from shared.auth import install_security,require_roles
from shared.csv_security import neutralize_csv_dict
from shared.storage import ASCENDING,DESCENDING,DuplicateKeyError,Store,index as _ix,now_text,register_indexes,unique as _ux
LOCAL_ZONE=ZoneInfo(os.environ.get('NXZENAI_ENERGY_TIMEZONE','Asia/Kolkata'));ANALYZER='interval-energy-accounting/1.0'
app=FastAPI(title='NxZenAI Energy Intelligence',version='1.0.0');app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')
# MongoDB collections (former energy.db tables): energy_meters, energy_readings, energy_alerts,
# energy_actions, energy_action_history, energy_audit. Integer ids are preserved.
store=Store('energy')
def _indexes(db):
 _ux(store.col('meters'),'identifier');_ux(store.col('readings'),['meter_id','timestamp']);_ux(store.col('alerts'),'reading_id')
 _ix(store.col('readings'),'timestamp');_ix(store.col('alerts'),'meter_id');_ix(store.col('actions'),'meter_id');_ix(store.col('action_history'),'action_id')
 for table in ('meters','readings','alerts','actions','action_history','audit'):store.seed_counter(table)
register_indexes('energy',_indexes)
security_event=install_security(app,store,BASE)
def audit(actor,event,entity,item=None):
 store.insert('audit',{'actor':actor,'event':event,'entity':entity,'entity_id':item,'created':now_text()})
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
  item=store.insert('meters',{'identifier':data.identifier,'facility':data.facility,'reading_type':data.reading_type,'energy_unit':data.energy_unit,'demand_unit':data.demand_unit,'expected_interval_min':data.expected_interval_min,'tariff_per_kwh':data.tariff_per_kwh,'creator':request.state.user,'created':now_text(),'tariff_schedule_json':json.dumps([x.model_dump() for x in periods],sort_keys=True),'demand_charge_per_kw':data.demand_charge_per_kw,'tax_pct':data.tax_pct,'fixed_adjustment':data.fixed_adjustment,'anomaly_multiplier':data.anomaly_multiplier})
 except DuplicateKeyError:raise HTTPException(409,'Meter identifier already exists')
 audit(request.state.user,'created','meter',item);return {'id':item}
@app.post('/api/meters/{item}/readings/import')
async def ingest(item:int,request:Request,file:UploadFile=File(...)):
 require_roles(request,'admin','operator','uploader');raw=await file.read(2_000_001)
 if len(raw)>2_000_000:raise HTTPException(413,'Maximum CSV size is 2 MB')
 try:reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')));rows=list(reader)
 except Exception:raise HTTPException(422,'CSV must be valid UTF-8')
 if not reader.fieldnames or not {'timestamp','value','unit'}.issubset(reader.fieldnames):raise HTTPException(422,'CSV columns required: timestamp,value,unit; optional demand_kw,production_units')
 if not rows or len(rows)>20000:raise HTTPException(422,'CSV must contain 1 to 20000 rows')
 if True:
  meter=store.one('meters',{'id':item})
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
  parsed.sort()
  def work(s):
   inserted=resets=missing=anomalies=0
   # One read replaces the per-row SELECTs: imports must append after the latest stored
   # timestamp, so the previous reading and rolling history come from this ordered list.
   stored=store.all('readings',{'meter_id':item},{'timestamp':1,'raw_value':1,'consumption_kwh':1,'operating_mode':1},sort=[('timestamp',ASCENDING)],session=s)
   existing_times={x['timestamp'] for x in stored}
   duplicates=sorted(key for key in seen if key in existing_times)
   if duplicates:raise HTTPException(409,'A reading already exists for this meter and timestamp')
   latest=stored[-1] if stored else None
   if latest and parsed[0][0] <= datetime.fromisoformat(latest['timestamp']):
    raise HTTPException(409,'Out-of-order/backfill import rejected: readings must append after the latest stored timestamp so cumulative intervals, demand and cost remain reliable')
   schedule=json.loads(meter.get('tariff_schedule_json') or '[]');timeline=list(stored);new_rows=[];alert_messages=[]
   for t,value,demand,production,operating_mode in parsed:
    prev=timeline[-1] if timeline else None;gap_min=(t-datetime.fromisoformat(prev['timestamp'])).total_seconds()/60 if prev else meter['expected_interval_min'];missing_before=max(0,math.ceil(gap_min/meter['expected_interval_min'])-1) if prev else 0;reset=0
    if meter['reading_type']=='cumulative':
     consumption=None if not prev else value-prev['raw_value']
     if consumption is not None and consumption<0:reset=1;consumption=None
    else:consumption=value
    calculated_demand=demand
    if calculated_demand is None and consumption is not None and gap_min>0:calculated_demand=consumption/(gap_min/60)
    history=[]
    for x in reversed(timeline):
     if x.get('consumption_kwh') is not None and (operating_mode=='' or x.get('operating_mode','')==operating_mode):
      history.append(x['consumption_kwh'])
      if len(history)==30:break
    local_hour=t.astimezone(LOCAL_ZONE).hour;rate=next((period['rate_per_kwh'] for period in schedule if period['start_hour']<=local_hour<period['end_hour']),meter['tariff_per_kwh'])
    anomaly='normal';evidence=f'{meter["reading_type"]} kWh reading; interval={gap_min:g} min; timezone={LOCAL_ZONE}; tariff assumption={rate:g} INR/kWh; mode={operating_mode or "unspecified"}'
    if reset:anomaly='meter_reset';evidence+='; negative cumulative delta detected and excluded'
    elif consumption is not None and len(history)>=5:
     med=statistics.median(history)
     if med>0 and consumption>med*meter['anomaly_multiplier']:anomaly='high_consumption';evidence+=f'; consumption {consumption:g} exceeds {meter["anomaly_multiplier"]:g}x rolling median {med:g}'
    cost=consumption*rate if consumption is not None else None
    reading={'meter_id':item,'timestamp':t.isoformat(),'raw_value':value,'unit':'kWh','consumption_kwh':consumption,'demand_kw':calculated_demand,'production_units':production,'cost_estimate':cost,'missing_before':missing_before,'reset_detected':reset,'anomaly':anomaly,'evidence':evidence,'source_sha256':source_sha256,'source_name':source_name,'operating_mode':operating_mode}
    new_rows.append(reading);timeline.append(reading);alert_messages.append(evidence if anomaly!='normal' else None);inserted+=1;resets+=reset;missing+=missing_before
   ids=store.insert_many('readings',new_rows,s)
   alerts=[{'reading_id':rid,'meter_id':item,'message':message,'status':'open','reviewed_by':None,'created':now_text()} for rid,message in zip(ids,alert_messages) if message is not None]
   store.insert_many('alerts',alerts,s);anomalies=len(alerts)
   return inserted,resets,missing,anomalies
  try:inserted,resets,missing,anomalies=store.transaction(work)
  except DuplicateKeyError:raise HTTPException(409,'A reading already exists for this meter and timestamp')
 audit(request.state.user,f'imported {inserted} readings','meter',item);return {'inserted':inserted,'resets':resets,'missing_intervals':missing,'anomalies':anomalies}
@app.get('/api/meters')
def meters():
 # COUNT/COALESCE(SUM) as SQLite computed them: values added left to right in the
 # (meter_id, timestamp) index order, so the totals are bit-identical.
 result=[]
 for m in store.all('meters',sort=[('identifier',ASCENDING)]):
  rows=store.all('readings',{'meter_id':m['id']},{'consumption_kwh':1,'cost_estimate':1},sort=[('timestamp',ASCENDING),('id',ASCENDING)])
  result.append({**m,'readings':len(rows),'consumption_kwh':sum(x['consumption_kwh'] for x in rows if x.get('consumption_kwh') is not None),'estimated_cost':sum(x['cost_estimate'] for x in rows if x.get('cost_estimate') is not None)})
 return result
@app.get('/api/meters/{item}')
def meter_detail(item:int):
 meter=store.one('meters',{'id':item})
 if not meter:raise HTTPException(404,'Meter not found')
 readings=store.all('readings',{'meter_id':item},sort=[('timestamp',ASCENDING)])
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
 alert_rows=store.all('alerts');meter_map={m['id']:m for m in store.all('meters',{'id':{'$in':list({a['meter_id'] for a in alert_rows})}})}
 reading_map={r['id']:r for r in store.all('readings',{'id':{'$in':[a['reading_id'] for a in alert_rows]}},{'id':1,'timestamp':1,'consumption_kwh':1,'demand_kw':1,'anomaly':1,'evidence':1})}
 rows=[]
 for a in alert_rows:
  m=meter_map.get(a['meter_id']);r=reading_map.get(a['reading_id'])
  if m and r:rows.append({**a,'identifier':m['identifier'],'expected_interval_min':m['expected_interval_min'],'timestamp':r['timestamp'],'observed_consumption_kwh':r.get('consumption_kwh'),'demand_kw':r.get('demand_kw'),'anomaly':r['anomaly'],'evidence':r['evidence']})
 rows.sort(key=lambda x:(x['meter_id'],x['timestamp']))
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
 if store.update('alerts',{'id':item,'status':'open'},{'status':'reviewed','reviewed_by':request.state.user})!=1:raise HTTPException(409,'Alert missing or already reviewed')
 audit(request.state.user,'reviewed','alert',item);return {'id':item,'status':'reviewed'}
class Action(BaseModel):meter_id:int;alert_id:int|None=None;title:str=Field(min_length=3,max_length=160);owner:str=Field(min_length=2,max_length=100);note:str=Field(min_length=2,max_length=1000)
@app.post('/api/actions')
def create_action(data:Action,request:Request):
 require_roles(request,'admin','operator')
 if not store.exists('meters',{'id':data.meter_id}):raise HTTPException(404,'Meter not found')
 if data.alert_id and not store.exists('alerts',{'id':data.alert_id,'meter_id':data.meter_id}):raise HTTPException(422,'Alert does not belong to selected meter')
 def work(s):
  stamp=now_text();item=store.insert('actions',{'meter_id':data.meter_id,'alert_id':data.alert_id,'title':data.title,'owner':data.owner,'status':'open','note':data.note,'creator':request.state.user,'created':stamp,'updated':stamp},s)
  store.insert('action_history',{'action_id':item,'actor':request.state.user,'status':'open','note':data.note,'created':stamp},s);return item
 item=store.transaction(work)
 audit(request.state.user,'created','action',item);return {'id':item,'status':'open'}
@app.post('/api/actions/{item}/close')
def close_action(item:int,request:Request):
 require_roles(request,'admin','operator')
 def work(s):
  if store.update('actions',{'id':item,'status':'open'},{'status':'closed','updated':now_text()},s)!=1:raise HTTPException(409,'Action missing or already closed')
  store.insert('action_history',{'action_id':item,'actor':request.state.user,'status':'closed','note':'Closed after documented follow-up; savings not claimed','created':now_text()},s)
 store.transaction(work)
 audit(request.state.user,'closed','action',item);return {'id':item,'status':'closed'}
@app.get('/api/actions')
def actions():
 identifiers={m['id']:m['identifier'] for m in store.all('meters',{},{'id':1,'identifier':1})}
 return [{**a,'identifier':identifiers[a['meter_id']]} for a in store.all('actions',sort=[('id',DESCENDING)]) if a['meter_id'] in identifiers]
@app.get('/api/export.csv')
def export():
 meter_map={m['id']:m for m in store.all('meters')}
 rows=[{'identifier':m['identifier'],'facility':m['facility'],'reading_type':m['reading_type'],**{k:r.get(k) for k in ('timestamp','raw_value','unit','consumption_kwh','demand_kw','production_units','cost_estimate','missing_before','reset_detected','anomaly','evidence')}} for r in store.all('readings',sort=[('timestamp',ASCENDING),('id',ASCENDING)]) for m in [meter_map.get(r['meter_id'])] if m]
 out=io.StringIO();fields=list(rows[0]) if rows else ['identifier','facility','reading_type','timestamp','raw_value','unit','consumption_kwh','demand_kw','production_units','cost_estimate','missing_before','reset_detected','anomaly','evidence'];w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(neutralize_csv_dict(row) for row in rows);return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="energy-report.csv"'})
@app.get('/api/audit')
def audit_log(request:Request):
 require_roles(request,'admin','reviewer')
 return store.all('audit',sort=[('id',DESCENDING)],limit=200)

def require_integration(request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','');supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'Meter adapter contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')
@app.get('/api/integration/v1/meters')
def meter_adapter_contract(request:Request):
 require_integration(request)
 meters=store.all('meters',sort=[('identifier',ASCENDING)])
 return {'contract_version':'v1','source_system':'energy-intelligence','required_reading_fields':['timestamp','value','unit'],'optional_reading_fields':['demand_kw','production_units','operating_mode'],'meters':meters}
