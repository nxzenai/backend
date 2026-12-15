from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime, timezone
import re, csv, io, json, os, hashlib, subprocess, unicodedata, hmac, statistics
from decimal import Decimal, InvalidOperation
from fastapi import Request
import fitz
from security import require_roles

BASE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(BASE.parent))
from shared.csv_security import neutralize_csv_row
from shared.storage import ASCENDING,DESCENDING,DuplicateKeyError,Store,index as _ix,now_text,register_indexes,unique as _ux
app=FastAPI(title='NxZenAI DocFlow',version='4.0.0')
app.mount('/static',StaticFiles(directory=BASE/'static'),name='static')

def identity_key(value):
 return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',value or '')).strip().casefold()

# MongoDB collections (former docflow.db tables): docflow_documents, docflow_document_lines,
# docflow_reviews, docflow_document_links, docflow_integration_events (integer ids preserved), and
# the one-row-per-document tables docflow_source_evidence, docflow_document_actors,
# docflow_document_fingerprints, docflow_document_originals (file bytes inline as BSON binary,
# <=2 MB), docflow_document_financials, each keyed by _id = document_id.
store=Store('docflow')
def _indexes(db):
 documents=store.col('documents');seen=set()
 for row in store.all('documents',{'$or':[{'number_key':{'$in':[None,'']}},{'vendor_key':{'$in':[None,'']}},{'number_key':{'$exists':False}}]},sort=[('id',ASCENDING)]):
  # Same one-time identity-key backfill the SQLite schema setup performed.
  nk=identity_key(row['number']);vk=identity_key(row['vendor'])
  if store.exists('documents',{'kind':row['kind'],'number_key':nk,'vendor_key':vk,'id':{'$ne':row['id']}}) or (row['kind'],nk,vk) in seen:nk=f'{nk}\x1flegacy:{row["id"]}'
  documents.update_one({'id':row['id']},{'$set':{'number_key':nk,'vendor_key':vk}});seen.add((row['kind'],nk,vk))
 _ux(documents,['kind','number_key','vendor_key']);_ux(store.col('document_fingerprints'),'sha256')
 _ux(store.col('document_links'),['source_document_id','target_document_id','relation']);_ix(store.col('document_links'),'target_document_id')
 _ix(store.col('document_lines'),'document_id');_ix(store.col('reviews'),'document_id')
 _ix(store.col('integration_events'),'correlation_id')
 for table in ('documents','document_lines','reviews','document_links','integration_events'):store.seed_counter(table)
register_indexes('docflow',_indexes)

def get_all(session=None):
 return store.all('documents',sort=[('id',DESCENDING)],session=session)

def extraction_template():
 path=os.environ.get('NXZENAI_DOCFLOW_TEMPLATE_FILE','').strip()
 if not path:return {'version':'builtin-v1','fields':{},'kinds':{}}
 try:
  data=json.loads(Path(path).read_text(encoding='utf-8'))
  if not isinstance(data,dict):raise ValueError
  return {'version':str(data.get('version','customer-v1'))[:80],'fields':data.get('fields',{}),'kinds':data.get('kinds',{}),'line_pattern':data.get('line_pattern')}
 except (OSError,ValueError,json.JSONDecodeError):raise HTTPException(503,'Configured extraction template is invalid or unavailable')

def extract(text,name,extraction_method='digital_text',extraction_confidence=1.0):
 template=extraction_template()
 def pick(pattern,default=''):
  m=re.search(pattern,text,re.I|re.M)
  return m.group(1).strip() if m else default
 def pattern(field,default):return template.get('fields',{}).get(field,default)
 kind='GRN' if re.search(r'goods\s+received|GRN\s*(?:number|#)',text,re.I) else ('PO' if re.search(r'purchase\s+order|PO\s*#',text,re.I) and not re.search(r'\binvoice\b',text,re.I) else 'Invoice')
 field={'PO':r'(?:purchase\s+order\s*(?:number|no\.?|#)|PO\s*#)\s*[:#-]?\s*([A-Z0-9\-/]+)',
        'Invoice':r'(?:invoice\s*(?:number|no\.?|#)|invoice\s*#)\s*[:#-]?\s*([A-Z0-9\-/]+)',
        'GRN':r'(?:GRN\s*(?:number|no\.?|#)|goods\s+received\s*(?:number|no\.?|#))\s*[:#-]?\s*([A-Z0-9\-/]+)'}
 number=pick(template.get('kinds',{}).get(kind,{}).get('number',field[kind]));vendor=pick(pattern('vendor',r'(?:vendor|supplier)\s*[:=-]\s*(.+)'))
 amount_text=pick(pattern('total',r'^\s*(?:grand\s+total|total\s+amount|invoice\s+total|amount|total)\s*[:=₹$ ]+([0-9,]+(?:\.[0-9]{1,2})?)'))
 po_ref=pick(pattern('po_ref',r'(?:PO\s*(?:ref|reference|number|no\.?|#)|purchase\s+order\s+ref)\s*[:#=-]?\s*([A-Z0-9\-/]+)')) if kind!='PO' else number
 if not number or not vendor or (kind!='GRN' and not amount_text):raise HTTPException(422,'Required document fields missing (number, vendor, and total for PO/invoice)')
 lines=[];subtotal=Decimal('0')
 line_pattern=template.get('line_pattern') or r'^\s*(?:Item|Line)\s*[:#-]?\s*([A-Z0-9_.-]+)\s*\|\s*Qty\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:\|\s*(?:Unit\s*Price|Price)\s*[:=]\s*([0-9,.]+))?\s*$'
 for m in re.finditer(line_pattern,text,re.I|re.M):
  sku=m.group(1).upper();qty_value=Decimal(m.group(2));price_value=Decimal((m.group(3) or '0').replace(',',''))
  if qty_value<=0 or price_value<0:raise HTTPException(422,'Invalid line-item quantity or unit price')
  if sku in [x['sku'] for x in lines]:raise HTTPException(422,'Duplicate SKU on document')
  subtotal+=qty_value*price_value
  lines.append({'sku':sku,'quantity':float(qty_value),'unit_price':float(price_value)})
 if not lines:raise HTTPException(422,'No line items detected; use Item: SKU | Qty: 10 | Unit Price: 125.00')
 try:amount_decimal=Decimal(amount_text.replace(',','')) if amount_text else Decimal('0')
 except InvalidOperation:raise HTTPException(422,'Invalid declared total amount')
 def charge(field_name,label):
  charge_pattern=pattern(field_name,rf'^\s*(?:{label})\s*[:=₹$ ]+([^\r\n]+?)\s*$')
  matches=list(re.finditer(charge_pattern,text,re.I|re.M))
  if len(matches)>1:raise HTTPException(422,f'Duplicate {field_name} field')
  if not matches:return Decimal('0'),False
  value=matches[0].group(1).strip()
  if not re.fullmatch(r'[0-9,]+(?:\.[0-9]{1,2})?',value):raise HTTPException(422,f'Invalid {field_name} amount')
  try:parsed=Decimal(value.replace(',',''))
  except InvalidOperation:raise HTTPException(422,f'Invalid {field_name} amount')
  if parsed<0:raise HTTPException(422,f'Invalid {field_name} amount')
  return parsed,True
 combined_tax,combined_present=charge('tax','tax|gst|vat')
 cgst,cgst_present=charge('cgst','cgst');sgst,sgst_present=charge('sgst','sgst');igst,igst_present=charge('igst','igst');cess,cess_present=charge('cess','cess')
 component_present=cgst_present or sgst_present or igst_present or cess_present
 if combined_present and component_present:raise HTTPException(422,'Ambiguous tax structure: combined tax and component tax fields cannot coexist')
 if igst_present and (cgst_present or sgst_present):raise HTTPException(422,'Ambiguous tax structure: IGST cannot coexist with CGST or SGST')
 if cgst_present != sgst_present:raise HTTPException(422,'Incomplete tax structure: CGST and SGST must both be provided')
 tax=combined_tax if combined_present else cgst+sgst+igst+cess
 freight,_=charge('freight','freight|shipping');discount,_=charge('discount','discount');misc,_=charge('misc_charges',r'misc(?:ellaneous)?\s+charges?|other\s+charges?')
 reconciled=subtotal+tax+freight+misc-discount
 if kind!='GRN':
  if abs(reconciled-amount_decimal)>Decimal('0.01'):raise HTTPException(422,'Line subtotal plus taxes/freight/miscellaneous charges less discounts does not reconcile to declared total')
 if kind!='PO' and not po_ref:raise HTTPException(422,'PO Ref required for invoice or GRN')
 tax_components={'combined':float(combined_tax),'cgst':float(cgst),'sgst':float(sgst),'igst':float(igst),'cess':float(cess)}
 financials={'subtotal':float(subtotal),'tax':float(tax),'tax_components':tax_components,'freight':float(freight),'discount':float(discount),'misc_charges':float(misc),'reconciled_total':float(reconciled),'extraction_method':extraction_method,'extraction_confidence':extraction_confidence,'template_version':template['version']}
 return dict(filename=name,kind=kind,number=number,vendor=vendor,amount=float(amount_decimal),po_ref=po_ref,lines=lines,financials=financials)

def ocr_page(png):
 try:result=subprocess.run(['tesseract','stdin','stdout','tsv'],input=png,capture_output=True,timeout=18,check=True)
 except (subprocess.TimeoutExpired,subprocess.CalledProcessError):raise HTTPException(422,'OCR processing failed or exceeded resource limits')
 lines={};confidences=[]
 for row in result.stdout.decode('utf-8',errors='replace').splitlines()[1:]:
  columns=row.split('\t',11)
  if len(columns)==12 and columns[11].strip():
   lines.setdefault(tuple(columns[1:5]),[]).append(columns[11].strip())
   try:
    confidence=float(columns[10])
    if confidence>=0:confidences.append(confidence/100)
   except ValueError:pass
 return '\n'.join(' '.join(words) for words in lines.values()),statistics.mean(confidences) if confidences else 0.0

@app.get('/',response_class=HTMLResponse)
def page():return (BASE/'static'/'index.html').read_text()
@app.get('/api/health')
def health():return {'status':'healthy','service':'docflow'}
@app.get('/api/documents')
def docs():
 records=get_all()
 for record in records:
  if record['kind']=='GRN':record['receipt_value']=grn_receipt_value(record,records)
 return records
@app.post('/api/documents/upload')
async def upload(request:Request,file:UploadFile=File(...)):
 require_roles(request,'admin','operator','uploader')
 name=Path(file.filename or 'unnamed').name
 if not name.lower().endswith(('.txt','.pdf')):raise HTTPException(415,'Only TXT and PDF are supported')
 raw=await file.read(2_000_001)
 if len(raw)>2_000_000:raise HTTPException(413,'Maximum file size is 2 MB')
 try:
  if name.lower().endswith('.pdf'):
   d=fitz.open(stream=raw,filetype='pdf')
   if len(d)>12:raise HTTPException(422,'PDF limited to 12 pages')
   parts=[];ocr_confidences=[];used_ocr=False
   for page in d:
    page_text=page.get_text()
    if len(page_text.strip())<25:
     import shutil
     if not shutil.which('tesseract'):raise HTTPException(422,'This scanned PDF requires Tesseract OCR; install tesseract or provide a digital PDF')
     png=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).tobytes('png')
     page_text,ocr_confidence=ocr_page(png);ocr_confidences.append(ocr_confidence);used_ocr=True
    parts.append(page_text)
   text='\n'.join(parts);d.close();method='ocr' if used_ocr else 'digital_pdf';confidence=min(ocr_confidences) if ocr_confidences else 1.0
   if used_ocr and confidence<float(os.environ.get('NXZENAI_OCR_MIN_CONFIDENCE','0.80')):raise HTTPException(422,f'OCR confidence {confidence:.1%} is below the configured human-review threshold')
  else:text=raw.decode('utf-8');method='digital_text';confidence=1.0
 except HTTPException:raise
 except Exception:raise HTTPException(422,'Cannot read document')
 obj=extract(text,name,method,confidence)
 digest=hashlib.sha256(raw).hexdigest()
 def work(s):
  if store.exists('document_fingerprints',{'sha256':digest},s):raise HTTPException(409,'This exact file was already uploaded')
  document_id=store.insert('documents',{'filename':obj['filename'],'kind':obj['kind'],'number':obj['number'],'vendor':obj['vendor'],'amount':obj['amount'],'po_ref':obj['po_ref'],'status':'pending','created':datetime.now(timezone.utc).isoformat(),'review_note':'','number_key':identity_key(obj['number']),'vendor_key':identity_key(obj['vendor'])},s)
  store.insert_many('document_lines',[{'document_id':document_id,'sku':x['sku'],'quantity':x['quantity'],'unit_price':x['unit_price']} for x in obj['lines']],s)
  store.insert('document_fingerprints',{'document_id':document_id,'sha256':digest},s,key=document_id)
  store.insert('document_originals',{'document_id':document_id,'filename':obj['filename'],'content_type':file.content_type or 'application/octet-stream','sha256':digest,'size':len(raw),'content':raw,'created':now_text()},s,key=document_id)
  store.insert('document_actors',{'document_id':document_id,'actor':request.state.user},s,key=document_id)
  store.insert('source_evidence',{'document_id':document_id,'extracted_text':text[:40000]},s,key=document_id)
  f=obj['financials'];store.insert('document_financials',{'document_id':document_id,**{k:f[k] for k in ('subtotal','tax','freight','discount','misc_charges','reconciled_total','extraction_method','extraction_confidence','template_version')}},s,key=document_id)
  return document_id
 try:obj['id']=store.transaction(work)
 except DuplicateKeyError:
  raise HTTPException(409,'Document number already exists for this supplier')
 audit_event(request.state.user,'uploaded '+obj['kind']+' '+obj['number'])
 return obj

def line_items(document_id,connection=None):
 """connection: optional MongoDB session (inside a transaction)."""
 return [{k:x[k] for k in ('sku','quantity','unit_price')} for x in store.all('document_lines',{'document_id':document_id},sort=[('sku',ASCENDING),('id',ASCENDING)],session=connection)]

def grn_receipt_value(doc,all_docs,connection=None):
 found=store.one('source_evidence',{'document_id':doc['id']},session=connection);source=(found['extracted_text'],) if found else None
 amount_supplied=source and re.search(r'^\s*(?:grand\s+total|total\s+amount|invoice\s+total|amount|total)\s*[:=₹$ ]+[0-9,]+(?:\.[0-9]{1,2})?\s*$',source[0],re.I|re.M)
 if amount_supplied:return {'label':'Provided receipt value','amount':doc['amount'],'derived':False}
 po=next((d for d in all_docs if d['kind']=='PO' and d['status']=='approved' and identity_key(d['number'])==identity_key(doc['po_ref']) and identity_key(d['vendor'])==identity_key(doc['vendor'])),None)
 if not po:return {'label':'Not provided','amount':None,'derived':False}
 po_lines={x['sku']:x for x in line_items(po['id'],connection)};receipt_lines=line_items(doc['id'],connection)
 if not receipt_lines or any(x['sku'] not in po_lines or Decimal(str(po_lines[x['sku']]['unit_price']))<=0 for x in receipt_lines):return {'label':'Not provided','amount':None,'derived':False}
 value=sum(Decimal(str(x['quantity']))*Decimal(str(po_lines[x['sku']]['unit_price'])) for x in receipt_lines)
 return {'label':'Derived receipt value','amount':float(value),'derived':True}

def matching(doc,all_docs,connection=None):
 if doc['kind']!='Invoice':return {'result':'not_applicable','reason':'Only invoices require three-way matching'}
 if not doc['po_ref']:return {'result':'needs_review','reason':'Invoice has no PO reference'}
 numbered=[d for d in all_docs if d['kind']=='PO' and identity_key(d['number'])==identity_key(doc['po_ref'])]
 po=next((d for d in numbered if identity_key(d['vendor'])==identity_key(doc['vendor'])),None)
 if not po:
  if numbered:return {'result':'mismatch','reason':'Supplier name differs from purchase order','discrepancies':['Supplier name differs from purchase order'],'reviewed_quantities':[]}
  return {'result':'missing_po','reason':'Purchase order not uploaded'}
 if po['status']!='approved':return {'result':'unapproved_po','reason':'Purchase order must be approved before invoice approval'}
 receipts=[d for d in all_docs if d['kind']=='GRN' and identity_key(d['po_ref'])==identity_key(doc['po_ref']) and identity_key(d['vendor'])==identity_key(po['vendor']) and d['status']=='approved']
 if not receipts:return {'result':'missing_grn','reason':'No approved goods receipt for this purchase order'}
 if any(identity_key(d['vendor'])!=identity_key(po['vendor']) for d in receipts):return {'result':'mismatch','reason':'Approved goods receipt supplier differs from purchase order','discrepancies':['Approved goods receipt supplier differs from purchase order'],'reviewed_quantities':[]}
 invoice_lines={x['sku']:x for x in line_items(doc['id'],connection)}
 po_lines={x['sku']:x for x in line_items(po['id'],connection)}
 if not invoice_lines or not set(invoice_lines).issubset(set(po_lines)):return {'result':'mismatch','reason':'Invoice contains lines absent from purchase order','discrepancies':['Invoice contains lines absent from purchase order'],'reviewed_quantities':[]}
 discrepancies=[];reviewed=[]
 for sku,x in invoice_lines.items():
  y=po_lines[sku]
  # Partial invoices are valid provided cumulative approved invoices do not exceed
  # ordered quantity or the total quantity confirmed received.
  already=sum(z['quantity'] for previous in all_docs if previous['kind']=='Invoice' and previous['id']!=doc['id'] and identity_key(previous['po_ref'])==identity_key(doc['po_ref']) and identity_key(previous['vendor'])==identity_key(po['vendor']) and previous['status']=='approved' for z in line_items(previous['id'],connection) if z['sku']==sku)
  received=sum(z['quantity'] for receipt in receipts for z in line_items(receipt['id'],connection) if z['sku']==sku)
  reviewed.append({'sku':sku,'invoice_qty':x['quantity'],'previously_approved_invoice_qty':already,'cumulative_invoice_qty':already+x['quantity'],'ordered_qty':y['quantity'],'approved_received_qty':received,'remaining_order_qty_before_invoice':max(0,y['quantity']-already),'remaining_received_qty_before_invoice':max(0,received-already)})
  if already+x['quantity']>y['quantity']+0.0001:discrepancies.append(f'Cumulative invoiced quantity exceeds ordered quantity for {sku}')
  if abs(x['unit_price']-y['unit_price'])>0.01:discrepancies.append(f'Unit price mismatch for {sku}')
  if received+0.0001 < already+x['quantity']:discrepancies.append(f'Cumulative invoiced quantity exceeds received quantity for {sku}: {received:g} received')
 if discrepancies:return {'result':'mismatch','reason':discrepancies[0],'discrepancies':discrepancies,'reviewed_quantities':reviewed,'po_id':po['id'],'receipt_ids':[r['id'] for r in receipts]}
 # Invoice subtotal is verified at extraction. A partial invoice may be below PO total.
 return {'result':'matched','reason':'Invoice line items and cumulative billed quantities are within approved PO and receipt limits','discrepancies':[],'reviewed_quantities':reviewed,'po_id':po['id'],'receipt_ids':[r['id'] for r in receipts]}

def validate_grn(doc,all_docs,connection):
 numbered=[d for d in all_docs if d['kind']=='PO' and identity_key(d['number'])==identity_key(doc['po_ref'])]
 po=next((d for d in numbered if identity_key(d['vendor'])==identity_key(doc['vendor'])),None)
 if not po:return 'Goods receipt supplier differs from purchase order' if numbered else 'Purchase order not uploaded'
 if po['status']!='approved':return 'Purchase order must be approved before goods receipt approval'
 if identity_key(doc['vendor'])!=identity_key(po['vendor']):return 'Goods receipt supplier differs from purchase order'
 po_lines={x['sku']:x for x in line_items(po['id'],connection)}
 grn_lines={x['sku']:x for x in line_items(doc['id'],connection)}
 if not set(grn_lines).issubset(po_lines):return 'Goods receipt contains lines absent from purchase order'
 previous=[d for d in all_docs if d['kind']=='GRN' and d['id']!=doc['id'] and d['status']=='approved' and identity_key(d['po_ref'])==identity_key(doc['po_ref']) and identity_key(d['vendor'])==identity_key(po['vendor'])]
 for sku,line in grn_lines.items():
  received=sum(x['quantity'] for d in previous for x in line_items(d['id'],connection) if x['sku']==sku)
  if received+line['quantity']>po_lines[sku]['quantity']+.0001:return f'Cumulative received quantity exceeds ordered quantity for {sku}'
 return None

@app.get('/api/documents/{document_id}/match')
def match_doc(document_id:int):
 docs=get_all();item=next((x for x in docs if x['id']==document_id),None)
 if not item:raise HTTPException(404,'Document not found')
 return matching(item,docs)
class Review(BaseModel):
 status:str
 note:str=''
@app.post('/api/documents/{document_id}/review')
def review_doc(document_id:int,review:Review,request:Request):
 require_roles(request,'admin','reviewer')
 if review.status not in ('approved','rejected','pending'):raise HTTPException(422,'Invalid status')
 if review.status=='pending':raise HTTPException(422,'Only approval or rejection is allowed')
 def work(c):
  docs=get_all(c);item=next((x for x in docs if x['id']==document_id),None)
  if not item:raise HTTPException(404,'Document not found')
  if item['status']!='pending':raise HTTPException(409,'Reviewed document is immutable; upload a corrected revision')
  approval_match=None
  linked_po=None
  if review.status=='approved':
   found=store.one('document_actors',{'document_id':document_id},session=c);actor=(found['actor'],) if found else None
   if actor and actor[0]==request.state.user:raise HTTPException(403,'Maker-checker separation: document creator cannot approve their own document')
   if item['kind']=='Invoice':
    approval_match=matching(item,docs,c)
    if approval_match['result']!='matched':raise HTTPException(409,'Cannot approve invoice until its approved PO and goods receipts match')
   if item['kind']=='GRN':
    reason=validate_grn(item,docs,c)
    if reason:raise HTTPException(409,reason)
    linked_po=next(d for d in docs if d['kind']=='PO' and identity_key(d['number'])==identity_key(item['po_ref']) and identity_key(d['vendor'])==identity_key(item['vendor']))
  if store.update('documents',{'id':document_id,'status':'pending'},{'status':review.status,'review_note':review.note[:500]},c)!=1:raise HTTPException(409,'Document was reviewed concurrently')
  store.insert('reviews',{'document_id':document_id,'actor':request.state.user,'from_status':'pending','to_status':review.status,'note':review.note[:500],'created':now_text()},c)
  def link(target,relation):  # INSERT OR IGNORE
   if not store.exists('document_links',{'source_document_id':document_id,'target_document_id':target,'relation':relation},c):
    store.insert('document_links',{'source_document_id':document_id,'target_document_id':target,'relation':relation,'created':now_text()},c)
  if review.status=='approved' and linked_po:
   link(linked_po['id'],'received_against')
  if review.status=='approved' and approval_match:
   link(approval_match['po_id'],'invoiced_against')
   for receipt_id in approval_match['receipt_ids']:
    link(receipt_id,'supported_by_receipt')
 store.transaction(work)
 audit_event(request.state.user,'reviewed document '+str(document_id)+' '+review.status)
 return {'id':document_id,'status':review.status}
@app.get('/api/documents/{document_id}/detail')
def detail(document_id:int):
 doc=next((x for x in get_all() if x['id']==document_id),None)
 if not doc:raise HTTPException(404,'Document not found')
 history=[{k:r.get(k) for k in ('actor','from_status','to_status','note','created')} for r in store.all('reviews',{'document_id':document_id},sort=[('id',DESCENDING)])]
 found=store.one('source_evidence',{'document_id':document_id});source=(found['extracted_text'],) if found else None
 found=store.one('document_originals',{'document_id':document_id},{'content':0});original={k:found.get(k) for k in ('filename','content_type','sha256','size','created')} if found else None
 financials=store.one('document_financials',{'document_id':document_id})
 links=[{k:x.get(k) for k in ('source_document_id','target_document_id','relation','created')} for x in store.all('document_links',{'$or':[{'source_document_id':document_id},{'target_document_id':document_id}]},sort=[('id',ASCENDING)])]
 return {'document':doc,'lines':line_items(document_id),'financials':dict(financials) if financials else None,'match':matching(doc,get_all()),'history':history,'source_text':source[0] if source else 'Original extraction unavailable for older records','original':dict(original) if original else None,'relationships':links}

@app.get('/api/documents/{document_id}/original')
def original_document(document_id:int,request:Request):
 found=store.one('document_actors',{'document_id':document_id});actor=(found['actor'],) if found else None
 if request.state.role not in ('admin','reviewer') and (not actor or actor[0]!=request.state.user):raise HTTPException(403,'Not authorized to access original evidence')
 row=store.one('document_originals',{'document_id':document_id})
 if row:row['content']=bytes(row['content'])
 if not row:raise HTTPException(404,'Original document evidence is unavailable')
 safe_name=Path(row['filename']).name.replace('"','')
 return Response(content=row['content'],media_type=row['content_type'],headers={'Content-Disposition':f'attachment; filename="{safe_name}"','X-Content-SHA256':row['sha256']})

def require_integration(request:Request):
 expected=os.environ.get('NXZENAI_INTEGRATION_KEY','')
 supplied=request.headers.get('x-nxzenai-integration-key','')
 if not expected:raise HTTPException(503,'Integration contract is not configured')
 if not hmac.compare_digest(expected,supplied):raise HTTPException(401,'Invalid integration credential')

def receipt_contract(c,row):
 """c: optional MongoDB session."""
 found=store.one('document_fingerprints',{'document_id':row['id']},session=c);fingerprint=(found['sha256'],) if found else None
 if not fingerprint:raise HTTPException(409,'Receipt fingerprint unavailable')
 found=store.one('reviews',{'document_id':row['id'],'to_status':'approved'},{'created':1},sort=[('id',DESCENDING)],session=c);approved=(found['created'],) if found else None
 return {'contract_version':'v1','source_system':'docflow','source_type':'approved_goods_receipt','source_id':f'docflow:grn:{fingerprint[0]}','source_record_id':row['id'],'source_fingerprint':fingerprint[0],'number':row['number'],'vendor':row['vendor'],'po_ref':row['po_ref'],'status':row['status'],'lines':line_items(row['id'],c),'approved_at':approved[0] if approved else None}

@app.get('/api/integration/v1/receipts')
def integration_receipts(request:Request):
 require_integration(request)
 rows=store.all('documents',{'kind':'GRN','status':'approved'},sort=[('id',DESCENDING)])
 return {'contract_version':'v1','receipts':[receipt_contract(None,row) for row in rows]}

@app.get('/api/integration/v1/receipts/{document_id}')
def integration_receipt(document_id:int,request:Request):
 require_integration(request)
 correlation=request.headers.get('x-correlation-id','').strip()[:120]
 if not correlation:raise HTTPException(422,'Correlation identifier required')
 row=store.one('documents',{'id':document_id,'kind':'GRN','status':'approved'})
 if not row:raise HTTPException(404,'Approved receipt not found')
 result=receipt_contract(None,row)
 store.insert('integration_events',{'correlation_id':correlation,'event':'approved receipt exported','entity_id':document_id,'created':now_text()})
 return {**result,'correlation_id':correlation}

@app.get('/api/dashboard')
def dashboard():
 docs=get_all();invoice=[d for d in docs if d['kind']=='Invoice'];counts={}
 for d in invoice:
  result=matching(d,docs)['result'] if d['status']=='pending' else d['status']
  counts[result]=counts.get(result,0)+1
 return {'total_documents':len(docs),'invoices':len(invoice),'pending_invoices':sum(d['status']=='pending' for d in invoice),'blocked_invoices':sum(matching(d,docs)['result']!='matched' for d in invoice if d['status']=='pending'),'approved_invoices':sum(d['status']=='approved' for d in invoice),'invoice_value_pending':round(sum(d['amount'] for d in invoice if d['status']=='pending'),2),'by_status':counts}

@app.get('/api/documents/{document_id}/comparison')
def comparison(document_id:int):
 docs=get_all();doc=next((d for d in docs if d['id']==document_id),None)
 if not doc:raise HTTPException(404,'Document not found')
 m=matching(doc,docs)
 po=next((d for d in docs if d['kind']=='PO' and identity_key(d['number'])==identity_key(doc['po_ref']) and identity_key(d['vendor'])==identity_key(doc['vendor'])),None)
 grns=[d for d in docs if d['kind']=='GRN' and identity_key(d['po_ref'])==identity_key(doc['po_ref']) and po and identity_key(d['vendor'])==identity_key(po['vendor'])]
 invoices={x['sku']:x for x in line_items(doc['id'])}
 po_lines={x['sku']:x for x in line_items(po['id'])} if po else {}
 received={}
 for g in grns:
  if g['status']!='approved':continue
  for line in line_items(g['id']):received[line['sku']]=received.get(line['sku'],0)+line['quantity']
 rows=[]
 for sku in sorted(set(invoices)|set(po_lines)):
  iv=invoices.get(sku,{}) ; pv=po_lines.get(sku,{})
  i_qty=iv.get('quantity');p_qty=pv.get('quantity');rec=received.get(sku,0)
  billed=sum(z['quantity'] for d in docs if d['kind']=='Invoice' and d['id']!=doc['id'] and identity_key(d['po_ref'])==identity_key(doc['po_ref']) and po and identity_key(d['vendor'])==identity_key(po['vendor']) and d['status']=='approved' for z in line_items(d['id']) if z['sku']==sku)
  valid=i_qty is not None and p_qty is not None and i_qty+billed<=p_qty+.0001 and rec+.0001>=i_qty+billed and abs(iv.get('unit_price',-1)-pv.get('unit_price',-2))<.01
  rows.append({'sku':sku,'invoice_qty':i_qty,'po_qty':p_qty,'received_qty':rec,'invoice_price':iv.get('unit_price'),'po_price':pv.get('unit_price'),'valid':valid})
 return {'document':doc,'match':m,'po':po,'grns':grns,'rows':rows}

@app.get('/api/export.csv')
def export_csv():
 output=io.StringIO();w=csv.writer(output);w.writerow(['id','filename','kind','number','vendor','amount','po_ref','status','match','review_note'])
 docs=get_all()
 for item in docs:
  w.writerow(neutralize_csv_row([item[x] for x in ['id','filename','kind','number','vendor','amount','po_ref','status']]+[matching(item,docs)['result'],item['review_note']]))
 output.seek(0)
 return StreamingResponse(iter([output.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment;filename=docflow_review.csv'})

# Auth is installed after routes to keep each application self-contained.
from security import install_security
audit_event = install_security(app, store, BASE)
