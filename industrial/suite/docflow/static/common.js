
const $=id=>document.getElementById(id);
async function request(path,opt={}){let r=await fetch('/api'+path,opt);let ct=r.headers.get('content-type')||'';let data=ct.includes('json')?await r.json():await r.text();if(r.status===401){location.href='/login';throw new Error('Sign in required')} if(!r.ok)throw Error(typeof data==='object'?(data.detail||JSON.stringify(data)):data);return data}
function jsonPost(path,data){return request(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function flash(message,isError=false){let n=$('notice');n.className='note '+(isError?'error':'ok');n.textContent=message;n.classList.remove('hidden');setTimeout(()=>n.classList.add('hidden'),7000)}
function fmt(n){return Number(n||0).toLocaleString('en-IN',{maximumFractionDigits:2})}
function tab(id){document.querySelectorAll('[data-panel]').forEach(x=>x.classList.toggle('hidden',x.dataset.panel!==id));document.querySelectorAll('[data-tab]').forEach(x=>x.classList.toggle('active',x.dataset.tab===id))}
function rows(items,keys){return items.map(o=>'<tr>'+keys.map(k=>'<td>'+esc(o[k])+'</td>').join('')+'</tr>').join('')}
function decisionDialog(title,defaultText=''){
 return new Promise(resolve=>{let d=document.createElement('dialog');d.setAttribute('aria-labelledby','decisionTitle');d.innerHTML=`<form method="dialog" class="decision-form"><h2 id="decisionTitle">${esc(title)}</h2><label for="decisionNote">Decision rationale</label><textarea id="decisionNote" required>${esc(defaultText)}</textarea><div class="row"><button value="confirm">Confirm decision</button><button class="alt" value="cancel">Cancel</button></div></form>`;document.body.appendChild(d);d.addEventListener('close',()=>{let value=d.returnValue==='confirm'?d.querySelector('textarea').value.trim():null;d.remove();resolve(value)});d.showModal();d.querySelector('textarea').focus()})
}
