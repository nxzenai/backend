
const $=id=>document.getElementById(id);
async function request(path,opt={}){let r=await fetch('/api'+path,opt);let ct=r.headers.get('content-type')||'';let data=ct.includes('json')?await r.json():await r.text();if(r.status===401){location.href='/login';throw new Error('Sign in required')} if(!r.ok)throw Error(typeof data==='object'?(data.detail||JSON.stringify(data)):data);return data}
function jsonPost(path,data){return request(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})}
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function flash(message,isError=false){let n=$('notice');n.className='note '+(isError?'error':'ok');n.textContent=message;n.classList.remove('hidden');setTimeout(()=>n.classList.add('hidden'),7000)}
function fmt(n){return Number(n||0).toLocaleString('en-IN',{maximumFractionDigits:2})}
function tab(id){document.querySelectorAll('[data-panel]').forEach(x=>x.classList.toggle('hidden',x.dataset.panel!==id));document.querySelectorAll('[data-tab]').forEach(x=>x.classList.toggle('active',x.dataset.tab===id))}
function rows(items,keys){return items.map(o=>'<tr>'+keys.map(k=>'<td>'+esc(o[k])+'</td>').join('')+'</tr>').join('')}
