const {chromium}=require('playwright'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
 const p=await browser.newPage({offline:true,viewport:{width:1440,height:960}});
 const errors=[]; p.on('pageerror',e=>errors.push(e.message));
 await p.goto(require('url').pathToFileURL(require('path').resolve('results/kg/graph.html')).href);
 const count=()=>p.locator('.node').count();
 assert.equal(await count(),13);
 await p.selectOption('#depth','2'); assert(await count()>7&&await count()<=19);
 await p.locator('.edge').nth(1).locator('.line').evaluate(el=>{let q=el.getPointAtLength(el.getTotalLength()/2).matrixTransform(el.getScreenCTM());document.elementFromPoint(q.x,q.y).dispatchEvent(new MouseEvent('click',{bubbles:true}))});
 assert.equal(await p.locator('#triple').textContent(),await p.locator('#relations button').nth(1).textContent());
 await p.fill('#query','SVM');await p.press('#query','Enter');
 assert.match(await p.textContent('#title'),/Support Vector Machine/i);
 await p.click('#back');assert.match(await p.textContent('#title'),/PhoBERT/);
 await p.evaluate(()=>show(E.findIndex(e=>e[4].length>1)));await p.selectOption('#pages',{index:1});
 assert(await p.evaluate(()=>$('proof').textContent.includes(C[selected[1]][2])));
 await p.evaluate(()=>go(adj.findIndex(a=>!a.size)));assert.equal(await count(),1);assert(await p.isHidden('#detail'));
 await p.click('#reset');await p.fill('#query','xu ly ngon ngu tu nhien');await p.press('#query','Enter');assert.match(await p.textContent('#title'),/xử lý ngôn ngữ tự nhiên/i);
 assert.deepEqual(errors,[]); console.log('PASS offline Chrome');
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
