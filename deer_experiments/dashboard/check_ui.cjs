const { chromium } = require('C:/Users/34723/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({headless:true,channel:'msedge'});
  const page = await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:8765');
  await page.waitForFunction(()=>document.getElementById('groups').textContent.includes('30'));
  assert.match(await page.locator('#count').innerText(),/53 \/ 59/);
  await page.context().grantPermissions(['clipboard-read','clipboard-write']);
  for (const kind of ['best','worst']) {
    const name=await page.locator('#'+kind+'Name').innerText();
    assert(name.length>5);
    await page.locator('#'+kind+'Detail').click();
    assert.equal(await page.locator('#detailName').innerText(),name);
    const detail=JSON.parse(await page.locator('#detailText').textContent());
    assert.equal(await page.locator('#detailPath').innerText(),detail.local_run_dir);
    assert((await page.locator('#detailConfig').innerText()).includes(detail.lr0));
    assert((await page.locator('#detailConfig').innerText()).includes(detail.optimizer));
    await page.locator('#copyPath').click();
    assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),detail.local_run_dir);
    await page.locator('#closeDetail').click();
  }
  for (const target of ['overview','stats','runs']) {
    const headings=await page.locator('#'+target+' th').allTextContents();
    for (const label of ['Precision','Recall','mAP50','mAP50-95']) {
      assert(headings.some(h=>h.includes(label)),target+' missing '+label);
    }
    assert(!(await page.locator('#'+target+' tbody tr').first().innerText()).includes('NaN'));
  }
  await page.locator('[data-key="实验模型"]').selectOption(['YOLOv8n']);
  await page.waitForFunction(()=>document.querySelectorAll('#stats tbody tr').length===15);
  await page.locator('#runs [data-run]').first().click();
  assert.equal(await page.locator('dialog').isVisible(),true);
  await page.locator('#closeDetail').click();
  const downloadPromise=page.waitForEvent('download');
  await page.locator('#exportRows').click();
  assert.equal((await downloadPromise).suggestedFilename(),'filtered_experiments.csv');
  await page.locator('#clear').click();
  await page.waitForFunction(()=>document.querySelectorAll('#stats tbody tr').length===30);
  await page.locator('#all').check();
  await page.waitForFunction(()=>document.getElementById('count').textContent.startsWith('59 /'));
  await page.locator('#file').setInputFiles('dashboard/data/experiments.csv');
  await page.waitForFunction(()=>document.getElementById('count').textContent.startsWith('53 /'));
  await page.locator('#metric').selectOption('recall');
  await page.waitForTimeout(400);
  await page.screenshot({path:'dashboard/preview.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  assert.deepEqual(errors,[]);
  console.log('Browser checks passed: filters, statistics, details, CSV upload, export, mobile layout.');
  await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
