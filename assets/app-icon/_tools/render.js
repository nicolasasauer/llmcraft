// Rendert ein SVG in PNGs mit durchsichtigem Hintergrund.
// Aufruf: node render.js <eingabe.svg> <größe>:<ausgabe.png> [<größe>:<ausgabe.png> ...]
// Braucht Playwright mit Chromium (`npm i playwright`, `npx playwright install chromium`).
const { chromium } = require('playwright');
const fs = require('fs');

(async () => {
  const [svg, ...jobs] = process.argv.slice(2);
  const data = fs.readFileSync(svg, 'utf8');
  const browser = await chromium.launch();
  for (const job of jobs) {
    const [size, out] = job.split(':');
    const n = parseInt(size, 10);
    const page = await browser.newPage({ viewport: { width: n, height: n } });
    const sized = data.replace('<svg ', `<svg width="${n}" height="${n}" `);
    await page.setContent(`<html><body style="margin:0;background:transparent">${sized}</body></html>`);
    await page.screenshot({ path: out, omitBackground: true });
    await page.close();
  }
  await browser.close();
})();
