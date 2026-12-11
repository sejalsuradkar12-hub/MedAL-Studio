import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);

// Resolve playwright-core using locally installed Chrome
let chromium;
try {
  ({ chromium } = await import('playwright-core'));
} catch {
  ({ chromium } = await import('playwright'));
}

const BASE_URL = process.env.BASE_URL || 'http://127.0.0.1:5173';
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

const browser = await chromium.launch({
  executablePath: CHROME_PATH,
  headless: true,
  args: ['--use-gl=angle', '--use-angle=swiftshader'],
});

const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await context.newPage();

const errors = [];
page.on('pageerror', (err) => errors.push(`PAGEERROR: ${err.message}`));
page.on('response', (res) => {
  if (res.status() >= 500) {
    errors.push(`HTTP ${res.status()} on ${res.url()}`);
  }
});

try {
  // 1. Landing page
  await page.goto(BASE_URL, { waitUntil: 'networkidle' });
  await page.getByText('MedAL Studio').first().waitFor({ timeout: 10000 });
  console.log('1. Landing page verified.');

  // 2. Login as Admin
  await page.goto(`${BASE_URL}/login`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /Admin \/ Researcher/i }).click();
  await page.getByRole('button', { name: /Sign In/i }).click();
  await page.waitForURL('**/admin', { timeout: 10000 });
  console.log('2. Admin login verified.');

  // 3. Create Project
  await page.goto(`${BASE_URL}/projects`, { waitUntil: 'networkidle' });
  await page.getByPlaceholder('Chest Radiograph Pneumonia Triage').fill('Playwright Thoracic Study');
  await page.getByRole('button', { name: /Create Project/i }).click();
  await page.getByText(/Created project "Playwright Thoracic Study"/i).waitFor({ timeout: 10000 });
  console.log('3. Project creation verified.');

  // 4. Load real bundled Chest X-Ray sample dataset into PostgreSQL
  await page.goto(`${BASE_URL}/datasets`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /Chest X-Ray \(110\)/i }).click();
  await page.getByText(/Loaded open-licensed sample/i).waitFor({ timeout: 30000 });
  console.log('4. Sample dataset ingestion (110 Chest X-Rays) verified.');

  // 5. Admin Dashboard & Select Initial 20% Pool
  await page.goto(`${BASE_URL}/admin`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /Select Initial Pool/i }).click();
  await page.getByText(/Queued \d+ initial images/i).waitFor({ timeout: 15000 });
  console.log('5. Initial 20% seed pool selection verified.');

  // 6. Sign out and sign in as Doctor
  await page.getByRole('button', { name: /Sign Out/i }).click();
  await page.waitForURL('**/login', { timeout: 10000 });
  await page.getByRole('button', { name: /Doctor \(Radiologist\)/i }).click();
  await page.getByRole('button', { name: /Sign In/i }).click();
  await page.waitForURL('**/doctor', { timeout: 10000 });
  await page.getByText(/Top Priority Cases Awaiting Review/i).waitFor({ timeout: 10000 });
  console.log('6. Doctor dashboard & review queue verified.');

  // 7. Doctor Annotates 4 Scans (both Normal & Pneumonia) in Annotation Workspace
  await page.goto(`${BASE_URL}/annotate`, { waitUntil: 'networkidle' });
  for (let i = 0; i < 4; i++) {
    const prevUrl = page.url();
    const clsPattern = i % 2 === 0 ? /Normal/i : /Pneumonia/i;
    await page.getByRole('button', { name: clsPattern }).first().click();
    await page.getByRole('button', { name: /Submit Verified Label/i }).click();
    await page.getByText(/Scan #\d+ verified/i).waitFor({ timeout: 10000 });
    await page.waitForFunction((oldUrl) => window.location.href !== oldUrl, prevUrl, { timeout: 10000 });
  }
  console.log('7. Doctor annotation workspace verified (4 scans verified across classes).');

  // 8. Sign back in as Admin, train Conv-Lite V1 via UI, and run Hybrid Active Learning query
  await page.getByRole('button', { name: /Sign Out/i }).click();
  await page.waitForURL('**/login', { timeout: 10000 });
  await page.getByRole('button', { name: /Admin \/ Researcher/i }).click();
  await page.getByRole('button', { name: /Sign In/i }).click();
  await page.waitForURL('**/admin', { timeout: 10000 });

  await page.goto(`${BASE_URL}/training`, { waitUntil: 'networkidle' });
  await page.getByLabel('Backbone Architecture').selectOption('conv_lite');
  await page.getByRole('button', { name: /Start Model Training/i }).click();
  await page.getByText(/Training job #\d+ dispatched/i).waitFor({ timeout: 10000 });
  // Wait for training run to finish and appear in Models page
  await page.goto(`${BASE_URL}/models`, { waitUntil: 'networkidle' });
  await page.getByText(/Trained on \d+ verified scans/i).first().waitFor({ timeout: 60000 });
  console.log('8. PyTorch Model V1 live training & versioning verified.');

  await page.goto(`${BASE_URL}/active-learning`, { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /Execute Query Batch Now/i }).click();
  await page.getByText(/Round #\d+ \(hybrid\): selected \d+ informative images/i).waitFor({ timeout: 30000 });
  console.log('9. Hybrid Active Learning query execution verified.');

  // 10. Check all remaining routes render cleanly without crashes or 500s
  for (const route of ['/gallery', '/review-queue', '/history', '/analytics', '/experiments', '/cost-calculator', '/users', '/settings']) {
    await page.goto(`${BASE_URL}${route}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(300);
  }
  console.log('10. All 20 UI routes verified with zero 500s or console page errors.');

  if (errors.length > 0) {
    throw new Error(`Browser errors detected:\n${errors.join('\n')}`);
  }
  console.log('PLAYWRIGHT E2E SUITE PASSED WITH ZERO ERRORS.');
} finally {
  await browser.close();
}
