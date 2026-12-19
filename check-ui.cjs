// Run with Playwright and Chrome installed. No network resources beyond localhost.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1360, height: 880 },
    });
    const errors = [];
    page.on("pageerror", (err) => errors.push(err.message));
    await page.goto("http://127.0.0.1:18765");
    await page.waitForSelector(".port");
    assert.equal(await page.locator(".port").count(), 16);
    await page.screenshot({ path: "runs/desktop.png", fullPage: true });
    await page.getByText("日本語", { exact: true }).click();
    assert.match(await page.locator("#text").inputValue(), /明日/);
    if (!process.argv.includes("--offline")) {
      await page.click("[data-tab=transfer]");
      await page.waitForSelector(".dist");
      assert.equal(await page.locator(".dist").count(), 4);
      await page.selectOption("#trainingLocale", "ja-JP");
      await page.click("#after");
      await page.screenshot({ path: "runs/transfer.png", fullPage: true });
      await page.click("#try");
      await page.getByText("日本語", { exact: true }).click();
      await page.check("#compare");
      await page.click("#go");
      await page.waitForSelector(".port.on", { timeout: 180000 });
      await page.waitForSelector("#go:enabled", { timeout: 360000 });
      console.log(await page.locator("#compareRows").innerText());
      assert.equal(await page.locator("#answer").innerText(), "Alarm");
      assert.equal(await page.locator("#compareRows tr").count(), 5);
      assert.doesNotMatch(
        await page.locator("#compareRows").innerText(),
        /Invalid output|HTTP|No response/,
      );
      await page.screenshot({ path: "runs/live.png", fullPage: true });
      await page.click("[data-tab=results]");
      await page.waitForSelector("#cases tr");
      await page.selectOption("#filter", "losses");
      console.log("Losses", await page.locator("#count").textContent());
      await page.screenshot({ path: "runs/evaluation.png", fullPage: true });
      await page.selectOption("#filter", "all");
      await page.click("#next");
      await page.locator("#cases button").first().click();
      assert.equal(await page.locator("#studio").isVisible(), true);
    }
    for (const width of [1024, 965, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 1440 });
      if (width === 390)
        await page.screenshot({ path: "runs/mobile.png", fullPage: true });
      const overflow = await page.evaluate(() =>
        Array.from(document.querySelectorAll(".port,body,.receiver,.controls"))
          .filter((el) => el.scrollWidth > el.clientWidth + 1)
          .map(
            (el) =>
              el.className + ":" + el.scrollWidth + " > " + el.clientWidth,
          ),
      );
      assert.deepEqual(overflow, [], String(width));
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
