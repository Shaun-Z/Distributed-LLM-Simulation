import { expect, test } from "@playwright/test";

// Needs a server on the example study: see example-study/generate.py.
test("read an answer, follow a point to its run and change a limit", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  test.skip(
    (await page.getByText("Example data, not research results.").count()) ===
      0 &&
      !(await page
        .getByText("Example data, not research results.")
        .waitFor({ timeout: 5000 })
        .then(
          () => true,
          () => false,
        )),
    "The server does not show the example study.",
  );
  await expect(page.getByText(/^Example answer: no\./)).toBeVisible();
  await expect(
    page.getByText("Simulated on synthetic hardware."),
  ).toBeVisible();
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBeTruthy();
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(
    page.getByText(/cannot tell: too few runs/).first(),
  ).toBeVisible();
  const cell = page.getByRole("button", { name: /^10 µs, 1 Gbit\/s/ });
  await expect(cell).toHaveAccessibleName(/Meets Example limit A/);
  await page.getByLabel("Example limit A TPOT limit").fill("0.00005");
  await expect(cell).toHaveAccessibleName(/Meets Example limit B/);
  await page.getByRole("button", { name: "Restore original limits" }).click();
  await cell.click();
  await expect(page.getByText(/--only studies\/example-map/)).toBeVisible();
  await page.getByRole("link", { name: "Open run" }).click();
  await expect(
    page.getByRole("heading", { name: "Pipeline over 2 hosts" }),
  ).toBeVisible();
  // The run repeats the limits of its study and says where its time went.
  await expect(page.getByText("Meets", { exact: true }).first()).toBeVisible();
  await expect(
    page.getByText("Where does the time of one token go?"),
  ).toBeVisible();
  await page.goto("/runs");
  const group = page.getByRole("button", { name: /^Example: latency sweep/ });
  await expect(group).toHaveAttribute("aria-expanded", "false");
  await group.click();
  await expect(
    page.getByText("One-way latency 50 µs, seed 0").first(),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

// Only a browser draws a chart: an option that ECharts cannot draw passes the unit tests.
test("draw the marks of a breakdown", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/api/studies/example-latency", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const study = body.study;
    study.metrics.push({
      key: "slow",
      label: "Slower time",
      unit: "s",
      definition: "Twice the simulated time.",
    });
    study.charts.find((c: { id: string }) => c.id === "parts").mark = "slow";
    for (const { metrics } of study.points)
      if (metrics.tpot_s?.p50 != null)
        metrics.slow = { n: 0, p50: 2 * metrics.tpot_s.p50 };
    await route.fulfill({ response, json: body });
  });
  const found = await page.request.get("/api/studies/example-latency");
  test.skip(!found.ok(), "The server does not show the example study.");
  const figure = page.locator("#figure-example-latency-parts");
  // A tick is a stroke in the color of the text, upright and taller than any letter.
  const ticks = () =>
    figure
      .locator("canvas")
      .first()
      .evaluate((element) => {
        const canvas = element as HTMLCanvasElement;
        const { width, height } = canvas;
        const { data } = canvas
          .getContext("2d")!
          .getImageData(0, 0, width, height);
        const tall = 15 * window.devicePixelRatio;
        const rows = new Set<number>();
        for (let x = 0; x < width; x++)
          for (let y = 0, run = 0; y < height; y++) {
            const at = 4 * (y * width + x);
            const light =
              data[at + 3] > 200 &&
              Math.min(data[at], data[at + 1], data[at + 2]) > 180;
            run = light ? run + 1 : 0;
            if (run === tall) rows.add(y);
          }
        return rows.size;
      });
  await page.goto("/");
  await figure.locator("canvas").first().scrollIntoViewIfNeeded();
  await expect.poll(ticks).toBeGreaterThan(0);
  await expect(
    figure.getByText("Slower time: value in brackets"),
  ).toBeVisible();
  await expect(
    figure.getByText("Twice the simulated time.").first(),
  ).toBeVisible();
  await figure.getByRole("button", { name: "Share" }).click();
  await expect(figure.getByText("Slower time: value in brackets")).toHaveCount(
    0,
  );
  await expect.poll(ticks).toBe(0);
  expect(errors).toEqual([]);
});

test("draw a boundary between two metrics and open a setting", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const found = await page.request.get("/api/studies/example-tradeoff");
  test.skip(!found.ok(), "The server does not show the example study.");
  expect((await found.json()).warnings).toEqual([]);
  const figure = page.locator("#figure-example-tradeoff-total");
  const row = figure.getByRole("row", { name: /^30 ms/ }).first();
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/#Q6");
    await expect(row).toContainText("24 batches of 4 requests");
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  const canvas = figure.locator("canvas").first();
  await canvas.evaluate((e) => e.scrollIntoView({ block: "center" }));
  // Along the top of the plot, where the settings with the highest total speed are.
  const panel = figure.getByRole("region", { name: "Selected point" });
  const box = (await canvas.boundingBox())!;
  for (let y = 64; y < 120 && !(await panel.count()); y += 8)
    for (let x = 0.4; x < 0.8 && !(await panel.count()); x += 0.008)
      await page.mouse.click(box.x + x * box.width, box.y + y);
  await expect(panel).toContainText(/batch|request/);
  await figure.getByRole("button", { name: "With slower devices" }).click();
  await expect(row).toContainText("as simulated:");
  expect(errors).toEqual([]);
});
