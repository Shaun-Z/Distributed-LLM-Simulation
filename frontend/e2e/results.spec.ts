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
