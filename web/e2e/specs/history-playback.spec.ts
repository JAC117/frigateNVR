/**
 * Where History starts the video of a seek -- HIGH tier.
 *
 * A video segment can only be shown once all of it is loaded, and only the
 * first segments of a playlist are short. So a seek starts a new playlist right
 * at its target, unless the target is already loaded.
 *
 * The vod mock serves no media, so what the video element has loaded is faked.
 */

import { test, expect, type FrigateApp } from "../fixtures/frigate-test";

// a while into a full hour, and not a multiple of 10
const HOUR = Math.floor(Date.now() / 3_600_000 - 1) * 3600;
const PLAYBACK_TIME = HOUR + 1507;

/** Open History, returning the start time of every playlist it requests. */
async function openHistory(frigateApp: FrigateApp) {
  const { page } = frigateApp;
  const starts: { start: number; path: string }[] = [];

  await page.addInitScript(() => {
    const loaded = { end: 0 };
    (window as unknown as { loaded: { end: number } }).loaded = loaded;
    Object.defineProperty(HTMLMediaElement.prototype, "buffered", {
      get: () => ({
        length: loaded.end > 0 ? 1 : 0,
        start: () => 0,
        end: () => loaded.end,
      }),
    });
  });

  await frigateApp.installDefaults({
    config: {
      cameras: {
        front_door: { record: { enabled: true, sub: { enabled: true } } },
      },
    },
  });
  await page.route("**/api/*/recordings**", (route) =>
    route.fulfill({ json: [] }),
  );
  await page.route("**/api/recordings/unavailable**", (route) =>
    route.fulfill({ json: [] }),
  );
  await page.route("**/api/*/recordings/coverage**", (route) => {
    const params = new URL(route.request().url()).searchParams;
    const start_time = Number(params.get("after"));
    const end_time = Number(params.get("before"));
    const timeline = [
      { start_time, end_time, duration: (end_time - start_time) * 1000 },
    ];
    const summary = { video_codec: "h264", has_audio: false, bitrate: 1000 };

    return route.fulfill({
      json: {
        spans: [{ start_time, end_time, streams: ["main", "sub"] }],
        codecs_compatible: true,
        streams: { main: summary, sub: summary },
        timelines: { auto: timeline, main: timeline, sub: timeline },
      },
    });
  });
  page.on("request", (request) => {
    const match = request.url().match(/\/vod\/(.*)\/start\/([\d.]+)\/end/);

    if (match) {
      starts.push({ path: match[1], start: Number(match[2]) });
    }
  });

  await frigateApp.goto(`/review?timestamp=front_door_${PLAYBACK_TIME}`);
  await expect
    .poll(() => starts.length, { timeout: 15_000 })
    .toBeGreaterThan(0);

  return starts;
}

/** Click a time on the timeline that is some seconds after another. */
async function clickTimeline(frigateApp: FrigateApp, minOffset: number) {
  const segments = frigateApp.page.locator(".segment[data-segment-id]");
  const ids = await segments.evaluateAll((elements) =>
    elements.map((element) => Number(element.getAttribute("data-segment-id"))),
  );
  const time = Math.min(...ids.filter((id) => id >= PLAYBACK_TIME + minOffset));

  await frigateApp.page
    .locator(`.segment[data-segment-id="${time}"]`)
    .evaluate((element: HTMLElement) => element.click());
  return time;
}

function setLoaded(frigateApp: FrigateApp, seconds: number) {
  return frigateApp.page.evaluate((end) => {
    (window as unknown as { loaded: { end: number } }).loaded.end = end;
  }, seconds);
}

const videoTime = (frigateApp: FrigateApp) =>
  frigateApp.page
    .locator("video")
    .evaluate((v: HTMLVideoElement) => v.currentTime);

test.describe("History playback start @high @mobile", () => {
  test("starts at the requested second", async ({ frigateApp }) => {
    const starts = await openHistory(frigateApp);

    expect(new Set(starts.map(({ start }) => start))).toEqual(
      new Set([PLAYBACK_TIME]),
    );
  });

  test("a seek past what is loaded starts there", async ({ frigateApp }) => {
    test.skip(frigateApp.isMobile, "the timeline is the same on mobile");
    const starts = await openHistory(frigateApp);
    await setLoaded(frigateApp, 20);
    const time = await clickTimeline(frigateApp, 60);

    await expect.poll(() => starts.at(-1)?.start).toBe(time);
  });

  test("a seek to loaded video doesn't load it again", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "the timeline is the same on mobile");
    const starts = await openHistory(frigateApp);
    await setLoaded(frigateApp, 300);
    const time = await clickTimeline(frigateApp, 60);

    await expect
      .poll(() => videoTime(frigateApp))
      .toBeCloseTo(time - PLAYBACK_TIME, 1);

    // the source still starts at the first target, but another quality has
    // nothing loaded, so it has to start at the last one
    await frigateApp.page.getByRole("button", { name: /quality/i }).click();
    await frigateApp.page
      .getByRole("menuitemradio", { name: /original/i })
      .click();

    // had the seek loaded it again, that would be listed before this
    await expect
      .poll(() => starts.find(({ start }) => start !== PLAYBACK_TIME))
      .toEqual({ path: "front_door/main", start: time });
  });
});
