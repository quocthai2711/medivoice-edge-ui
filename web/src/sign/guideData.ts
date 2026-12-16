// The sign guide's data for the Tập kí practice panel, read from the guide page itself so the
// app and the page never disagree: web/public/huong-dan-ki-hieu.html (scripts/sign/basic/make_guide.py)
// holds the simple sets inline (`const DATA = {...};`), the only sets the app uses since 16/12/2026.

import type { GuideSign } from "./guideDraw.js";

/** The illustrated guide of every sign the app reads (web/public; #vsl, #asl). */
export const GUIDE_URL = "/huong-dan-ki-hieu.html";

export interface GuidePack {
  signs: GuideSign[];
}

export interface GuideData {
  packs: Record<string, GuidePack>;
  cats: { id: string; vi: string; en: string }[];
}

/** The DATA object of the guide page's HTML (make_guide.py writes it as one JSON line with
 *  "</" escaped, so the first "</script>" after it ends it). */
export function guideDataFromPage(html: string): GuideData {
  const mark = "const DATA = ";
  const a = html.indexOf(mark);
  const b = a < 0 ? -1 : html.indexOf("</script>", a);
  if (a < 0 || b < 0) throw new Error("không thấy dữ liệu trong trang hướng dẫn");
  const data = JSON.parse(html.slice(a + mark.length, b).trim().replace(/;$/, "")) as GuideData | null;
  if (!data?.packs) throw new Error("trang hướng dẫn chưa có dữ liệu");
  return data;
}

let page: Promise<GuideData> | null = null;

function readPage(): Promise<GuideData> {
  page ??= fetch(GUIDE_URL, { cache: "no-cache" })
    .then(async (r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return guideDataFromPage(await r.text());
    })
    .catch((e: unknown) => {
      page = null;
      throw e;
    });
  return page;
}

/** The simple set of one sign language ("vsl", "asl") as the guide shows it. */
export async function loadGuidePack(lang: string): Promise<GuidePack> {
  const p = (await readPage()).packs[lang];
  if (!p) throw new Error("trang hướng dẫn chưa có bộ này");
  return p;
}
