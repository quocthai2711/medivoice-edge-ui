// UI language (Cài đặt › Ngôn ngữ giao diện): Tiếng Việt, English, 中文, 한국어.
//
// The screens are written in Vietnamese. Instead of rewriting every component, a small DOM
// translator swaps the Vietnamese UI text for the chosen language from one dictionary
// (i18n-dict.ts): text nodes and the title / aria-label / placeholder attributes. It only
// changes a node's text, never replaces nodes, so React keeps owning the DOM; when React writes
// new Vietnamese text the observer translates it again before the browser paints.
//
// Never translated: anything inside an element with its own lang attribute (spoken sentences,
// translations, subtitles) or translate="no" (the visit summary, language names in the picker).
// Strings not in the dictionary stay Vietnamese; zh / ko fall back to English first.

import { useSyncExternalStore } from "react";
import { DICT, NAMES, PATTERNS, type Lang } from "./i18n-dict";

export type UiLang = "vi" | Lang;
export const UI_LANGS: { id: UiLang; label: string }[] = [
  { id: "vi", label: "Tiếng Việt" },
  { id: "en", label: "English" },
  { id: "zh", label: "中文" },
  { id: "ko", label: "한국어" },
];

const KEY = "mv.uiLang";
let current: UiLang = readSaved();
const subs = new Set<() => void>();

function readSaved(): UiLang {
  try {
    const v = localStorage.getItem(KEY);
    if (v && UI_LANGS.some((l) => l.id === v)) return v as UiLang;
  } catch {
    /* private window */
  }
  return "vi";
}

export function getUiLang(): UiLang {
  return current;
}

export function setUiLang(lang: UiLang): void {
  if (lang === current) return;
  current = lang;
  try {
    localStorage.setItem(KEY, lang);
  } catch {
    /* keep in memory */
  }
  document.documentElement.lang = lang;
  retranslateAll();
  subs.forEach((f) => f());
}

export function useUiLang(): UiLang {
  return useSyncExternalStore(
    (f) => {
      subs.add(f);
      return () => subs.delete(f);
    },
    getUiLang,
  );
}

/** Translation of one Vietnamese UI string, or undefined when the dictionary has none. */
export function translate(vi: string, lang: UiLang = current): string | undefined {
  if (lang === "vi") return undefined;
  const key = vi.replace(/\s+/g, " ").trim();
  if (!key) return undefined;
  const hit = DICT[lang][key] ?? (lang !== "en" ? DICT.en[key] : undefined);
  if (hit !== undefined) return hit;
  for (const [re, make] of PATTERNS) {
    const m = key.match(re);
    if (m) return make(m, lang, (name: string) => NAMES[name]?.[lang] ?? name);
  }
  return undefined;
}

/** For code that builds a string itself: the translation, or the Vietnamese text. */
export function t(vi: string): string {
  return translate(vi) ?? vi;
}

// ------------------------------------------------------------------ DOM translator
const ATTRS = ["title", "aria-label", "placeholder"] as const;
const textSrc = new WeakMap<Text, { src: string; out: string }>();
const attrSrc = new WeakMap<Element, Map<string, { src: string; out: string }>>();
let observer: MutationObserver | null = null;

function skip(el: Element | null): boolean {
  if (!el) return true;
  return !!el.closest('[lang]:not(html), [translate="no"], script, style, textarea, code, pre');
}

function withSpaces(src: string, out: string): string {
  const lead = src.match(/^\s*/)?.[0] ?? "";
  const tail = src.match(/\s*$/)?.[0] ?? "";
  return lead + out + tail;
}

function doText(node: Text): void {
  const cur = node.nodeValue ?? "";
  const rec = textSrc.get(node);
  if (rec && cur === rec.out) return;          // our own write, or unchanged
  const src = cur;                              // new text from React
  if (!/[^\s\d.,:;·•\-–—/()%]/.test(src) || skip(node.parentElement)) {
    textSrc.set(node, { src, out: src });
    return;
  }
  const tr = translate(src);
  const out = tr === undefined ? src : withSpaces(src, tr);
  textSrc.set(node, { src, out });
  if (out !== cur) node.nodeValue = out;
}

function doAttrs(el: Element): void {
  // A text box's own placeholder / title is UI; only what is typed in it is content, so a lang
  // attribute on the box itself (the typing language) does not exclude it.
  const from = el.matches("input, textarea") ? el.parentElement : el;
  if (!from || from.closest('[lang]:not(html), [translate="no"], script, style')) return;
  for (const a of ATTRS) {
    const cur = el.getAttribute(a);
    if (cur === null) continue;
    let map = attrSrc.get(el);
    const rec = map?.get(a);
    if (rec && cur === rec.out) continue;
    const tr = translate(cur);
    const out = tr ?? cur;
    if (!map) attrSrc.set(el, (map = new Map()));
    map.set(a, { src: cur, out });
    if (out !== cur) el.setAttribute(a, out);
  }
}

function walk(root: Node): void {
  if (root.nodeType === Node.TEXT_NODE) {
    doText(root as Text);
    return;
  }
  if (root.nodeType !== Node.ELEMENT_NODE) return;
  const el = root as Element;
  doAttrs(el);
  const tw = document.createTreeWalker(el, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  let n = tw.nextNode();
  while (n) {
    if (n.nodeType === Node.TEXT_NODE) doText(n as Text);
    else doAttrs(n as Element);
    n = tw.nextNode();
  }
}

/** Re-render every remembered string in the current language (after a language switch). */
function retranslateAll(): void {
  const tw = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  let n = tw.nextNode();
  while (n) {
    if (n.nodeType === Node.TEXT_NODE) {
      const t = n as Text;
      const rec = textSrc.get(t);
      if (rec) {
        const tr = skip(t.parentElement) ? undefined : translate(rec.src);
        const out = tr === undefined ? rec.src : withSpaces(rec.src, tr);
        textSrc.set(t, { src: rec.src, out });
        if (t.nodeValue !== out) t.nodeValue = out;
      } else doText(t);
    } else {
      const el = n as Element;
      const map = attrSrc.get(el);
      if (map) {
        for (const [a, rec] of map) {
          const out = translate(rec.src) ?? rec.src;
          map.set(a, { src: rec.src, out });
          if (el.getAttribute(a) !== out) el.setAttribute(a, out);
        }
      } else doAttrs(el);
    }
    n = tw.nextNode();
  }
}

/** Start once at boot (main.tsx). Cheap when the language is Vietnamese. */
export function startUiTranslator(): void {
  if (observer || typeof MutationObserver === "undefined") return;
  document.documentElement.lang = current;
  observer = new MutationObserver((records) => {
    if (current === "vi" && !textSrcUsed) return;
    for (const r of records) {
      if (r.type === "characterData") doText(r.target as Text);
      else if (r.type === "attributes") doAttrs(r.target as Element);
      else r.addedNodes.forEach(walk);
    }
  });
  observer.observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: [...ATTRS],
  });
  if (current !== "vi") walk(document.body);
  subs.add(() => {
    textSrcUsed = true;
  });
}

// Once a non-Vietnamese language was chosen in this tab, keep watching even after switching
// back to Vietnamese, so remembered nodes return to their source text.
let textSrcUsed = current !== "vi";
