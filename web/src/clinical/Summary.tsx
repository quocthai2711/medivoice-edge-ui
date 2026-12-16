// Visit Summary Sheet: single-language printout matching the active UI language
// (Tiếng Việt / English / 中文 / 한국어), with no duplicate header bar title.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AlertTriangle, FileText, Pencil, Printer, QrCode, Siren, X } from "lucide-react";
import { ApiError, get, post, type Turn } from "../api";
import { useUiLang, type UiLang } from "../i18n";
import { Dots, toast } from "../ui";
import { scrollToTurn, type SummaryRequest } from "./bus";

type Lang = string;
type ByLang = Record<Lang, string>;

interface FieldRow {
  key: string;
  label: string;
  values: ByLang;
}

export interface SumItem {
  id: string;
  section: string;
  turn: number;
  no: number;
  time: string;
  spoken_lang: Lang;
  kind: "ok" | "advisory";
  check: string[];
  emergency: string;
  tag: string;
  level?: string;
  summary: ByLang | null;
  text: ByLang;
  notes: string[];
  include: boolean;
  fields?: FieldRow[];
  drug?: { id: string; names: ByLang; generic: string };
  vital?: { kind: string; value: unknown };
  edited?: boolean;
}

interface QrPart {
  index: number;
  total: number;
  text: string;
  bytes: number;
  version: number;
  modules: number;
  ecc: string;
  svg: string;
}

interface QrResult {
  parts: QrPart[];
  omitted_note: string;
  total_bytes: number;
  max_bytes: number;
  library: string;
}

interface Summary {
  title: ByLang;
  notice: ByLang;
  pair: string;
  langs: Lang[];
  date: string;
  created: string;
  time_from: string;
  time_to: string;
  turn_count: number;
  used_turns: number;
  sections: { id: string; title: ByLang; items: SumItem[] }[];
  excluded: { turn: number; no: number; time: string; source_text: string; spoken_lang: Lang }[];
  method: string;
  other_pair_turns: number;
  fake: boolean;
  qr: QrResult;
}

type Paper = "A4" | "A5";
const PAPER_KEY = "mv.summaryPaper";

interface SumCopy {
  title: string;
  notice: string;
  fakeBanner: string;
  date: string;
  time: string;
  pair: string;
  patient: string;
  patientField: string;
  patientPlaceholder: string;
  paperSize: string;
  willPrint: string;
  unselected: (n: number) => string;
  printPdf: string;
  close: string;
  closeAria: string;
  edit: string;
  done: string;
  restore: string;
  loading: string;
  errorTitle: string;
  errorFallback: string;
  scopeConv: string;
  scopeSession: string;
  usedTurns: (used: number, total: number) => string;
  noItems: string;
  qrScan: string;
  qrPart: (idx: number, total: number) => string;
  qrReady: (count: number, bytes: string) => string;
  qrEmpty: string;
  qrUpdating: string;
  staffConfirm: string;
  brandLine: (created: string) => string;
  emergency: string;
  advisory: string;
  edited: string;
  excludedTitle: string;
  excludedLine: (no: string, time: string) => string;
  otherPair: (n: number) => string;
  turnLabel: (no: string) => string;
  turnTitle: string;
  turnMissing: (no: number) => string;
  checkExclude: string;
  checkInclude: string;
  checkSr: string;
  safetyGate: string;
  previewAria: string;
  exportAria: string;
  sections: Record<string, string>;
  fields: Record<string, string>;
  tags: Record<string, string>;
  langs: Record<string, string>;
}

const COPY: Record<UiLang, SumCopy> = {
  vi: {
    title: "Phiếu tóm tắt buổi khám",
    notice: "Bản dịch máy — cần nhân viên y tế xác nhận",
    fakeBanner: "GIẢ LẬP · dữ liệu mẫu, không phải buổi khám thật",
    date: "Ngày",
    time: "Giờ",
    pair: "Ngôn ngữ",
    patient: "Người bệnh",
    patientField: "Người bệnh",
    patientPlaceholder: "Họ tên (không bắt buộc)",
    paperSize: "Khổ giấy",
    willPrint: "mục sẽ in",
    unselected: (n) => `· ${n} đã bỏ chọn`,
    printPdf: "In / Lưu PDF",
    close: "Đóng",
    closeAria: "Đóng phiếu tóm tắt",
    edit: "Sửa",
    done: "Xong",
    restore: "Quay lại phiếu tóm tắt",
    loading: "Đang tóm tắt phiên…",
    errorTitle: "Chưa tạo được phiếu",
    errorFallback: "Không đọc được phiên.",
    scopeConv: "Hội thoại vừa kết thúc",
    scopeSession: "Toàn bộ phiên",
    usedTurns: (u, t) => `${u}/${t} câu`,
    noItems: "Chưa có thông tin.",
    qrScan: "Quét bằng camera điện thoại",
    qrPart: (i, t) => `Mã ${i}/${t}`,
    qrReady: (c, b) => `${c} mã QR ngoại tuyến (${b})`,
    qrEmpty: "Chưa có mục để tạo mã QR.",
    qrUpdating: "Đang cập nhật…",
    staffConfirm: "Nhân viên y tế xác nhận",
    brandLine: (c) => `MediVoice Edge · ngoại tuyến · ${c}`,
    emergency: "Cấp cứu",
    advisory: "Cần đối chiếu",
    edited: "Đã sửa",
    excludedTitle: "Không đưa vào phiếu",
    excludedLine: (no, tm) => `Câu ${no} · ${tm}: bị cổng an toàn chặn.`,
    otherPair: (n) => `${n} câu thuộc cặp ngôn ngữ khác không hiển thị.`,
    turnLabel: (no) => `Câu ${no}`,
    turnTitle: "Xem câu này trong phiên",
    turnMissing: (no) => `Câu ${no} không còn trên màn hình.`,
    checkExclude: "Bỏ chọn",
    checkInclude: "Chọn lại",
    checkSr: "Đưa mục này vào phiếu",
    safetyGate: "Cổng an toàn",
    previewAria: "Bản xem trước phiếu in",
    exportAria: "Xuất phiếu",
    sections: {
      symptoms: "Triệu chứng / lý do khám",
      drugs: "Thuốc & liều dùng",
      vitals: "Chỉ số đo được",
      advice: "Dặn dò / cảnh báo",
      followup: "Lịch tái khám",
    },
    fields: {
      strength: "Hàm lượng",
      dose: "Liều mỗi lần",
      freq: "Số lần",
      timing: "Thời điểm",
      route: "Đường dùng",
      duration: "Thời gian dùng",
      max: "Tối đa",
    },
    tags: {
      "Dị ứng": "Dị ứng",
      "Không dùng": "Không dùng",
      "Ngừng dùng": "Ngừng dùng",
      "Cảnh báo": "Cảnh báo",
      "Dặn dò": "Dặn dò",
      "Lưu ý": "Lưu ý",
    },
    langs: { vi: "Tiếng Việt", en: "Tiếng Anh", zh: "Tiếng Trung", ko: "Tiếng Hàn" },
  },
  en: {
    title: "Visit summary",
    notice: "Machine translation — to be confirmed by a health worker",
    fakeBanner: "DEMO · sample data, not a real consultation",
    date: "Date",
    time: "Time",
    pair: "Language",
    patient: "Patient",
    patientField: "Patient",
    patientPlaceholder: "Name (optional)",
    paperSize: "Paper size",
    willPrint: "items to print",
    unselected: (n) => `· ${n} deselected`,
    printPdf: "Print / Save PDF",
    close: "Close",
    closeAria: "Close visit summary",
    edit: "Edit",
    done: "Done",
    restore: "Back to visit summary",
    loading: "Building summary…",
    errorTitle: "Could not create summary",
    errorFallback: "Could not load session.",
    scopeConv: "Latest conversation",
    scopeSession: "Full session",
    usedTurns: (u, t) => `${u}/${t} turns`,
    noItems: "No items recorded.",
    qrScan: "Scan with phone camera",
    qrPart: (i, t) => `Code ${i}/${t}`,
    qrReady: (c, b) => `${c} offline QR ${c > 1 ? "codes" : "code"} (${b})`,
    qrEmpty: "Select items to generate QR.",
    qrUpdating: "Updating…",
    staffConfirm: "Health worker confirmation",
    brandLine: (c) => `MediVoice Edge · offline · ${c}`,
    emergency: "Emergency",
    advisory: "Needs review",
    edited: "Edited",
    excludedTitle: "Excluded from summary",
    excludedLine: (no, tm) => `Turn ${no} · ${tm}: blocked by safety gate.`,
    otherPair: (n) => `${n} turns in another language pair are not shown.`,
    turnLabel: (no) => `Turn ${no}`,
    turnTitle: "Jump to this turn",
    turnMissing: (no) => `Turn ${no} is no longer on screen.`,
    checkExclude: "Exclude",
    checkInclude: "Include",
    checkSr: "Include item in summary",
    safetyGate: "Safety gate",
    previewAria: "Print preview",
    exportAria: "Export summary",
    sections: {
      symptoms: "Symptoms / reason for visit",
      drugs: "Medicines & doses",
      vitals: "Measurements",
      advice: "Advice / warnings",
      followup: "Follow-up",
    },
    fields: {
      strength: "Strength",
      dose: "Dose",
      freq: "Frequency",
      timing: "Timing",
      route: "Route",
      duration: "Duration",
      max: "Maximum",
    },
    tags: {
      "Dị ứng": "Allergy",
      "Không dùng": "Do not use",
      "Ngừng dùng": "Stop taking",
      "Cảnh báo": "Warning",
      "Dặn dò": "Advice",
      "Lưu ý": "Note",
    },
    langs: { vi: "Vietnamese", en: "English", zh: "Chinese", ko: "Korean" },
  },
  zh: {
    title: "就诊摘要",
    notice: "机器翻译 — 需由医护人员确认",
    fakeBanner: "模拟数据 · 非真实诊疗记录",
    date: "日期",
    time: "时间",
    pair: "语言",
    patient: "患者",
    patientField: "患者",
    patientPlaceholder: "姓名（选填）",
    paperSize: "纸张尺寸",
    willPrint: "项将打印",
    unselected: (n) => `· 已取消 ${n} 项`,
    printPdf: "打印 / 保存 PDF",
    close: "关闭",
    closeAria: "关闭就诊摘要",
    edit: "编辑",
    done: "完成",
    restore: "返回就诊摘要",
    loading: "正在生成摘要…",
    errorTitle: "无法生成摘要",
    errorFallback: "无法读取会话。",
    scopeConv: "刚结束的对话",
    scopeSession: "整个会话",
    usedTurns: (u, t) => `${u}/${t} 句`,
    noItems: "暂无记录。",
    qrScan: "使用手机相机扫描",
    qrPart: (i, t) => `二维码 ${i}/${t}`,
    qrReady: (c, b) => `${c} 个离线二维码（${b}）`,
    qrEmpty: "勾选条目以生成二维码。",
    qrUpdating: "更新中…",
    staffConfirm: "医护人员确认",
    brandLine: (c) => `MediVoice Edge · 离线 · ${c}`,
    emergency: "紧急",
    advisory: "需核对",
    edited: "已编辑",
    excludedTitle: "未列入摘要",
    excludedLine: (no, tm) => `第 ${no} 句 · ${tm}：已被安全门拦截。`,
    otherPair: (n) => `另有 ${n} 句属其他语言对未显示。`,
    turnLabel: (no) => `第 ${no} 句`,
    turnTitle: "查看该句",
    turnMissing: (no) => `第 ${no} 句已不在屏幕上。`,
    checkExclude: "取消勾选",
    checkInclude: "重新勾选",
    checkSr: "将此项列入摘要",
    safetyGate: "安全门",
    previewAria: "打印预览",
    exportAria: "导出摘要",
    sections: {
      symptoms: "症状 / 就诊原因",
      drugs: "药物和剂量",
      vitals: "测量值",
      advice: "医嘱 / 警告",
      followup: "复诊安排",
    },
    fields: {
      strength: "规格",
      dose: "每次剂量",
      freq: "频次",
      timing: "服药时间",
      route: "给药途径",
      duration: "疗程",
      max: "最大量",
    },
    tags: {
      "Dị ứng": "过敏",
      "Không dùng": "不要使用",
      "Ngừng dùng": "停用",
      "Cảnh báo": "警告",
      "Dặn dò": "医嘱",
      "Lưu ý": "注意",
    },
    langs: { vi: "越南语", en: "英语", zh: "中文", ko: "韩语" },
  },
  ko: {
    title: "진료 요약",
    notice: "기계 번역 — 의료진 확인 필요",
    fakeBanner: "모의 데이터 · 실제 진료 기록 아님",
    date: "날짜",
    time: "시간",
    pair: "언어",
    patient: "환자",
    patientField: "환자",
    patientPlaceholder: "성명 (선택)",
    paperSize: "용지 크기",
    willPrint: "개 항목 인쇄",
    unselected: (n) => `· ${n}개 제외됨`,
    printPdf: "인쇄 / PDF 저장",
    close: "닫기",
    closeAria: "진료 요약 닫기",
    edit: "수정",
    done: "완료",
    restore: "진료 요약으로 돌아가기",
    loading: "요약 생성 중…",
    errorTitle: "요약을 만들 수 없음",
    errorFallback: "세션을 불러올 수 없습니다.",
    scopeConv: "최근 대화",
    scopeSession: "전체 세션",
    usedTurns: (u, t) => `${u}/${t}문장`,
    noItems: "기록된 내용이 없습니다.",
    qrScan: "휴대전화 카메라로 스캔",
    qrPart: (i, t) => `코드 ${i}/${t}`,
    qrReady: (c, b) => `오프라인 QR ${c}개 (${b})`,
    qrEmpty: "항목을 선택하면 QR이 생성됩니다.",
    qrUpdating: "업데이트 중…",
    staffConfirm: "의료진 확인",
    brandLine: (c) => `MediVoice Edge · 오프라인 · ${c}`,
    emergency: "응급",
    advisory: "확인 필요",
    edited: "수정됨",
    excludedTitle: "요약에서 제외됨",
    excludedLine: (no, tm) => `${no}번 문장 · ${tm}: 안전 게이트에서 차단됨.`,
    otherPair: (n) => `다른 언어 쌍의 ${n}개 문장은 표시되지 않습니다.`,
    turnLabel: (no) => `${no}번`,
    turnTitle: "세션에서 보기",
    turnMissing: (no) => `${no}번 문장이 화면에 없습니다.`,
    checkExclude: "제외",
    checkInclude: "포함",
    checkSr: "요약에 포함",
    safetyGate: "안전 게이트",
    previewAria: "인쇄 미리보기",
    exportAria: "요약 내보내기",
    sections: {
      symptoms: "증상 / 방문 이유",
      drugs: "약 및 용량",
      vitals: "측정값",
      advice: "주의사항 / 경고",
      followup: "재진 일정",
    },
    fields: {
      strength: "함량",
      dose: "1회 용량",
      freq: "횟수",
      timing: "복용 시점",
      route: "투여 경로",
      duration: "기간",
      max: "최대량",
    },
    tags: {
      "Dị ứng": "알레르기",
      "Không dùng": "사용 금지",
      "Ngừng dùng": "복용 중단",
      "Cảnh báo": "경고",
      "Dặn dò": "안내",
      "Lưu ý": "참고",
    },
    langs: { vi: "베트남어", en: "영어", zh: "중국어", ko: "한국어" },
  },
};

function cjk(lang: Lang): string {
  return lang === "zh" || lang === "ko" ? "cjk" : "";
}

function setPageSize(paper: Paper): void {
  let el = document.getElementById("mv-page-size") as HTMLStyleElement | null;
  if (!el) {
    el = document.createElement("style");
    el.id = "mv-page-size";
    document.head.appendChild(el);
  }
  el.textContent = `@page { size: ${paper} portrait; margin: ${paper === "A4" ? "13mm 14mm" : "9mm 10mm"}; }`;
}

/** Pick a single language text value matching the active UI language first. */
function pickLang(map: ByLang | undefined, uiLang: UiLang, fallbackLangs: Lang[]): { lang: Lang; text: string } {
  if (!map) return { lang: uiLang, text: "" };
  if (map[uiLang]) return { lang: uiLang, text: map[uiLang] };
  for (const l of fallbackLangs) {
    if (map[l]) return { lang: l, text: map[l] };
  }
  const first = Object.entries(map).find(([, v]) => Boolean(v));
  return first ? { lang: first[0], text: first[1] } : { lang: uiLang, text: "" };
}

/** `request`: what to summarise; a new object opens the sheet again (App's SummaryHost listens
 *  for the "mv-summary" event and passes it here, so this module can be fetched on demand). */
export function SummarySheet({ history, request }: { history: Turn[]; request: SummaryRequest }) {
  const uiLang = useUiLang();
  const copy = COPY[uiLang] ?? COPY.vi;

  const [req, setReq] = useState<SummaryRequest | null>(request);
  const [data, setData] = useState<Summary | null>(null);
  const [items, setItems] = useState<SumItem[]>([]);
  const [qr, setQr] = useState<QrResult | null>(null);
  const [qrBusy, setQrBusy] = useState(false);
  const [patient, setPatient] = useState("");
  const [paper, setPaper] = useState<Paper>(() => {
    try {
      return localStorage.getItem(PAPER_KEY) === "A5" ? "A5" : "A4";
    } catch {
      return "A4";
    }
  });
  const [editing, setEditing] = useState<string | null>(null);
  const [minimized, setMinimized] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const dirty = useRef(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const open = req !== null;

  const load = useCallback(
    async (r: SummaryRequest) => {
      setLoading(true);
      setError("");
      try {
        const q = new URLSearchParams({ after: String(r.after) });
        if (r.upto != null) q.set("upto", String(r.upto));
        const s = await get<Summary>(`/api/summary?${q}`);
        setData(s);
        setItems(s.sections.flatMap((sec) => sec.items.map((it) => ({ ...it }))));
        setQr(s.qr);
        dirty.current = false;
      } catch (e) {
        setError(e instanceof ApiError ? e.message : copy.errorFallback);
      } finally {
        setLoading(false);
      }
    },
    [copy.errorFallback],
  );

  useEffect(() => {
    setReq(request);
    setMinimized(false);
    setEditing(null);
    setPatient("");
    void load(request);
  }, [request, load]);

  const histLen = history.length;
  useEffect(() => {
    if (!open || dirty.current || loading) return;
    const id = window.setTimeout(() => req && void load(req), 600);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [histLen]);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("sheet-open", open && !minimized);
    if (open && !minimized) closeRef.current?.focus({ preventScroll: true });
    return () => root.classList.remove("sheet-open");
  }, [open, minimized]);

  useEffect(() => {
    setPageSize(paper);
    try {
      localStorage.setItem(PAPER_KEY, paper);
    } catch {
      /* not persisted */
    }
  }, [paper]);

  const langs = data?.langs ?? ["vi", "en"];
  const meta = data
    ? { date: data.date, time_from: data.time_from, time_to: data.time_to, langs, patient }
    : null;
  const qrKey = JSON.stringify([items.map((i) => [i.include, i.summary, i.text]), patient]);
  useEffect(() => {
    if (!open || !meta || !dirty.current) return;
    setQrBusy(true);
    const id = window.setTimeout(async () => {
      try {
        setQr(await post<QrResult>("/api/summary/qr", { items, meta }));
      } catch (e) {
        toast(e instanceof Error ? e.message : String(e));
      } finally {
        setQrBusy(false);
      }
    }, 350);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [qrKey]);

  const close = useCallback(() => {
    setReq(null);
    setData(null);
    setItems([]);
    setQr(null);
    setMinimized(false);
  }, []);

  useEffect(() => {
    if (!open || minimized) return;
    const on = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (editing) setEditing(null);
        else close();
      }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [open, minimized, editing, close]);

  const update = (id: string, patch: Partial<SumItem>) => {
    dirty.current = true;
    setItems((xs) => xs.map((x) => (x.id === id ? { ...x, ...patch } : x)));
  };

  const bySection = useMemo(() => {
    const m = new Map<string, SumItem[]>();
    for (const it of items) m.set(it.section, [...(m.get(it.section) ?? []), it]);
    return m;
  }, [items]);

  if (!open) return null;
  if (minimized) {
    return (
      <button className="btn btn-soft sum-restore" onClick={() => setMinimized(false)}>
        <FileText size={18} aria-hidden />
        {copy.restore}
      </button>
    );
  }

  const chosen = items.filter((i) => i.include).length;
  const [l0, l1] = langs;
  const range =
    data && data.time_from ? (data.time_from === data.time_to ? data.time_from : `${data.time_from}–${data.time_to}`) : "";
  const qrBytes = qr ? qr.parts.map((p) => `${p.bytes} B`).join(" + ") : "";

  // Portal to <body>: strictly rendered in the single chosen UI language (`translate="no"` prevents double translation).
  return createPortal(
    <div className="sum-overlay" role="dialog" aria-modal="true" aria-labelledby="sum-title" translate="no">
      <div className="sum-window">
        <header className="sum-bar">
          <div className="sum-bar-text">
            <span className="sum-scope">
              {req?.origin === "conversation" ? copy.scopeConv : copy.scopeSession}
              {data ? ` · ${copy.usedTurns(data.used_turns, data.turn_count)}` : ""}
            </span>
          </div>
          <button ref={closeRef} className="btn btn-ghost btn-sm" onClick={close} aria-label={copy.closeAria} aria-keyshortcuts="Escape">
            <X size={18} aria-hidden /> {copy.close}
          </button>
        </header>

        <div className="sum-body">
          <div className="sum-scroll">
            {loading && !data ? (
              <div className="empty">
                <Dots /> {copy.loading}
              </div>
            ) : error ? (
              <div className="empty">
                <strong>{copy.errorTitle}</strong>
                {error}
              </div>
            ) : data ? (
              <article className={`sum-paper paper-${paper} ${cjk(uiLang)}`} lang={uiLang} aria-label={copy.previewAria}>
                <header className="paper-head">
                  <div>
                    <h1 id="sum-title" className="paper-title">
                      {copy.title}
                    </h1>
                  </div>
                  <dl className="paper-meta num">
                    <div>
                      <dt>{copy.date}</dt>
                      <dd>{data.date}</dd>
                    </div>
                    {range && (
                      <div>
                        <dt>{copy.time}</dt>
                        <dd>{range}</dd>
                      </div>
                    )}
                    <div>
                      <dt>{copy.pair}</dt>
                      <dd>
                        {copy.langs[l0] ?? l0} ⇄ {copy.langs[l1] ?? l1}
                      </dd>
                    </div>
                  </dl>
                </header>

                <p className="paper-notice">
                  <AlertTriangle size={17} aria-hidden />
                  <span>
                    <strong>{copy.notice}</strong>
                  </span>
                </p>
                {data.fake && <p className="paper-fake">{copy.fakeBanner}</p>}

                <p className="paper-patient">
                  <span>{copy.patient}:</span>
                  <span className={patient ? "" : "paper-blank"}>{patient || " "}</span>
                </p>

                {data.sections.map((sec) => {
                  const list = bySection.get(sec.id) ?? [];
                  const visible = list.filter((i) => i.include).length;
                  const secHeading = copy.sections[sec.id] ?? sec.title[uiLang] ?? sec.title[l0] ?? sec.id;
                  return (
                    <section key={sec.id} className={`paper-sec ${visible === 0 ? "is-empty" : ""}`}>
                      <h3>{secHeading}</h3>
                      {list.length === 0 ? (
                        <p className="paper-none">{copy.noItems}</p>
                      ) : (
                        <ul className="sum-list">
                          {list.map((it) => (
                            <SumRow
                              key={it.id}
                              it={it}
                              langs={langs}
                              uiLang={uiLang}
                              copy={copy}
                              editing={editing === it.id}
                              onEdit={() => setEditing(editing === it.id ? null : it.id)}
                              onChange={(patch) => update(it.id, patch)}
                              onJump={() => {
                                setMinimized(true);
                                window.setTimeout(() => {
                                  if (!scrollToTurn(it.turn)) toast(copy.turnMissing(it.no));
                                }, 60);
                              }}
                            />
                          ))}
                        </ul>
                      )}
                    </section>
                  );
                })}

                <footer className="paper-foot">
                  <div className="paper-qr">
                    {(qr?.parts ?? []).map((p) => (
                      <figure key={p.index} className={qrBusy ? "is-stale" : ""}>
                        <div
                          className="qr-img"
                          style={{ ["--mods" as string]: p.modules }}
                          role="img"
                          aria-label={`${copy.qrPart(p.index, p.total)}, ${p.bytes} B`}
                          dangerouslySetInnerHTML={{ __html: p.svg }}
                        />
                        <figcaption>{p.total > 1 ? copy.qrPart(p.index, p.total) : copy.qrScan}</figcaption>
                      </figure>
                    ))}
                  </div>
                  <div className="paper-sign">
                    <p className="paper-signline">
                      <span>{copy.staffConfirm}</span>
                      <span className="paper-blank"> </span>
                    </p>
                    <p className="paper-brand">{copy.brandLine(data.created)}</p>
                  </div>
                </footer>
              </article>
            ) : null}
          </div>

          <aside className="sum-side" aria-label={copy.exportAria}>
            <label className="sum-field">
              <span>{copy.patientField}</span>
              <input
                className="input"
                value={patient}
                maxLength={60}
                onChange={(e) => {
                  dirty.current = true;
                  setPatient(e.target.value);
                }}
                placeholder={copy.patientPlaceholder}
              />
            </label>

            <div className="sum-field">
              <span>{copy.paperSize}</span>
              <div className="segmented segmented-sm" role="group" aria-label={copy.paperSize}>
                {(["A4", "A5"] as Paper[]).map((p) => (
                  <button key={p} aria-pressed={paper === p} onClick={() => setPaper(p)}>
                    {p}
                  </button>
                ))}
              </div>
            </div>

            <div className="sum-counts num">
              <strong>{chosen}</strong> {copy.willPrint}
              {items.length > chosen && <span> {copy.unselected(items.length - chosen)}</span>}
            </div>

            <div className="sum-qrinfo">
              <QrCode size={17} aria-hidden />
              <p>
                {qr && qr.parts.length > 0 ? copy.qrReady(qr.parts.length, qrBytes) : copy.qrEmpty}
                {qrBusy && <span className="muted"> {copy.qrUpdating}</span>}
              </p>
            </div>

            {data && data.excluded.length > 0 && (
              <div className="sum-excluded">
                <strong>{copy.excludedTitle}</strong>
                <ul>
                  {data.excluded.map((x) => (
                    <li key={x.turn}>{copy.excludedLine(String(x.no).padStart(2, "0"), x.time)}</li>
                  ))}
                </ul>
              </div>
            )}
            {data && data.other_pair_turns > 0 && <p className="sum-omitted">{copy.otherPair(data.other_pair_turns)}</p>}

            <button className="btn btn-primary btn-lg sum-print" onClick={() => window.print()} disabled={!data || chosen === 0}>
              <Printer size={19} aria-hidden />
              {copy.printPdf}
            </button>
          </aside>
        </div>
      </div>
    </div>,
    document.body,
  );
}

function SumRow({
  it,
  langs,
  uiLang,
  copy,
  editing,
  onEdit,
  onChange,
  onJump,
}: {
  it: SumItem;
  langs: Lang[];
  uiLang: UiLang;
  copy: SumCopy;
  editing: boolean;
  onEdit: () => void;
  onChange: (patch: Partial<SumItem>) => void;
  onJump: () => void;
}) {
  const lines: ByLang = it.summary ?? it.text;
  const primary = pickLang(lines, uiLang, langs);
  const docLang = primary.lang;
  const showFields = !!it.fields?.length && !it.edited && !editing;
  const tagClass = it.tag === "Dặn dò" || it.tag === "Lưu ý" ? "tag-info" : it.tag ? "tag-warn" : "";
  const tagLabel = it.tag ? (copy.tags[it.tag] ?? it.tag) : "";
  const quote = pickLang(it.text, uiLang, langs);

  const setLine = (value: string) => {
    if (it.summary) onChange({ summary: { ...it.summary, [docLang]: value }, edited: true });
    else onChange({ text: { ...it.text, [docLang]: value }, edited: true });
  };

  const drugName = it.drug ? pickLang(it.drug.names, uiLang, langs) : null;

  return (
    <li className={`sum-item ${it.include ? "" : "is-off"} ${it.emergency ? "is-emergency" : ""}`}>
      <label className="sum-check" title={it.include ? copy.checkExclude : copy.checkInclude}>
        <input type="checkbox" checked={it.include} onChange={(e) => onChange({ include: e.target.checked })} />
        <span className="visually-hidden">{copy.checkSr}</span>
      </label>

      <div className="sum-content">
        {(tagLabel || it.emergency || it.kind === "advisory" || it.edited) && (
          <div className="sum-chips">
            {it.emergency && (
              <span className="sum-tag tag-bad">
                <Siren size={13} aria-hidden /> {copy.emergency}: {it.emergency}
              </span>
            )}
            {tagLabel && <span className={`sum-tag ${tagClass}`}>{tagLabel}</span>}
            {it.kind === "advisory" && <span className="sum-tag tag-warn">{copy.advisory}</span>}
            {it.edited && <span className="sum-tag">{copy.edited}</span>}
          </div>
        )}

        {editing ? (
          <div className="sum-edit">
            <label>
              <span>{copy.langs[docLang] ?? docLang}</span>
              <textarea
                className={`input ${cjk(docLang)}`}
                lang={docLang}
                rows={2}
                value={lines[docLang] ?? ""}
                onChange={(e) => setLine(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.stopPropagation();
                    onEdit();
                  }
                }}
              />
            </label>
            <button className="btn btn-quiet btn-sm" onClick={onEdit}>
              {copy.done}
            </button>
          </div>
        ) : showFields && drugName ? (
          <>
            <p className="sum-drug">
              <span className={cjk(drugName.lang)} lang={drugName.lang}>
                {drugName.text}
              </span>
            </p>
            <dl className="sum-fields">
              {it.fields!.map((f) => {
                const v = pickLang(f.values, uiLang, langs);
                return (
                  <div key={f.key}>
                    <dt>{copy.fields[f.key] ?? f.label}</dt>
                    <dd>
                      <span className={cjk(v.lang)} lang={v.lang}>
                        {v.text}
                      </span>
                    </dd>
                  </div>
                );
              })}
            </dl>
          </>
        ) : (
          <p className={`sum-line ${cjk(docLang)}`} lang={docLang}>
            {primary.text}
          </p>
        )}

        {it.summary && !editing && quote.text && quote.text !== primary.text && (
          <p className="sum-said">
            <q className={cjk(quote.lang)} lang={quote.lang}>
              {quote.text}
            </q>
          </p>
        )}

        {(it.check.length > 0 || (uiLang === "vi" && it.notes.length > 0)) &&
          [...(uiLang === "vi" ? it.notes : []), ...(it.check.length ? [`${copy.safetyGate}: ${it.check.join("; ")}`] : [])].map(
            (n) => (
              <p key={n} className="sum-note">
                <AlertTriangle size={14} aria-hidden /> {n}
              </p>
            ),
          )}
      </div>

      <div className="sum-ref">
        <button className="sum-turn" onClick={onJump} title={copy.turnTitle}>
          {copy.turnLabel(String(it.no).padStart(2, "0"))}
          <span className="num">{it.time}</span>
        </button>
        <button className="btn btn-ghost btn-sm" onClick={onEdit} aria-pressed={editing}>
          <Pencil size={14} aria-hidden /> {copy.edit}
        </button>
      </div>
    </li>
  );
}
