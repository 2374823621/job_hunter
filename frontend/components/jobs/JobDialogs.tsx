import { useEffect, useId, useRef, useState, type ReactNode } from "react";

import { Badge, btnCls } from "@/components/ui";
import { jobhunter, safeJobLink, write, type Job, type Receipt, type ScoreStats } from "@/lib/jobhunterApi";
import { Field, note, textarea } from "./JobControls";

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const label = useId();
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onClose={onClose} aria-labelledby={label}
    className="fixed inset-0 m-auto max-h-[88dvh] w-[calc(100%-2rem)] max-w-4xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-0 text-slate-900 shadow-xl backdrop:bg-slate-950/50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100">
    <header className="sticky top-0 z-10 flex items-start justify-between gap-3 border-b border-sky-100 bg-white px-5 py-4 dark:border-slate-700 dark:bg-slate-900">
      <h2 id={label} className="text-lg font-semibold">{title}</h2>
      <form method="dialog"><button className={btnCls("secondary", "sm")}>关闭</button></form>
    </header>
    <div className="p-5">{children}</div>
  </dialog>;
}

export function JobDialog({ job, onClose, onSaved, disabled }: {
  job: Job; onClose: () => void; onSaved: (job: Job) => void; disabled: boolean;
}) {
  const [greeting, setGreeting] = useState(job.greeting ?? "");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  return <Dialog title={"岗位 JD · " + job.title} onClose={onClose}>
    <p className={note}>{[job.company, job.company_scale, job.city, job.salary, job.industry, job.address].filter(Boolean).join(" · ")}</p>
    {[job.hr_name, job.hr_title, job.detail_source, job.detail_fetched_at].some(Boolean) &&
      <p className={note}>{[job.hr_name, job.hr_title, job.detail_source, job.detail_fetched_at?.replace("T", " ")].filter(Boolean).join(" · ")}</p>}
    {(!job.full_jd || job.detail_error) && <p className="mt-3 rounded-xl bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-200">
      {[!job.full_jd && "当前显示岗位摘要，可勾选本岗位补全 JD。", job.detail_error].filter(Boolean).join(" ")}
    </p>}
    <p className="my-4 max-w-[75ch] whitespace-pre-wrap break-words text-sm leading-7">{job.full_jd || job.description || job.requirements || "暂无岗位描述。"}</p>
    <form className="space-y-3 border-t border-sky-100 pt-4 dark:border-slate-700" onSubmit={async event => {
      event.preventDefault();
      setBusy(true); setStatus("");
      try {
        const saved = await jobhunter<{ job: Job }>(`/jobs/${job.id}/greeting`, write("PATCH", { greeting }));
        onSaved(saved.job); setStatus("招呼语已保存。");
      } catch (error) { setStatus(error instanceof Error ? error.message : "保存失败"); }
      finally { setBusy(false); }
    }}>
      <Field label="AI 投递招呼语"><textarea className={textarea} maxLength={500} rows={3}
        value={greeting} onChange={event => setGreeting(event.target.value)} /></Field>
      <button className={btnCls()} disabled={busy || disabled}>保存招呼语</button>
      <p role="status" className={note}>{status}</p>
    </form>
  </Dialog>;
}

export function ScoreDialog({ result, onClose }: { result: ScoreStats; onClose: () => void }) {
  return <Dialog title="匹配分析报告" onClose={onClose}>
    <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
      {([["本次评分岗位", result.total], ["平均匹配分", result.avg_score], ["最高分", result.max_score], ["最低分", result.min_score]] as const)
        .map(([label, count]) => <div key={label} className="rounded-xl bg-sky-50 p-3 dark:bg-sky-950/60">
          <dt className={note}>{label}</dt><dd className="text-2xl font-semibold tabular-nums">{count}</dd>
        </div>)}
    </dl>
    <h3 className="mb-3 mt-5 font-semibold">推荐分布</h3>
    <div className="space-y-2.5">{Object.entries(result.counts ?? {}).map(([name, count]) =>
      <div key={name} className="grid grid-cols-[100px_1fr_35px] items-center gap-2 text-sm">
        <span>{name}</span><progress className="w-full accent-sky-600" max={Math.max(result.total, 1)} value={count} aria-label={name} />
        <span className="tabular-nums">{count}</span>
      </div>)}</div>
  </Dialog>;
}

export function ReceiptTable({ rows }: { rows: Receipt[] }) {
  if (!rows.length) return <p className={note}>暂无记录。</p>;
  return <div className="overflow-x-auto">
    <table className="w-full min-w-[520px] text-left text-sm">
      <thead><tr>{["岗位与公司", "城市", "薪资", "状态", "说明"].map(name => <th className="px-2 py-2" key={name}>{name}</th>)}</tr></thead>
      <tbody className="divide-y divide-sky-100 dark:divide-slate-700">{rows.map((row, index) => {
        const href = safeJobLink(row.link);
        const status = row.delivery_status || row.status || "待投递";
        return <tr key={index}>
          <td className="px-2 py-2">{href ? <a href={href} rel="noopener noreferrer" target="_blank" className="text-sky-800 underline dark:text-sky-200">{row.title}</a> : row.title}
            {row.company && <span className="block text-xs text-zinc-600 dark:text-zinc-300">{row.company}</span>}</td>
          <td className="px-2 py-2">{row.city || "—"}</td><td className="px-2 py-2">{row.salary || "—"}</td>
          <td className="px-2 py-2"><Badge tone={status === "成功" ? "green" : status === "失败" ? "red" : "zinc"}>{status}</Badge></td>
          <td className="px-2 py-2">{row.error || row.delivery_error || "—"}</td>
        </tr>;
      })}</tbody>
    </table>
  </div>;
}
