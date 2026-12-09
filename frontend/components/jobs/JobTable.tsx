import { useEffect, useRef, useState } from "react";

import { Badge, EmptyState, btnCls } from "@/components/ui";
import { employmentNames, safeJobLink, sourceNames, type Job } from "@/lib/jobhunterApi";
import { control, note } from "./JobControls";

export type JobActions = {
  openJob: (job: Job) => void;
  openInterview: (job: Job) => void;
  remove: (ids: number[]) => void;
};

export function JobTable({ jobs, selected, select, actions, resumeVersion, disabled }: {
  jobs: Job[]; selected: Set<number>; select: (ids: number[]) => void;
  actions: JobActions; resumeVersion?: string; disabled: boolean;
}) {
  const [size, setSize] = useState(20);
  const [page, setPage] = useState(1);
  const [sort, setSort] = useState<{ key: "monthly_salary_max" | "score"; asc: boolean }>();
  const ordered = sort ? jobs.slice().sort((a, b) => {
    const left = a[sort.key], right = b[sort.key];
    if (left == null) return right == null ? 0 : 1;
    if (right == null) return -1;
    return (left - right) * (sort.asc ? 1 : -1);
  }) : jobs;
  const pages = size ? Math.max(1, Math.ceil(ordered.length / size)) : 1;
  const current = Math.min(page, pages);
  const offset = size ? (current - 1) * size : 0;
  const visible = size ? ordered.slice(offset, offset + size) : ordered;
  const pageIds = visible.map(job => job.id);
  const all = pageIds.length > 0 && pageIds.every(id => selected.has(id));
  const partial = !all && pageIds.some(id => selected.has(id));
  const selectPageRef = useRef<HTMLInputElement>(null);
  useEffect(() => { if (selectPageRef.current) selectPageRef.current.indeterminate = partial; }, [partial]);
  function addPage() { select([...new Set([...selected, ...pageIds])]); }

  if (!jobs.length) return <EmptyState title="没有岗位可显示" desc="采集新岗位，或调整筛选条件后重试。" />;
  return <>
    <div className="flex flex-wrap gap-2">
      <button type="button" className={btnCls("secondary", "sm")} onClick={addPage}>全选本页</button>
      <button type="button" className={btnCls("secondary", "sm")} onClick={() => select(jobs.map(job => job.id))}>全选所有（{jobs.length}）</button>
      <button type="button" className={btnCls("secondary", "sm")} onClick={() =>
        select(jobs.filter(job => job.score == null).map(job => job.id))}>选未评分</button>
      <button type="button" className={btnCls("secondary", "sm")} onClick={() =>
        select(jobs.filter(job => /强烈|建议/.test(job.recommendation ?? "") && job.delivery_status !== "成功").map(job => job.id))}>选推荐投递</button>
      <button type="button" className={btnCls("ghost", "sm")} onClick={() => select([])} disabled={!selected.size}>清空勾选</button>
    </div>
    <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-700" tabIndex={0} role="region" aria-label="岗位列表，可横向滚动">
      <table className="w-full min-w-[990px] text-left text-sm">
        <thead className="bg-slate-50 text-slate-700 dark:bg-slate-900 dark:text-slate-200">
          <tr>
            <th className="px-3 py-3"><input ref={selectPageRef} type="checkbox" checked={all} aria-label="勾选本页岗位"
              className="accent-sky-600" onChange={event => event.target.checked ? addPage() :
                select([...selected].filter(id => !pageIds.includes(id)))} /></th>
            {["序号", "职位", "公司"].map(item => <th className="px-3 py-3 font-semibold" key={item}>{item}</th>)}
            {([["monthly_salary_max", "薪资"], ["score", "评分"]] as const).map(([key, label]) =>
              <th className="px-3 py-3 font-semibold" key={key}
                aria-sort={sort?.key === key ? sort.asc ? "ascending" : "descending" : "none"}>
                <button type="button" className="underline-offset-4 hover:underline"
                  onClick={() => setSort({ key, asc: sort?.key === key && !sort.asc })}>{label} {sort?.key === key ? sort.asc ? "升序" : "降序" : "排序"}</button>
              </th>)}
            {["推荐等级", "外部链接", "匹配理由"].map(item => <th className="px-3 py-3 font-semibold" key={item}>{item}</th>)}
            <th className="border-l border-slate-200 bg-slate-50 px-3 py-3 font-semibold lg:sticky lg:right-0 dark:border-slate-700 dark:bg-slate-900">操作</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
          {visible.map((job, index) => {
            const href = safeJobLink(job.link);
            const reason = job.match_reason || job.recommendation_reason || job.requirements;
            const stale = job.score != null && (job.score_stale || (resumeVersion && resumeVersion !== job.resume_version));
            return <tr key={job.id} className={selected.has(job.id) ? "bg-sky-50 dark:bg-sky-950/40" : ""}>
              <td className="px-3 py-3"><input type="checkbox" aria-label={"选择 " + job.title} className="accent-sky-600"
                checked={selected.has(job.id)} onChange={event => select(event.target.checked ?
                  [...selected, job.id] : [...selected].filter(id => id !== job.id))} /></td>
              <td className="px-3 py-3 tabular-nums">{offset + index + 1}</td>
              <td className="min-w-38 px-3 py-3">
                <strong className="font-semibold">{job.title}</strong>
                <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-300">{[
                  job.city, employmentNames[job.employment_type ?? "unknown"], sourceNames[job.platform ?? "boss"],
                ].filter(Boolean).join(" · ")}</p>
                <div className="mt-1.5 flex flex-wrap items-center gap-2">
                  <button type="button" className="text-xs font-medium text-sky-800 underline dark:text-sky-200"
                    onClick={() => actions.openJob(job)}>岗位 JD</button>
                  {job.data_completeness !== "full_jd" && <Badge tone="amber">无完整 JD</Badge>}
                  {job.delivery_status && <Badge tone={job.delivery_status === "成功" ? "green" : "amber"}>
                    {job.delivery_status === "成功" ? "已投递" : job.delivery_status}
                  </Badge>}
                </div>
              </td>
              <td className="min-w-28 px-3 py-3">
                <div>{job.company || "—"}</div>
                {job.company_scale && <div className="mt-1 text-xs text-zinc-600 dark:text-zinc-300">{job.company_scale}</div>}
                {(job.hr_active || job.hr_online || job.hr_name) && (
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    {(job.hr_active || job.hr_online) && (
                      <Badge tone={
                        /在线|刚刚|分钟|小时|今日|今天/.test(job.hr_active || (job.hr_online ? "在线" : ""))
                          ? "green"
                          : /昨日|昨天|3日|3天|三日|本周|7日|7天|七日/.test(job.hr_active || "")
                            ? "sky"
                            : "zinc"
                      }>
                        {job.hr_active || "在线"}
                      </Badge>
                    )}
                    {job.hr_name && <span className="text-xs text-zinc-500 dark:text-zinc-400">{job.hr_name}</span>}
                  </div>
                )}
              </td>
              <td className="min-w-24 px-3 py-3 tabular-nums">{job.salary || "—"}</td>
              <td className="min-w-23 px-3 py-3 tabular-nums">{job.score ?? "待评分"}{job.score != null &&
                <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-300">{job.score_basis === "full_jd" ? "基于 JD" : "基于摘要"}</p>}
                {stale && <p className="text-xs text-amber-800 dark:text-amber-300">需重评</p>}</td>
              <td className="min-w-24 px-3 py-3">{job.recommendation || "—"}</td>
              <td className="min-w-20 px-3 py-3">{href ? <a href={href} target="_blank" rel="noopener noreferrer"
                className="font-medium text-sky-800 underline dark:text-sky-200">原职位</a> : "—"}</td>
              <td className="min-w-38 px-3 py-3">{reason ? <details>
                <summary className="cursor-pointer text-sky-800 dark:text-sky-200">查看理由</summary>
                <p className={note + " mt-2 whitespace-pre-wrap break-words"}>{reason}</p>
              </details> : "—"}</td>
              <td className={"border-l border-slate-100 px-3 py-3 lg:sticky lg:right-0 dark:border-slate-800 " +
                (selected.has(job.id) ? "bg-sky-50 dark:bg-sky-950" : "bg-white dark:bg-zinc-900")}>
                <div className="flex flex-wrap gap-1.5">
                  <button type="button" onClick={() => actions.openInterview(job)} className={btnCls("secondary", "sm", "whitespace-nowrap")}>
                    针对此岗位模拟面试
                  </button>
                  <button type="button" disabled={disabled} onClick={() => actions.remove([job.id])}
                    className={btnCls("ghost", "sm", "text-red-700 dark:text-red-300")} aria-label={"删除 " + job.title}>删除</button>
                </div>
              </td>
            </tr>;
          })}
        </tbody>
      </table>
    </div>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <p className={note}>第 {current} / {pages} 页，共 {jobs.length} 个岗位</p>
      <div className="flex items-center gap-2">
        <select aria-label="每页岗位数" value={size} className={control + " w-auto"}
          onChange={event => { setSize(Number(event.target.value)); setPage(1); }}>
          {[20, 50, 100, 0].map(value => <option key={value} value={value}>{value ? `每页 ${value} 条` : "全部"}</option>)}
        </select>
        <button type="button" className={btnCls("secondary", "sm", "whitespace-nowrap")} disabled={current <= 1} onClick={() => setPage(current - 1)}>上一页</button>
        <button type="button" className={btnCls("secondary", "sm", "whitespace-nowrap")} disabled={current >= pages} onClick={() => setPage(current + 1)}>下一页</button>
      </div>
    </div>
  </>;
}
