"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { CollectCard, Filters, ResumeCard, note } from "@/components/jobs/JobControls";
import { JobDialog, ReceiptTable, ScoreDialog } from "@/components/jobs/JobDialogs";
import { JobTable } from "@/components/jobs/JobTable";
import ScheduleDialog from "@/components/jobs/ScheduleDialog";
import { Badge, Card, ErrorBanner, btnCls } from "@/components/ui";
import { newSubmissionId, userStorageKey } from "@/lib/api";
import { saveJobInterview } from "@/lib/jobInterview";
import {
  emptyFilters, isActive, jobhunter, listJobs, safeJobLink, sourceNames, watchTask, write,
  type ActiveTask, type Job, type JobFilters, type Library, type LibraryStats, type Resume,
  type ScoreStats, type TaskKind, type TaskState,
} from "@/lib/jobhunterApi";

const taskNames: Record<TaskKind, string> = {
  collection: "岗位采集", matching: "AI 匹配评分", details: "JD 补全", delivery: "岗位投递",
};
const statusNames: Record<TaskState["status"], string> = {
  queued: "等待处理", running: "进行中", completed: "已完成", error: "执行异常", cancelled: "已取消", not_found: "任务不存在",
};
const emptyLibrary: Library = { jobs: [], total: 0, excluded: [], excluded_total: 0 };
const errorText = (error: unknown) => error instanceof Error ? error.message : "请重试。";

function readLocal<T>(name: string): T | null {
  try { return JSON.parse(localStorage.getItem(userStorageKey(name)) || "null") as T | null; }
  catch { return null; }
}

function saveLocal(name: string, value?: unknown) {
  try {
    const key = userStorageKey(name);
    if (value === undefined) localStorage.removeItem(key);
    else localStorage.setItem(key, JSON.stringify(value));
  } catch { /* A blocked storage setting does not prevent current-page operations. */ }
}

export default function JobsPage() {
  const router = useRouter();
  const [online, setOnline] = useState<boolean | null>(null);
  const [connectionMessage, setConnectionMessage] = useState("");
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState("");
  const [filters, setFilters] = useState<JobFilters>(emptyFilters);
  const applied = useRef<JobFilters>(emptyFilters);
  const latest = useRef<AbortController | null>(null);
  const [library, setLibrary] = useState<Library>(emptyLibrary);
  const [view, setView] = useState(0);
  const [selection, setSelection] = useState<number[]>([]);
  const [resumes, setResumes] = useState<Resume[]>([]);
  const [resumeId, setResumeId] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const requestBusy = useRef(false);
  const [task, setTask] = useState<ActiveTask | null>(null);
  const [activity, setActivity] = useState<{ kind: TaskKind; state?: TaskState }>({ kind: "collection" });
  const [watchStatus, setWatchStatus] = useState("");
  const [cancelRequested, setCancelRequested] = useState(false);
  const [report, setReport] = useState<ScoreStats>();
  const [showReport, setShowReport] = useState(false);
  const [jobId, setJobId] = useState<number>();
  const [schedule, setSchedule] = useState(false);
  const [stats, setStats] = useState<LibraryStats>();
  const [statsError, setStatsError] = useState("");
  const [statsOpen, setStatsOpen] = useState(false);
  const jobsSelected = library.jobs.filter(job => selection.includes(job.id));
  const missingJdCount = jobsSelected.filter(job => job.data_completeness !== "full_jd").length;
  const deliverable = jobsSelected.filter(job => safeJobLink(job.link));
  const modalJob = library.jobs.find(job => job.id === jobId);
  const locked = !online || loading || !!task || submitting;

  const loadLibrary = useCallback(async (query: JobFilters, keep = false) => {
    latest.current?.abort();
    const controller = new AbortController();
    latest.current = controller;
    setLoading(true);
    try {
      const value = await listJobs(query, controller.signal);
      if (controller.signal.aborted) return;
      applied.current = query;
      setLibrary(value);
      if (!keep) setView(prev => prev + 1);
      setSelection(prev => keep ? prev.filter(id => value.jobs.some(job => job.id === id)) : []);
    } catch (error) {
      if (!controller.signal.aborted) setNotice("读取岗位库失败：" + errorText(error));
    } finally { if (!controller.signal.aborted) setLoading(false); }
  }, []);

  const loadResumes = useCallback(async (signal?: AbortSignal) => {
    const result = await jobhunter<{ resumes: Resume[] }>("/resumes", { signal });
    setResumes(result.resumes);
    setResumeId(current => result.resumes.some(resume => resume.id === current) ? current : "");
  }, []);

  const connect = useCallback(async (signal?: AbortSignal) => {
    setOnline(null);
    try {
      setStats(await jobhunter<LibraryStats>("/jobs/stats", { signal }));
      if (signal?.aborted) return;
      setOnline(true); setConnectionMessage("");
      const result = await Promise.allSettled([loadLibrary(applied.current, true), loadResumes(signal)]);
      if (!signal?.aborted && result[1].status === "rejected") setNotice("读取简历失败：" + errorText(result[1].reason));
    } catch (error) {
      if (!signal?.aborted) { setOnline(false); setConnectionMessage(errorText(error)); }
    }
  }, [loadLibrary, loadResumes]);

  useEffect(() => {
    const controller = new AbortController();
    const saved = readLocal<ActiveTask>("jobhunter-active-task");
    if (saved && /^[a-fA-F0-9_-]+$/.test(saved.id) && Object.hasOwn(taskNames, saved.kind)) {
      setActivity({ kind: saved.kind });
      setTask(saved);
    }
    void connect(controller.signal);
    return () => { controller.abort(); latest.current?.abort(); };
  }, [connect]);

  useEffect(() => {
    if (!task) return;
    return watchTask(task.id, state => {
      setActivity({ kind: task.kind, state });
      if (isActive(state)) return;
      setTask(null);
      saveLocal("jobhunter-active-task");
      setCancelRequested(false);
      if (task.kind === "delivery" && state.status !== "not_found") saveLocal("jobhunter-send-token");
      if (state.status === "completed" && task.kind === "collection") {
        const next = {
          ...applied.current, keyword: "", company: "", city: state.result?.city || "",
          platform: state.result?.platform || "", employment_type: state.result?.platform === "liepin" ? "" : state.result?.employment_type || "",
          score_status: "", delivery_status: "",
        };
        setFilters(next);
        void loadLibrary(next);
      } else {
        void loadLibrary(applied.current, true);
      }
      if (state.result?.stats) setReport(state.result.stats);
    }, setWatchStatus);
  }, [task, loadLibrary]);

  useEffect(() => {
    if (!statsOpen || online !== true || task) return;
    const controller = new AbortController();
    jobhunter<LibraryStats>("/jobs/stats", { signal: controller.signal }).then(value => {
      setStats(value); setStatsError("");
    }).catch(error => { if (!controller.signal.aborted) setStatsError(errorText(error)); });
    return () => controller.abort();
  }, [statsOpen, online, task]);

  const refreshLibrary = useCallback(() => { void loadLibrary(applied.current, true); }, [loadLibrary]);

  async function change(run: () => Promise<void>) {
    if (requestBusy.current || locked) return;
    requestBusy.current = true; setSubmitting(true); setNotice("");
    try { await run(); }
    catch (error) { setNotice(errorText(error)); }
    finally { requestBusy.current = false; setSubmitting(false); }
  }

  function start(kind: TaskKind, path: string, options: RequestInit) {
    void change(async () => {
      const { task_id } = await jobhunter<{ task_id: string }>(path, options);
      const next = { id: task_id, kind };
      setActivity({ kind }); setWatchStatus(""); setCancelRequested(false);
      setTask(next); saveLocal("jobhunter-active-task", next);
    });
  }

  function remove(ids: number[]) {
    if (!ids.length || locked || !confirm(`确定从岗位库删除 ${ids.length} 个岗位？关联的评分版本会一并删除，投递记录会保留。`)) return;
    void change(async () => {
      const result = await jobhunter<{ deleted: number }>("/jobs", write("DELETE", { job_ids: ids }));
      await loadLibrary(applied.current, true);
      setNotice(`已删除 ${result.deleted} 个岗位及其关联评分版本。`);
    });
  }

  function delivery() {
    if (!deliverable.length || locked || !confirm(`向 ${deliverable.length} 个岗位发送招呼语？已成功和结果未知的岗位由宿主机判定跳过。`)) return;
    const job_ids = deliverable.map(job => job.id).sort((a, b) => a - b);
    const signature = job_ids.join(",");
    const saved = readLocal<{ signature: string; id: string }>("jobhunter-send-token");
    const id = saved?.signature === signature ? saved.id : newSubmissionId();
    saveLocal("jobhunter-send-token", { signature, id });
    start("delivery", "/send-greetings", write("POST", { job_ids, request_id: id }));
  }

  function openInterview(job: Job) {
    try { saveJobInterview(job); router.push("/interview/new?from=jobs"); }
    catch { setNotice("无法在浏览器中保存岗位资料。请检查当前标签页的存储权限。"); }
  }

  return <div className="w-full space-y-5 p-4 sm:p-6 xl:px-8">
    <header className="flex flex-wrap items-center justify-between gap-3">
      <div><h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">岗位工作台</h1>
        <p className={note + " mt-1"}>采集岗位、匹配简历与投递，或从岗位库开启一场模拟面试。</p></div>
      <Badge tone={online ? "green" : online === false ? "amber" : "zinc"}>
        {online ? "JobHunter 已连接" : online === false ? "JobHunter 未连接" : "检查宿主机服务"}
      </Badge>
    </header>
    {online === false && <aside className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-amber-950 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-100" role="status">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div><strong>暂时连不上 Windows 上的 JobHunter</strong>
          <p className="mt-1 text-sm">已安装独立岗位服务时，在项目根目录运行 <code>start-with-jobhunter.ps1 -JobHunterPath 服务目录</code>。</p>
          {connectionMessage && <p className="mt-1 text-sm">{connectionMessage}</p>}</div>
        <button type="button" className={btnCls("secondary")} onClick={() => void connect()}>重试连接</button>
      </div>
    </aside>}
    {notice && <div role="status" className="rounded-xl border border-sky-100 bg-white px-4 py-3 text-sm dark:border-slate-700 dark:bg-slate-900">
      <span>{notice}</span> <button type="button" className="ml-2 text-sky-800 underline dark:text-sky-200" onClick={() => setNotice("")}>关闭</button>
    </div>}
    <div className="grid gap-4 lg:grid-cols-2">
      <CollectCard busy={locked} onCollect={body => start("collection", "/collect", { method: "POST", body })} />
      <ResumeCard items={resumes} selected={resumeId} onSelect={setResumeId} busy={locked} count={selection.length}
        missingJdCount={missingJdCount} report={!!report} onReport={() => setShowReport(true)}
        onUpload={file => {
          if (!/\.(pdf|docx|txt)$/i.test(file.name)) { setNotice("请上传 PDF、DOCX 或 TXT 简历。"); return; }
          if (file.size > 10 * 1024 * 1024) { setNotice("简历不能超过 10 MB。"); return; }
          void change(async () => {
            const data = new FormData(); data.set("file", file);
            const { resume } = await jobhunter<{ resume: Resume }>("/resume/upload", { method: "POST", body: data });
            setResumes(prev => [...prev.filter(item => item.id !== resume.id), resume]);
            setResumeId(resume.id); setNotice("已上传并选中「" + resume.name + "」。");
          });
        }}
        onDelete={() => {
          if (!resumeId || !confirm("删除所选 JobHunter 简历？")) return;
          void change(async () => {
            await jobhunter("/resume/" + encodeURIComponent(resumeId), { method: "DELETE" });
            setResumes(prev => prev.filter(item => item.id !== resumeId)); setResumeId("");
            setNotice("简历已删除。");
          });
        }}
        onScore={enrich => {
          if (!selection.length || !resumeId) return;
          const data = new FormData();
          data.set("job_ids", JSON.stringify(selection)); data.set("resume_id", resumeId);
          data.set("enrich_details", String(enrich));
          start("matching", "/analyze", { method: "POST", body: data });
        }} />
    </div>
    {(task || activity.state) && <Card className="space-y-3 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-semibold">{taskNames[activity.kind]}</h2>
        <Badge tone={activity.state?.status === "error" ? "red" : "sky"}>{activity.state ? statusNames[activity.state.status] : "正在读取任务"}</Badge>
        {task && task.kind !== "delivery" && <button type="button" className={btnCls("secondary", "sm")}
          disabled={cancelRequested} onClick={async () => {
            setCancelRequested(true);
            try { await jobhunter("/cancel/" + encodeURIComponent(task.id), { method: "POST" }); }
            catch (error) { setWatchStatus(errorText(error)); setCancelRequested(false); }
          }}>{cancelRequested ? "正在取消…" : "取消任务"}</button>}
      </div>
      <progress max={100} value={activity.state?.progress || 0} className="w-full accent-sky-600" aria-label="任务进度" />
      {(watchStatus || activity.state?.error) && <p className={note} role="status">{watchStatus || activity.state?.error}</p>}
      <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded-xl bg-slate-50 p-3 text-xs leading-5 text-slate-700 dark:bg-slate-950 dark:text-slate-200"
        aria-label="任务日志">{activity.state?.log || "等待宿主机状态…"}</pre>
      {activity.kind === "delivery" && !!activity.state?.result?.results?.length &&
        <ReceiptTable rows={activity.state.result.results} />}
      {activity.kind === "details" && activity.state?.result?.results?.some(row => !["ready", "cached"].includes(row.status || "")) &&
        <p className={note}>部分岗位未取得正文，可在对应的岗位 JD 中查看原因。</p>}
    </Card>}
    <Card className="space-y-4 p-4 sm:p-5">
      <h2 className="text-lg font-semibold">岗位库</h2>
      <Filters values={filters} disabled={!online || loading}
        update={(key, value) => setFilters(prev => ({ ...prev, [key]: value }))}
        onFilter={() => { setNotice(""); void loadLibrary(filters); }}
        onReset={() => { setFilters(emptyFilters); setNotice(""); void loadLibrary(emptyFilters); }} />
      {!!library.excluded_total && <details className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800">
        <summary className="cursor-pointer text-sm font-medium text-sky-800 dark:text-sky-200">查看 {library.excluded_total} 个岗位的排除原因</summary>
        <ul className="mt-2 max-h-60 space-y-2 overflow-y-auto text-sm">
          {library.excluded.map(job => <li key={job.id}><strong>{job.title} · {job.company}</strong><p>{job.exclusion_reasons?.join("；")}</p></li>)}
        </ul>
      </details>}
      <details onToggle={event => setStatsOpen(event.currentTarget.open)} className="border-t border-sky-100 pt-3 dark:border-slate-700">
        <summary className="cursor-pointer text-sm font-medium text-sky-800 dark:text-sky-200">查看岗位库统计</summary>
        <div className="mt-2 space-y-1">
          {statsError ? <ErrorBanner message={statsError} /> : stats ? <>
            <p className={note}>岗位 {stats.total} 个 · 已补全 JD {stats.details_ready} 个 · 有效评分 {stats.scored_current} 个 · 需重评 {stats.score_stale} 个 · 平均分 {stats.avg_score ?? "暂无"}</p>
            <p className={note}>{Object.entries(stats.platforms).map(([name, count]) => `${sourceNames[name] || name} ${count}`).join(" · ")}</p>
            <p className={note}>{Object.entries(stats.cities).map(([name, count]) => `${name} ${count}`).join(" · ")}</p>
          </> : <p className={note}>连接宿主机后可查看统计。</p>}
        </div>
      </details>
      <div className="flex flex-wrap items-center gap-2 border-t border-sky-100 pt-3 dark:border-slate-700">
        <Badge tone="sky">已选 {selection.length} 个岗位</Badge>
        <button type="button" className={btnCls("secondary", "sm")} disabled={locked || !selection.length}
          onClick={() => start("details", "/jobs/enrich", write("POST", { job_ids: selection, force: false }))}>补全所选 JD</button>
        <button type="button" className={btnCls("secondary", "sm")} disabled={locked || !selection.length}
          onClick={() => start("details", "/jobs/enrich", write("POST", { job_ids: selection, force: true }))}>重新获取 JD</button>
        <button type="button" className={btnCls("primary", "sm")} disabled={locked || !deliverable.length}
          onClick={delivery}>立即投递（{deliverable.length} 个）</button>
        <button type="button" className={btnCls("secondary", "sm")} disabled={locked} onClick={() => setSchedule(true)}>定时投递</button>
        <button type="button" className={btnCls("ghost", "sm", "text-red-700 dark:text-red-300")} disabled={locked || !selection.length}
          onClick={() => remove(selection)}>删除所选</button>
      </div>
      {deliverable.length !== selection.length && <p className={note}>有 {selection.length - deliverable.length} 个所选岗位缺少有效的招聘平台链接，暂不能投递。</p>}
      {loading ? <p className={note} role="status">正在加载岗位…</p> :
        <JobTable key={view} jobs={library.jobs} selected={new Set(selection)} select={setSelection} disabled={locked}
          resumeVersion={resumes.find(resume => resume.id === resumeId)?.version}
          actions={{ openJob: job => setJobId(job.id), openInterview, remove }} />}
    </Card>
    {modalJob && <JobDialog key={modalJob.id} job={modalJob} onClose={() => setJobId(undefined)} disabled={locked}
      onSaved={saved => setLibrary(prev => ({ ...prev, jobs: prev.jobs.map(job => job.id === saved.id ? { ...job, ...saved } : job) }))} />}
    {showReport && report && <ScoreDialog result={report} onClose={() => setShowReport(false)} />}
    {schedule && <ScheduleDialog jobs={deliverable} onClose={() => setSchedule(false)} onRefresh={refreshLibrary} />}
  </div>;
}
